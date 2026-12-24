use burn::{module::Param, nn::Linear, prelude::*, tensor::activation::silu};
use ferroflow_runtime::{
    check_buffers, time_frequencies, validate_model, EngineError, FlowInferencePolicy, FlowWeights,
    InferenceLayer, Layout, ModelRunner, ObsNormalizer, TIME_DIM,
};

/// External-noise sampling, independent of access to a differentiable field.
pub trait GenerativePolicy {
    type Condition;
    fn sample_from_noise(
        &self,
        condition: &Self::Condition,
        noise: Tensor<3>,
        steps: usize,
    ) -> Tensor<3>;
}

pub trait VelocityField {
    type Condition;
    fn velocity(&self, x: Tensor<3>, t: Tensor<1>, condition: &Self::Condition) -> Tensor<3>;
}

/// Differentiable Euler integration. Clock tensors and state stay on device.
pub fn solve_euler<F: VelocityField + ?Sized>(
    field: &F,
    condition: &F::Condition,
    mut x: Tensor<3>,
    steps: usize,
) -> Tensor<3> {
    assert!((1..=1 << 24).contains(&steps));
    let dt = 1. / steps as f32;
    let device = x.device();
    for i in 0..steps {
        let t = Tensor::full([x.dims()[0]], i as f32 * dt, &device);
        let v = field.velocity(x.clone(), t, condition);
        assert_eq!(v.dims(), x.dims());
        x = x + v * dt;
    }
    x
}

/// Trainable FFIF SiLU policy. Parameters use Burn's [input, output] layout.
#[derive(Module, Debug)]
pub struct FlowMlp {
    pub(crate) layers: Vec<Linear>,
    observation: usize,
    latent: usize,
    frequencies: Tensor<2>,
    #[module(skip)]
    norm: Option<ObsNormalizer>,
    mean: Option<Tensor<2>>,
    inv_std: Option<Tensor<2>>,
}

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .try_to_vec::<f32>()
        .expect("FP32 FFIF weights")
}
// The only layout conversion between portable [out, in] and Burn [in, out].
pub(crate) fn import_linear(l: &InferenceLayer, device: &Device) -> Linear {
    let mut data = vec![0.; l.w.len()];
    for (j, row) in l.w.chunks_exact(l.in_dim).enumerate() {
        for (i, &v) in row.iter().enumerate() {
            data[i * l.out_dim + j] = v;
        }
    }
    Linear {
        weight: Param::from_data(TensorData::new(data, [l.in_dim, l.out_dim]), device),
        bias: Some(Param::from_data(
            TensorData::new(l.b.clone(), [l.out_dim]),
            device,
        )),
    }
}
pub(crate) fn export_linear(l: &Linear) -> InferenceLayer {
    let weight = l.weight.val();
    let [in_dim, out_dim] = weight.dims();
    let w = values(weight.transpose());
    let b = values(l.bias.as_ref().unwrap().val());
    assert!(
        w.iter().chain(&b).all(|x| x.is_finite()),
        "nonfinite weights cannot be exported"
    );
    InferenceLayer {
        in_dim,
        out_dim,
        w,
        b,
    }
}
impl FlowMlp {
    /// Import a validated FFIF checkpoint without changing the initialization.
    pub fn from_ffif(p: &FlowInferencePolicy, device: &Device) -> Result<Self, EngineError> {
        validate_model(p, 1)?;
        let layers = p.layers.iter().map(|l| import_linear(l, device)).collect();
        let tensor = |v: Vec<f32>| Tensor::from_data(TensorData::new(v, [1, p.obs_dim]), device);
        let mean = p
            .obs_norm
            .as_ref()
            .map(|n| tensor(n.mean.iter().map(|x| *x as f32).collect()));
        let inv_std = p.obs_norm.as_ref().map(|n| {
            tensor(
                n.m2.iter()
                    .map(|&v| (1. / ((v / n.count).max(1e-8).sqrt() + 1e-8)) as f32)
                    .collect(),
            )
        });
        Ok(Self {
            layers,
            norm: p.obs_norm.clone(),
            mean,
            inv_std,
            observation: p.obs_dim,
            latent: p.chunk_dim,
            frequencies: Tensor::from_data([time_frequencies()], device),
        })
    }
    /// Snapshot trained FP32 parameters for the native CPU or resident Vulkan runner.
    pub fn to_ffif(&self) -> FlowInferencePolicy {
        FlowInferencePolicy(FlowWeights {
            obs_dim: self.observation,
            chunk_dim: self.latent,
            layers: self.layers.iter().map(export_linear).collect(),
            obs_norm: self.norm.clone(),
        })
    }
    pub fn forward(&self, mut packed: Tensor<2>) -> Tensor<2> {
        assert_eq!(packed.dims()[1], self.observation + TIME_DIM + self.latent);
        if let (Some(n), Some(mean), Some(inv)) = (&self.norm, &self.mean, &self.inv_std) {
            let [rows, width] = packed.dims();
            let start = width - self.observation;
            let obs = (packed.clone().slice([0..rows, start..width]) - mean.clone()) * inv.clone();
            packed = Tensor::cat(
                vec![
                    packed.slice([0..rows, 0..start]),
                    obs.clamp(-n.clip, n.clip),
                ],
                1,
            );
        }
        let (last, hidden) = self.layers.split_last().unwrap();
        for l in hidden {
            packed = silu(l.forward(packed));
        }
        last.forward(packed)
    }
    /// Freeze a snapshot for scheduled inference with a default one-step clock.
    pub fn runner(&self, batch: usize) -> Result<BurnRunner, EngineError> {
        self.prepare_euler(batch, 1)
    }

    fn embed_time(&self, t: Tensor<1>) -> [Tensor<2>; 2] {
        let [n] = t.dims();
        let phase = t.reshape([n, 1]) * self.frequencies.clone() * std::f32::consts::TAU;
        [phase.clone().sin(), phase.cos()]
    }

    /// Freeze weights and cache the fixed Euler schedule on the inference device.
    /// Rebuild after training or changing batch size, device or step count.
    /// Limit cached FP32 features to 64 MiB and bound the per-step tensor handles.
    pub fn prepare_euler(&self, batch: usize, steps: usize) -> Result<BurnRunner, EngineError> {
        if batch == 0
            || !(1..=65536).contains(&steps)
            || batch
                .checked_mul(steps)
                .and_then(|n| n.checked_mul(TIME_DIM))
                .is_none_or(|n| n > 1 << 24)
        {
            return Err(EngineError::Layout);
        }
        let model = self.valid();
        let device = model.frequencies.device();
        let dt = 1. / steps as f32;
        let times = (0..steps)
            .map(|i| model.embed_time(Tensor::full([batch], i as f32 * dt, &device)))
            .collect();
        Ok(BurnRunner {
            model,
            times,
            layout: Layout {
                batch,
                observation: self.observation,
                latent: self.latent,
            },
            dt,
            #[cfg(test)]
            transfers: [0; 2],
        })
    }

    pub(crate) fn pack_input(
        &self,
        x: Tensor<3>,
        t: Tensor<1>,
        condition: &Tensor<2>,
    ) -> Tensor<2> {
        let [n, h, d] = x.dims();
        assert_eq!(h * d, self.latent);
        assert_eq!(condition.dims(), [n, self.observation]);
        assert_eq!(t.dims(), [n]);
        self.pack_features(x, self.embed_time(t), condition)
    }

    fn pack_features(
        &self,
        x: Tensor<3>,
        [sin, cos]: [Tensor<2>; 2],
        condition: &Tensor<2>,
    ) -> Tensor<2> {
        let [n, h, d] = x.dims();
        Tensor::cat(vec![x.reshape([n, h * d]), sin, cos, condition.clone()], 1)
    }
}
impl VelocityField for FlowMlp {
    type Condition = Tensor<2>;
    fn velocity(&self, x: Tensor<3>, t: Tensor<1>, condition: &Tensor<2>) -> Tensor<3> {
        let [n, h, d] = x.dims();
        self.forward(self.pack_input(x, t, condition))
            .reshape([n, h, d])
    }
}
impl GenerativePolicy for FlowMlp {
    type Condition = Tensor<2>;
    fn sample_from_noise(
        &self,
        condition: &Tensor<2>,
        noise: Tensor<3>,
        steps: usize,
    ) -> Tensor<3> {
        solve_euler(self, condition, noise, steps)
    }
}

/// One inference snapshot owns both the model and its fixed-shape Euler clock.
pub struct BurnRunner {
    model: FlowMlp,
    layout: Layout,
    times: Vec<[Tensor<2>; 2]>,
    dt: f32,
    #[cfg(test)]
    transfers: [usize; 2],
}
impl ModelRunner for BurnRunner {
    fn layout(&self) -> Layout {
        self.layout
    }
    fn evaluate(&mut self, rows: usize, input: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        let x = self.upload(rows, input, out)?;
        let y = self.model.forward(x);
        self.readback(y, out)
    }
    fn integrate_euler(
        &mut self,
        rows: usize,
        steps: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<bool, EngineError> {
        if !(1..=1 << 24).contains(&steps) {
            return Err(EngineError::InvalidRequest);
        }
        let packed = self.upload(rows, input, out)?;
        let l = self.layout;
        let x = packed
            .clone()
            .slice([0..rows, 0..l.latent])
            .reshape([rows, 1, l.latent]);
        let obs = packed.slice([
            0..rows,
            l.latent + TIME_DIM..l.latent + TIME_DIM + l.observation,
        ]);
        let y = if rows == l.batch && steps == self.times.len() {
            self.sample(&obs, x)
        } else {
            self.model.sample_from_noise(&obs, x, steps)
        };
        self.readback(y.reshape([rows, l.latent]), out)?;
        Ok(true)
    }
}
impl BurnRunner {
    fn upload(
        &mut self,
        rows: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<Tensor<2>, EngineError> {
        let l = self.layout;
        check_buffers(l, rows, input, out)?;
        #[cfg(test)]
        {
            self.transfers[0] += 1;
        }
        Ok(Tensor::from_data(
            TensorData::new(input.to_vec(), [rows, l.latent + TIME_DIM + l.observation]),
            &self.model.frequencies.device(),
        ))
    }
    fn readback(&mut self, y: Tensor<2>, out: &mut [f32]) -> Result<(), EngineError> {
        #[cfg(test)]
        {
            self.transfers[1] += 1;
        }
        let data = y.into_data();
        out.copy_from_slice(
            data.as_slice::<f32>()
                .map_err(|e| EngineError::Runner(format!("{e:?}")))?,
        );
        Ok(())
    }

    pub fn sample(&self, condition: &Tensor<2>, mut x: Tensor<3>) -> Tensor<3> {
        let [n, h, d] = x.dims();
        assert_eq!(n, self.layout.batch);
        assert_eq!(h * d, self.model.latent);
        assert_eq!(condition.dims(), [n, self.model.observation]);
        for time in &self.times {
            let input = self.model.pack_features(x.clone(), time.clone(), condition);
            let v = self.model.forward(input).reshape([n, h, d]);
            x = x + v * self.dt;
        }
        x
    }
}

#[cfg(all(test, feature = "cpu", feature = "rl"))]
#[test]
fn normalized_flow_weights_interoperate() {
    use ferroflow::{env::Rng, fpo::VelocityNet, gen_policy::FlowPolicy};
    use ferroflow_runtime::{CpuRunner, SamplerScratch};
    let mut native = FlowPolicy::new(&mut Rng::new(17), 2, 2, 8);
    let mut norm = ObsNormalizer::new(2);
    norm.update(&[1., -3., 5., 1.]);
    native.obs_norm = Some(norm);
    let w = native.weights();
    let velocity = VelocityNet::from_weights(w.clone()).unwrap();
    let obs = [2., -1.];
    let z = [0.25, -0.5];
    let expected = native.sample_chunk(&obs, &z, 3);
    let compare = |x: &[f32]| {
        assert_eq!(x.len(), 2);
        for (a, b) in x.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    };
    compare(&velocity.decode_from_noise(&obs, 1, 3, z.to_vec()));
    let path = std::env::temp_dir().join(format!("ffif-normalized-{}", std::process::id()));
    FlowInferencePolicy(w.clone())
        .save_checkpoint(&path)
        .unwrap();
    let policy = FlowInferencePolicy::load_checkpoint(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut out = [0.; 2];
    policy.sample_batch_in_place(
        &obs,
        &z,
        1,
        3,
        &mut out,
        &mut SamplerScratch::new(&policy, 1),
    );
    compare(&out);
    let d = Device::flex();
    let model = FlowMlp::from_ffif(&policy, &d).unwrap();
    assert_eq!(model.to_ffif().0, w);
    compare(&values(model.sample_from_noise(
        &Tensor::from_data([obs], &d),
        Tensor::from_data([[z]], &d),
        3,
    )));
    let mut cpu = CpuRunner::new(&policy, 1).unwrap();
    let mut burn = model.runner(1).unwrap();
    let mut row = vec![0.; 12];
    row[10..].copy_from_slice(&obs);
    cpu.evaluate(1, &row, &mut out).unwrap();
    let mut other = [0.; 2];
    burn.evaluate(1, &row, &mut other).unwrap();
    for (a, b) in out.iter().zip(other) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[cfg(all(test, feature = "cpu", feature = "rl"))]
#[test]
fn scheduled_euler_transfers_once_per_batch() {
    use ferroflow::{env::Rng, gen_policy::FlowPolicy};
    use ferroflow_runtime::{Admission, InferenceEngine};
    let native = FlowPolicy::new(&mut Rng::new(17), 2, 2, 8);
    let model =
        FlowMlp::from_ffif(&FlowInferencePolicy(native.weights()), &Device::flex()).unwrap();
    let obs = [2., -1.];
    let noise = [0.25, -0.5];
    for steps in [1, 4, 17] {
        for runner in [
            model.runner(2).unwrap(),
            model.prepare_euler(2, steps).unwrap(),
        ] {
            let mut engine = InferenceEngine::new(runner, 2, Admission::Continuous).unwrap();
            for tag in 0..2 {
                engine.submit(tag, &obs, &noise, steps).unwrap();
            }
            for k in 0..steps {
                assert_eq!(engine.scheduler().ready(), 0);
                assert_eq!(engine.tick().unwrap(), 2, "tick {k}");
            }
            for _ in 0..2 {
                let mut out = [0.; 2];
                assert!(engine.poll(&mut out).unwrap().is_some());
                for (a, b) in out
                    .into_iter()
                    .zip(native.sample_chunk(&obs, &noise, steps))
                {
                    assert!((a - b).abs() < 1e-5);
                }
            }
            assert_eq!(engine.into_runner().transfers, [1, 1]);
        }
    }
}

#[cfg(all(test, feature = "cpu", feature = "rl"))]
#[test]
fn integrated_rows_survive_cancellation_and_slot_reuse() {
    use ferroflow::{env::Rng, gen_policy::FlowPolicy};
    use ferroflow_runtime::{Admission, InferenceEngine, Outcome};
    let native = FlowPolicy::new(&mut Rng::new(17), 2, 2, 8);
    let model =
        FlowMlp::from_ffif(&FlowInferencePolicy(native.weights()), &Device::flex()).unwrap();
    let mut engine =
        InferenceEngine::new(model.runner(2).unwrap(), 2, Admission::Continuous).unwrap();
    let obs = [1., -2.];
    let z = [0.25, -0.5];
    let cancelled = engine.submit(1, &obs, &z, 4).unwrap();
    engine.submit(2, &obs, &z, 4).unwrap();
    engine.tick().unwrap();
    assert!(engine.cancel(cancelled));
    let mut out = [0.; 2];
    let event = engine.poll(&mut out).unwrap().unwrap();
    assert_eq!((event.outcome, event.steps), (Outcome::Cancelled, 1));
    engine.submit(3, &obs, &z, 1).unwrap();
    for (tag, steps) in [(3, 1), (2, 4)] {
        while engine.scheduler().ready() == 0 {
            assert!(engine.tick().unwrap() > 0);
        }
        let event = engine.poll(&mut out).unwrap().unwrap();
        assert_eq!((event.tag, event.steps), (tag, steps));
        for (a, b) in out.into_iter().zip(native.sample_chunk(&obs, &z, steps)) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    assert_eq!(engine.into_runner().transfers, [2, 2]);
}
