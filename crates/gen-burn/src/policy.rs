use burn::{module::Param, nn::Linear, prelude::*, tensor::activation::silu};
use ferroflow_runtime::{
    check_buffers, time_frequencies, validate_model, EngineError, FlowInferencePolicy,
    InferenceLayer, Layout, ModelRunner, TIME_DIM,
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

pub struct GaussianTransition {
    pub mean: Tensor<3>,
    pub std: Tensor<3>,
}

pub trait StochasticTransition {
    type Condition;
    fn transition_stats(
        &self,
        x: Tensor<3>,
        t: Tensor<1>,
        condition: &Self::Condition,
    ) -> GaussianTransition;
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
}

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .try_to_vec::<f32>()
        .expect("FP32 FFIF weights")
}
impl FlowMlp {
    /// Import a validated FFIF checkpoint without changing the initialization.
    pub fn from_ffif(p: &FlowInferencePolicy, device: &Device) -> Result<Self, EngineError> {
        validate_model(p, 1)?;
        let layers = p
            .layers
            .iter()
            .map(|l| {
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
            })
            .collect();
        Ok(Self {
            layers,
            observation: p.obs_dim,
            latent: p.chunk_dim,
            frequencies: Tensor::from_data([time_frequencies()], device),
        })
    }
    /// Snapshot trained FP32 parameters for the native CPU or resident Vulkan runner.
    pub fn to_ffif(&self) -> FlowInferencePolicy {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let w = l.weight.val();
                let [in_dim, out_dim] = w.dims();
                InferenceLayer {
                    in_dim,
                    out_dim,
                    w: values(w.transpose()),
                    b: values(l.bias.as_ref().unwrap().val()),
                }
            })
            .collect();
        FlowInferencePolicy {
            obs_dim: self.observation,
            chunk_dim: self.latent,
            layers,
        }
    }
    pub fn forward(&self, mut packed: Tensor<2>) -> Tensor<2> {
        assert_eq!(packed.dims()[1], self.observation + TIME_DIM + self.latent);
        let (last, hidden) = self.layers.split_last().unwrap();
        for l in hidden {
            packed = silu(l.forward(packed));
        }
        last.forward(packed)
    }
    /// Freeze a snapshot. The existing host scheduler owns per-request Euler or DDIM clocks.
    pub fn runner(&self, batch: usize) -> Result<BurnRunner, EngineError> {
        if batch == 0 {
            return Err(EngineError::Layout);
        }
        let layout = Layout {
            batch,
            observation: self.observation,
            latent: self.latent,
        };
        Ok(BurnRunner {
            model: self.valid(),
            layout,
        })
    }
}
impl FlowMlp {
    fn embed_time(&self, t: Tensor<1>) -> [Tensor<2>; 2] {
        let [n] = t.dims();
        let phase = t.reshape([n, 1]) * self.frequencies.clone() * std::f32::consts::TAU;
        [phase.clone().sin(), phase.cos()]
    }

    /// Freeze weights and cache the fixed Euler schedule on the inference device.
    /// Rebuild after training or changing batch size, device or step count.
    /// Limit cached FP32 features to 64 MiB and bound the per-step tensor handles.
    pub fn prepare_euler(&self, batch: usize, steps: usize) -> Result<PreparedEuler, EngineError> {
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
        Ok(PreparedEuler {
            model,
            times,
            batch,
            dt,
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

pub struct BurnRunner {
    model: FlowMlp,
    layout: Layout,
}
impl ModelRunner for BurnRunner {
    fn layout(&self) -> Layout {
        self.layout
    }
    fn evaluate(&mut self, rows: usize, input: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        let l = self.layout;
        check_buffers(l, rows, input, out)?;
        let width = l.latent + TIME_DIM + l.observation;
        let device = self.model.layers[0].weight.val().device();
        let x = Tensor::from_data(TensorData::new(input.to_vec(), [rows, width]), &device);
        let y = self.model.forward(x).into_data();
        out.copy_from_slice(
            y.as_slice::<f32>()
                .map_err(|e| EngineError::Runner(format!("{e:?}")))?,
        );
        Ok(())
    }
}

/// Inference snapshot for repeated fixed-shape requests. Inputs and output stay on device.
pub struct PreparedEuler {
    model: FlowMlp,
    times: Vec<[Tensor<2>; 2]>,
    batch: usize,
    dt: f32,
}

impl PreparedEuler {
    pub fn sample(&self, condition: &Tensor<2>, mut x: Tensor<3>) -> Tensor<3> {
        let [n, h, d] = x.dims();
        assert_eq!(n, self.batch);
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
