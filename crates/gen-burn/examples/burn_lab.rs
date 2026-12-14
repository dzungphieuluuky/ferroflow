//! Fixed FP32 parity fixtures and synchronized W3/W4-shaped smoke benchmarks.
#[path = "burn_lab/w4.rs"]
mod w4;
use burn::{
    optim::{AdamConfig, GradientsParams},
    prelude::*,
};
use ferroflow_runtime::{Admission, FlowInferencePolicy, InferenceEngine, Outcome, SamplerScratch};
use gen_burn::*;
use std::time::Instant;

fn show<const D: usize>(name: &str, x: Tensor<D>) {
    println!(
        "fixture {name} {:?}",
        x.into_data().try_to_vec::<f32>().unwrap()
    );
}
fn fixtures(device: &Device) {
    let d = &device.clone().autodiff();
    let pred = Tensor::from_data([[[0.1f32, -0.4], [0.5, 0.9]], [[0.7, 0.3], [-0.1, 0.2]]], d)
        .require_grad();
    let target = Tensor::from_data([[[0.2f32, 0.3], [0.6, 0.1]], [[0.9, -0.3], [0.4, 0.6]]], d)
        .require_grad();
    let t = Tensor::from_data([0.25f32, 0.7], d);
    let mask = Some(Tensor::from_data([[true, false], [true, true]], d));
    let path = interpolate_path(pred.clone(), target.clone(), t.clone());
    let noisy = add_noise(target.clone(), pred.clone(), t.clone());
    let clean = convert_prediction(
        noisy.clone(),
        pred.clone(),
        t.clone(),
        Prediction::Noise,
        Prediction::Clean,
    );
    let loss = flow_matching_loss(
        pred.clone(),
        target.clone(),
        mask.clone(),
        Some(Tensor::from_data([0.5f32, 1.5], d)),
    );
    let per = per_example_loss(pred.clone(), target.clone(), mask.clone());
    let ratio = compute_flow_surrogate_ratio(per.clone(), Tensor::from_data([0.3f32, 0.6], d));
    let ppo = ppo_clip_loss(ratio.clone(), Tensor::from_data([-0.5f32, 1.2], d), 0.2);
    let logp = transition_log_prob(
        target.clone(),
        pred.clone(),
        Tensor::full([2, 2, 2], 0.8, d),
        mask,
    );
    let joint = path_log_prob(
        Tensor::from_data([-0.2f32, -0.1], d),
        logp.clone().reshape([2, 1]),
    );
    let exact = compute_importance_ratio(joint.clone(), Tensor::from_data([-2.0f32, -3.0], d));
    let total = loss.clone()
        + ppo.clone()
        + exact.clone().mean()
        + noisy.clone().mean()
        + path.clone().mean();
    let grads = total.backward();
    show("grad", pred.grad(&grads).unwrap());
    show("target_grad", target.grad(&grads).unwrap());
    show("path", path);
    show("noisy", noisy);
    show("clean", clean);
    show("loss", loss);
    show("per", per);
    show("ratio", ratio);
    show("ppo", ppo);
    show("logp", logp);
    show("joint", joint);
    show("importance", exact);
}

fn parity(device: &Device) {
    let policy = FlowInferencePolicy::new_seeded(3, 6, 16, 42);
    let model = FlowMlp::from_ffif(&policy, device).unwrap();
    let mut engine =
        InferenceEngine::new(model.runner(2).unwrap(), 4, Admission::Continuous).unwrap();
    let mut scratch = SamplerScratch::new(&policy, 1);
    let mut expected = [[0.; 6]; 4];
    let mut error = 0f32;
    for (i, k) in [4, 8, 5, 1].into_iter().enumerate() {
        let obs = [0.25, i as f32 / 4., 0.1];
        let z = [0.1 * i as f32 - 0.3; 6];
        policy.sample_batch_in_place(&obs, &z, 1, k, &mut expected[i], &mut scratch);
        engine.submit(i as u64, &obs, &z, k).unwrap();
        let y = model.sample_from_noise(
            &Tensor::from_data([obs], device),
            Tensor::<2>::from_data([z], device).reshape([1, 2, 3]),
            k,
        );
        for (a, b) in y
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(expected[i])
        {
            assert!(a.is_finite());
            error = error.max((a - b).abs());
        }
    }
    let mut seen = [false; 4];
    let mut out = [0.; 6];
    while engine.tick().unwrap() > 0 {
        while let Some(c) = engine.poll(&mut out).unwrap() {
            assert_eq!(c.outcome, Outcome::Completed);
            let i = c.tag as usize;
            assert!(!seen[i]);
            seen[i] = true;
            for (a, b) in out.iter().zip(expected[i]) {
                error = error.max((a - b).abs());
            }
        }
    }
    assert!(seen.into_iter().all(|s| s));
    println!("sampler_max_abs {error}");
    assert!(error <= 1e-4);
}
fn bench(device: &Device) {
    let p = FlowInferencePolicy::new_seeded(64, 256, 64, 42);
    let model = FlowMlp::from_ffif(&p, device).unwrap();
    let data = |n: usize| {
        (0..n)
            .map(|i| (i % 89) as f32 / 89. - 0.5)
            .collect::<Vec<_>>()
    };
    let n = 16;
    let obs = Tensor::from_data(TensorData::new(data(n * 64), [n, 64]), device);
    let noise = Tensor::from_data(TensorData::new(data(n * 256), [n, 16, 16]), device);
    for k in [4, 8, 16, 32] {
        let sample = || model.sample_from_noise(&obs, noise.clone(), k);
        let _ = sample().into_data();
        for _ in 0..3 {
            let start = Instant::now();
            let mut y = sample();
            for _ in 1..5 {
                y = sample();
            }
            device.sync().unwrap();
            let rate = (5 * n) as f64 / start.elapsed().as_secs_f64();
            assert!(y
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite()));
            println!("w4_chunks_s {k} {rate}");
        }
    }
    let d = &device.clone().autodiff();
    let mut model = FlowMlp::from_ffif(&p, d).unwrap().train();
    let mut opt = AdamConfig::new().init();
    let n = 32;
    let clean = Tensor::from_data(TensorData::new(data(n * 256), [n, 16, 16]), d);
    let z = clean.clone().neg();
    let obs = Tensor::from_data(TensorData::new(data(n * 64), [n, 64]), d);
    let t = Tensor::from_data(TensorData::new(data(n), [n]), d) + 0.5;
    let x = interpolate_path(z.clone(), clean.clone(), t.clone());
    let target = compute_target_velocity(z, clean);
    let loss = |m: &FlowMlp| {
        flow_matching_loss(
            m.velocity(x.clone(), t.clone(), &obs),
            target.clone(),
            None,
            None,
        )
    };
    let before = loss(&model).into_scalar::<f32>();
    for block in 0..4 {
        let start = Instant::now();
        for _ in 0..5 {
            let g = GradientsParams::from_grads(loss(&model).backward(), &model);
            model = opt.step(0.001, model, g);
        }
        d.sync().unwrap();
        if block > 0 {
            println!("w3_updates_s 32 {}", 5. / start.elapsed().as_secs_f64());
        }
    }
    let after = loss(&model).into_scalar::<f32>();
    println!("training_mse {before} {after}");
    assert!(after.is_finite() && after < before);
    // Exercise the exact weights destined for the native rollout collector.
    let trained = model.valid();
    let snapshot = trained.to_ffif();
    let mut expected = vec![0.; 16 * 256];
    let mut scratch = SamplerScratch::new(&snapshot, 16);
    snapshot.sample_batch_in_place(
        &data(16 * 64),
        &data(16 * 256),
        16,
        8,
        &mut expected,
        &mut scratch,
    );
    let conditions = Tensor::from_data(TensorData::new(data(16 * 64), [16, 64]), device);
    let actual = trained.sample_from_noise(&conditions, noise, 8);
    let mut error = 0f32;
    for (a, b) in actual
        .into_data()
        .try_into_vec::<f32>()
        .unwrap()
        .iter()
        .zip(expected)
    {
        assert!(a.is_finite() && b.is_finite());
        error = error.max((a - b).abs());
    }
    println!("trained_export_max_abs {error}");
    assert!(error <= 1e-4);
    if let Some(output) = std::env::args().nth(3) {
        snapshot.save_checkpoint(output.as_ref()).unwrap();
    }
}
fn main() {
    let device: Device = match std::env::args().nth(1).as_deref() {
        #[cfg(feature = "cpu")]
        Some("cpu") => Device::flex(),
        #[cfg(feature = "cubecl-cpu")]
        Some("cubecl-cpu") => Device::cpu(),
        #[cfg(feature = "wgpu")]
        Some("wgpu") => Device::wgpu(DeviceKind::DefaultDevice),
        #[cfg(feature = "wgpu")]
        Some("integrated") => Device::wgpu(DeviceKind::IntegratedGpu(0)),
        #[cfg(feature = "wgpu")]
        Some("discrete") => Device::wgpu(DeviceKind::DiscreteGpu(0)),
        #[cfg(feature = "vulkan")]
        Some("vulkan") => Device::vulkan(DeviceKind::DefaultDevice),
        #[cfg(feature = "rocm")]
        Some("rocm") => Device::rocm(0),
        #[cfg(feature = "cuda")]
        Some("cuda") => Device::cuda(0),
        #[cfg(feature = "metal")]
        Some("metal") => Device::metal(DeviceKind::DefaultDevice),
        _ => panic!("choose an enabled device: cpu, cubecl-cpu, wgpu, integrated, discrete, vulkan, rocm, cuda, or metal"),
    };
    eprintln!("device {device:?}");
    if std::env::args().nth(2).as_deref() == Some("w4") {
        return w4::run(&device);
    }
    fixtures(&device);
    parity(&device);
    if std::env::args().nth(2).as_deref() == Some("bench") {
        bench(&device);
    }
}
