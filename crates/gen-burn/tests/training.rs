#![cfg(feature = "cpu")]
use burn::{
    optim::{AdamConfig, GradientsParams},
    prelude::*,
};
use ferroflow_runtime::{
    Admission, EngineError, FlowInferencePolicy, InferenceEngine, Outcome, SamplerScratch,
};
use gen_burn::*;

fn flat<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().try_into_vec::<f32>().unwrap()
}
#[test]
fn mask_and_stop_gradient() {
    let d = &Device::flex().autodiff();
    let x = Tensor::from_data([[[1f32, 3.], [f32::NAN, 2.]]], d).require_grad();
    let y = Tensor::zeros([1, 2, 2], d).require_grad();
    let m = Some(Tensor::from_data([[true, false]], d));
    assert_eq!(flat(masked_reduce(x.clone(), m.clone())), [2.]);
    let loss = diffusion_loss(x.clone(), y.clone(), m, None);
    let g = loss.backward();
    assert_eq!(flat(loss), [5.]);
    assert_eq!(flat(x.grad(&g).unwrap()), [1., 3., 0., 0.]);
    assert!(y.grad(&g).is_none());
}

#[test]
fn all_vp_conversions() {
    use Prediction::*;
    let d = &Device::flex();
    let alpha = Tensor::from_data([0.64f32], d);
    let val = |v: f32| Tensor::full([1, 1, 1], v, d);
    let x = add_noise(val(0.2), val(-0.3), alpha.clone());
    let kinds = [(Noise, -0.3), (Clean, 0.2), (Velocity, -0.36), (Score, 0.5)];
    for (from, y) in kinds {
        for (to, expected) in kinds {
            let out = convert_prediction(x.clone(), val(y), alpha.clone(), from, to);
            assert!((flat(out)[0] - expected).abs() < 1e-5);
        }
    }
}

#[test]
fn fpo_clips_and_detaches_old_policy() {
    let d = &Device::flex().autodiff();
    let new = Tensor::from_data([1f32, 1., 1.], d).require_grad();
    let old = Tensor::from_data([2f32, 0., 1.], d).require_grad();
    let adv = Tensor::from_data([1f32, -1., 3.], d).require_grad();
    let ratio = compute_flow_surrogate_ratio(new.clone(), old.clone());
    let g = ppo_clip_loss(ratio, adv.clone(), 0.2).backward();
    assert_eq!(flat(new.grad(&g).unwrap()), [0., 0., 1.]);
    assert!(old.grad(&g).is_none() && adv.grad(&g).is_none());
}

#[test]
fn fql_preserves_action_gradient() {
    let d = &Device::flex().autodiff();
    let x = Tensor::ones([1, 1, 1], d).require_grad();
    let y = Tensor::zeros([1, 1, 1], d).require_grad();
    let q = x.clone().mean() * 3.;
    let g = fql_actor_loss(x.clone(), y.clone(), q, 1.).backward();
    assert_eq!(flat(x.grad(&g).unwrap()), [-1.]);
    assert!(y.grad(&g).is_none());
}

#[test]
fn train_export_and_rollout() {
    let d = &Device::flex().autodiff();
    let p = FlowInferencePolicy::new_seeded(2, 4, 8, 42);
    let mut model = FlowMlp::from_ffif(&p, d).unwrap().train();
    let mut opt = AdamConfig::new().init();
    let obs = Tensor::from_data([[0.1f32, 0.3]], d);
    let z = Tensor::zeros([1, 2, 2], d).require_grad();
    let loss = |m: &FlowMlp| {
        flow_matching_loss(
            m.sample_from_noise(&obs, z.clone(), 2),
            Tensor::ones([1, 2, 2], d),
            None,
            None,
        )
    };
    let before = loss(&model).into_scalar::<f32>();
    for _ in 0..5 {
        let grads = loss(&model).backward();
        assert!(flat(z.grad(&grads).unwrap()).iter().any(|v| v.abs() > 0.));
        let g = GradientsParams::from_grads(grads, &model);
        model = opt.step(0.01, model, g);
    }
    assert!(loss(&model).into_scalar::<f32>() < before);
    let p = model.valid().to_ffif();
    let mut e = InferenceEngine::new(model.runner(1).unwrap(), 2, Admission::Continuous).unwrap();
    let mut sc = SamplerScratch::new(&p, 1);
    for k in [2, 4] {
        e.submit(k, &[0.1, 0.3], &[0.; 4], k as usize).unwrap();
    }
    let mut out = [0.; 4];
    let mut expected = [0.; 4];
    let mut done = 0;
    while e.tick().unwrap() != 0 {
        while let Some(c) = e.poll(&mut out).unwrap() {
            assert_eq!(c.outcome, Outcome::Completed);
            p.sample_batch_in_place(&[0.1, 0.3], &[0.; 4], 1, c.steps, &mut expected, &mut sc);
            assert!(out.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5));
            done += 1;
        }
    }
    assert_eq!(done, 2);
}
#[test]
fn reject_malformed_ffif() {
    let mut p = FlowInferencePolicy::new_seeded(2, 4, 8, 42);
    p.layers[1].w.pop();
    assert!(matches!(
        FlowMlp::from_ffif(&p, &Device::flex()),
        Err(EngineError::Layout)
    ));
}

#[cfg(feature = "resident")]
#[test]
#[ignore = "requires hardware Vulkan"]
fn export_to_resident_rollouts() {
    use ferroflow_runtime::ResidentRunner;
    let d = &Device::flex().autodiff();
    let mut model = FlowMlp::from_ffif(&FlowInferencePolicy::new_seeded(2, 4, 16, 42), d)
        .unwrap()
        .train();
    let obs = Tensor::from_data([[0.2f32, 0.4]], d);
    let noise = Tensor::full([1, 2, 2], 0.1, d);
    let loss = model
        .sample_from_noise(&obs, noise.clone(), 4)
        .square()
        .mean();
    let g = GradientsParams::from_grads(loss.backward(), &model);
    model = AdamConfig::new().init().step(0.001, model, g);
    let runner = ResidentRunner::new(&model.valid().to_ffif(), 2, 3).unwrap();
    let mut e = runner.engine(3, Admission::Continuous).unwrap();
    for k in [4, 8, 5] {
        e.submit(k, &[0.2, 0.4], &[0.1; 4], k as usize).unwrap();
    }
    let mut out = [0.; 4];
    let mut done = 0;
    while e.advance(32).unwrap() > 0 {
        while let Some(event) = e.poll(&mut out).unwrap() {
            assert_eq!(event.outcome, Outcome::Completed);
            let expected = flat(model.sample_from_noise(&obs, noise.clone(), event.steps));
            assert!(out.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4));
            done += 1;
        }
    }
    assert_eq!(done, 3);
}
