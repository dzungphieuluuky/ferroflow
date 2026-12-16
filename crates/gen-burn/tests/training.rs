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

#[test]
fn prepared_snapshot_reuses_only_the_clock() {
    let device = &Device::flex();
    let mut p = FlowInferencePolicy::new_seeded(3, 6, 13, 42);
    let model = FlowMlp::from_ffif(&p, &device.clone().autodiff()).unwrap();
    assert!(model.prepare_euler(0, 1).is_err());
    assert!(model.prepare_euler(1, 0).is_err());
    assert!(model.prepare_euler(usize::MAX, 2).is_err());
    assert!(model.prepare_euler(8, 1 << 24).is_err());
    assert!(model.prepare_euler((1 << 21) + 1, 1).is_err());
    for steps in [1, 5, 8] {
        let sampler = model.prepare_euler(2, steps).unwrap();
        for value in [-0.4, 0.9] {
            let obs = Tensor::full([2, 3], value, device);
            let z = Tensor::full([2, 2, 3], -value, device);
            let expected = model.valid().sample_from_noise(&obs, z.clone(), steps);
            assert_eq!(flat(sampler.sample(&obs, z)), flat(expected));
        }
    }
    p.layers[1].w.pop();
    assert!(matches!(
        FlowMlp::from_ffif(&p, device),
        Err(EngineError::Layout)
    ));
}

#[test]
fn gaussian_ppo_matches_clipped_surrogate_and_log_prob_gradient() {
    let device = &Device::flex().autodiff();
    // Both advantage signs on each side of the clipping interval and in its interior.
    let ratios = [0.6f32, 0.6, 1., 1., 1.4, 1.4];
    let new = Tensor::from_data(ratios.map(f32::ln), device).require_grad();
    let old = Tensor::zeros([6], device).require_grad();
    let adv = Tensor::from_data([2f32, -1., 2., -1., 2., -1.], device).require_grad();
    let ratio = compute_importance_ratio(new.clone(), old.clone());
    let loss = ppo_clip_loss(ratio, adv.clone(), 0.2);
    // Negative mean of the smaller unclipped and clipped reward terms.
    let expected = -(1.2 - 0.8 + 2. - 1. + 2.4 - 1.4) / 6.;
    assert!((flat(loss.clone())[0] - expected).abs() < 1e-6);
    let grads = loss.backward();
    let grad = flat(new.grad(&grads).unwrap());
    for (actual, numerator) in grad.iter().zip([-1.2, 0., -2., 1., 0., 1.4]) {
        assert!((actual - numerator / 6.).abs() < 1e-6);
    }
    assert!(adv.grad(&grads).is_none() && old.grad(&grads).is_none());
}

#[test]
fn large_means() {
    let d = &Device::flex();
    for mask in [Some(Tensor::from_data([[true, true]], d)), None] {
        let x = Tensor::full([1, 2, 1], 2e38f32, d);
        assert_eq!(flat(masked_reduce(x, mask.clone())), [2e38]);
        let pred = Tensor::full([1, 2, 1], 2e38f32.sqrt(), d);
        let loss = diffusion_loss(pred, Tensor::zeros([1, 2, 1], d), mask, None);
        assert!((flat(loss)[0] / 2e38 - 1.).abs() < 1e-6);
    }
}
