use gen_core::*;
use gen_objectives::*;
use gen_samplers::*;
#[test]
fn schedules_and_noise() -> Result<()> {
    let mut rng = Rng::new(12);
    let mut z = vec![0.; 20000];
    let mut w = z.clone();
    sample_noise(&mut rng, &mut z, Rng::normal);
    sample_noise(&mut Rng::new(12), &mut w, Rng::normal);
    assert_eq!(z, w);
    assert!((z.iter().map(|x| x * x).sum::<f32>() / 20000. - 1.).abs() < 0.04);
    for (sampler, mean) in [
        (Times::Uniform, 0.5),
        (Times::Beta(2., 3.), 0.4),
        (Times::LogitNormal(0., 1.), 0.5),
        (Times::Importance(&[1., 4.]), 0.5),
    ] {
        sample_timesteps(&mut rng, &sampler, &mut z, &mut w)?;
        assert!((z.iter().zip(&w).map(|(x, y)| x * y).sum::<f32>() / 20000. - mean).abs() < 0.012)
    }
    assert!(Times::Beta(1., 0.).draw(&mut rng).is_err());
    let fast = ImportanceSampler::new(&[1., 4.])?;
    sample_timesteps(&mut rng, &fast, &mut z, &mut w)?;
    assert!((z.iter().zip(&w).map(|(x, y)| x * y).sum::<f32>() / 20000. - 0.5).abs() < 0.012);
    let mut reg = Registry::default();
    reg.conditional.insert("path".into(), Box::new(linear));
    let (mut state, mut velocity) = ([0.], [0.]);
    reg.conditional["path"].evaluate(0.5, &[2.], &[-2.], &mut state, &mut velocity)?;
    assert_eq!((state, velocity), ([0.], [4.]));
    reg.paths.insert("linear".into(), linear);
    reg.weights.insert("snr".into(), compute_snr);
    reg.times
        .insert("fixed".into(), Box::new(|_: &mut Rng| Ok((0.5, 1.))));
    let (t, _) = reg.times["fixed"].draw(&mut rng)?;
    assert_eq!(reg.weights["snr"](reg.paths["linear"](t)), 1.);
    Ok(())
}
#[test]
fn conversions_and_endpoints() -> Result<()> {
    use Prediction::*;
    let p = linear(0.4);
    let mut x = [0.];
    add_noise(p, &[2.], &[-1.], &mut x)?;
    let cases = [
        (Clean, 2.),
        (Noise, -1.),
        (Score, 1. / 0.6),
        (Velocity, 3.),
        (V, -1.6),
    ];
    for (k, v) in cases {
        for (q, u) in cases {
            let mut y = [0.];
            convert_prediction(p, k, q, &x, &[v], &mut y)?;
            assert!((y[0] - u).abs() < 1e-5)
        }
    }
    assert_eq!(
        predict_x0(linear(0.), Noise, &x, &x, &mut [0.]),
        Err(PolicyError::Singular)
    );
    assert!(convert_prediction(linear(1.), Clean, Score, &x, &x, &mut [0.]).is_err());
    Ok(())
}
#[test]
fn gradients_ignore_padding() -> Result<()> {
    let x = [2., 3., f32::NAN, f32::NAN];
    let mask = [true, false];
    let mut g = [0.; 4];
    assert_eq!(masked_reduce(&x, &mask)?, 2.5);
    assert_eq!(consistency_loss(&x, &[1.; 4], &mask, 2., &mut g)?, 5.);
    assert_eq!(g, [2., 4., 0., 0.]);
    assert!(masked_reduce(&x, &[false]).is_err());
    assert_eq!(
        advantage_weighted_loss(&x, &[1.; 4], &mask, 20., 1., 2., &mut g)?,
        5.
    );
    polyak_update(&mut g, &[0.; 4], 0.5)?;
    assert_eq!(g, [1., 2., 0., 0.]);
    Ok(())
}
#[test]
fn path_vs_marginal_and_clipping() -> Result<()> {
    let p = transition_log_prob(
        &[0.],
        GaussianTransition {
            mean: &[0.],
            std: &[1.],
        },
    )?;
    assert!((p.0 + 0.9189385332).abs() < 1e-9);
    assert!(transition_log_prob(
        &[0.],
        GaussianTransition {
            mean: &[0.],
            std: &[0.]
        }
    )
    .is_err());
    let joint = path_log_prob(0., &[p, p])?;
    assert_eq!(joint.0, 2. * p.0);
    let mix = estimate_marginal_log_prob(&[p, p])?;
    assert_eq!(mix.0, p.0);
    assert_eq!(compute_importance_ratio(joint, joint)?.0, 1.);
    assert_eq!(estimate_kl(&[mix], &[mix])?, 0.);
    assert_eq!(compute_flow_surrogate_ratio(2., 2.)?.0, 1.);
    assert_eq!(ppo_clip_loss(2., 1., 0.2)?, (-1.2, 0.));
    assert_eq!(ppo_clip_loss(0.5, -1., 0.2)?, (0.8, 0.));
    assert!((estimate_entropy(Entropy::Gaussian(&[1.]))? - 1.41893853).abs() < 1e-7);
    Ok(())
}
#[test]
fn variable_duration_and_truncation() -> Result<()> {
    let mut a = [0.; 3];
    let c = |duration, terminated, truncated| ChunkValue {
        discounted_reward: 1.,
        duration,
        value: 0.,
        next_value: 2.,
        terminated,
        truncated,
    };
    compute_chunk_gae(
        &[c(2, false, false), c(1, false, true), c(1, true, false)],
        0.5,
        1.,
        &mut a,
    )?;
    assert_eq!(a, [2., 2., 1.]);
    assert_eq!(compute_chunk_returns(&[1., 1.], 0.5, 2.)?, 2.);
    Ok(())
}
fn exponential(x: &[f32], _: f32, y: &mut [f32]) -> Result<()> {
    y.copy_from_slice(x);
    Ok(())
}
#[test]
fn integration_orders_and_rejection() -> Result<()> {
    let mut s = Scratch::default();
    for (method, tol) in [
        (Method::Euler, 0.16),
        (Method::Heun, 0.007),
        (Method::Rk4, 0.00001),
    ] {
        let mut x = [1.];
        let d = solve_ode(
            &mut exponential,
            &mut x,
            SamplingConfig::unit(method, 8),
            &mut s,
        )?;
        assert_eq!(d.nfe, 8 * method.cost());
        assert!((x[0] - std::f32::consts::E).abs() < tol)
    }
    let mut x = [1.];
    let d = adaptive_solve(
        &mut exponential,
        &mut x,
        SamplingConfig::unit(
            Method::Adaptive {
                atol: 1e-5,
                rtol: 1e-5,
            },
            1,
        ),
        &mut s,
    )?;
    assert!(d.rejected > 0 && d.error.unwrap() < 5e-5);
    assert_eq!(d.nfe, 2 * (d.accepted + d.rejected));
    assert!((x[0] - std::f32::consts::E).abs() < 5e-5);
    Ok(())
}
#[test]
fn budget_and_replay() -> Result<()> {
    let mut s = Scratch::default();
    let mut x = [1.];
    let mut tr = SamplingTrace::default();
    let mut cfg = SamplingConfig::unit(Method::Heun, 8);
    sample_with_trace(&mut exponential, &mut x, cfg, &mut s, &mut tr)?;
    let mut y = [0.];
    cfg.steps = 4;
    resume_sampling(&mut exponential, &tr, 4, &mut y, cfg, &mut s)?;
    assert_eq!(x, y);
    cfg.max_nfe = 5;
    assert!(matches!(
        solve_ode(&mut exponential, &mut x, cfg, &mut s),
        Err(PolicyError::Budget)
    ));
    assert_eq!(
        sample_with_budget(&mut exponential, &mut x, cfg, &mut s)?.nfe,
        4
    );
    assert!(tr.state(9).is_err());
    Ok(())
}
#[test]
fn stochastic_replay_and_ddpm() -> Result<()> {
    let mut x = [0.];
    let cfg = SamplingConfig::unit(Method::Euler, 4);
    let d = solve_sde(
        &mut |_: &[f32], _, y: &mut [f32]| {
            y.fill(1.);
            Ok(())
        },
        &mut x,
        cfg,
        |_| 2.,
        &[1., -1., 2., 1.],
        &mut Scratch::default(),
    )?;
    assert_eq!(d.nfe, 4);
    assert_eq!(x, [4.]);
    ddpm_step(&mut x, &[0.], 0.25, 1., &[500.])?;
    assert_eq!(x, [8.]);
    let mut y = x;
    ddim_step(&mut x, &[1.], 0.25, 0.5, 0., &[0.])?;
    ddim_step(&mut y, &[1.], 0.25, 0.5, 0., &[50.])?;
    assert_eq!(x, y);
    assert!(ddpm_step(&mut x, &[1.], 0.5, 0.1, &[0.]).is_err());
    Ok(())
}

#[test]
fn large_masked_loss_preserves_small_terms() -> Result<()> {
    // A single FP32 running sum discards increments after the large first row.
    let n = 1024 * 32 * 14;
    let mut prediction = vec![0.1; n];
    prediction[0] = 1024.;
    let mut gradient = vec![0.; n];
    let loss = diffusion_loss(
        &prediction,
        &vec![0.; n],
        &vec![true; n / 14],
        1.,
        &mut gradient,
    )?;
    let expected = (1024f64.powi(2) + (n - 1) as f64 * 0.01) / n as f64;
    assert!((f64::from(loss) - expected).abs() < 1e-5);
    assert!((gradient[n - 1] - 0.2 / n as f32).abs() < 1e-12);
    Ok(())
}

#[test]
fn large_masked_mean() {
    assert_eq!(masked_reduce(&[2e38; 2], &[true; 2]).unwrap(), 2e38);
}

#[test]
fn distribution_matching_tiny_sigma_is_finite() {
    let mut grad = [0.0f32; 1];
    let loss =
        gen_distill::distribution_matching_loss(&[0.0], &[1.0], 1, 1e-200, &mut grad).unwrap();
    assert!((loss - 2.0).abs() < 1e-12);
    assert!(grad[0].is_finite());
}

#[test]
fn diffusion_loss_avoids_f32_square_overflow() {
    let mut grad = [0.0f32; 1];
    let loss = diffusion_loss(&[1e20], &[0.0], &[true], 1e-10, &mut grad).unwrap();
    assert!(loss.is_finite() && (loss - 1e30).abs() / 1e30 < 1e-5);
    assert!(grad[0].is_finite() && (grad[0] - 2e10).abs() / 2e10 < 1e-5);
}

#[test]
fn bootstrap_ci_is_ordered_for_tiny_confidence() {
    let mut rng = gen_core::Rng::new(7);
    let (lo, hi) =
        gen_eval::bootstrap_confidence_interval(&[0.0, 1.0, 2.0, 3.0], 1e-17, 100, &mut rng)
            .unwrap();
    assert!(lo <= hi);
}
