use gen_control::*;
use gen_core::*;
use gen_data::*;
use gen_distill::*;
use gen_eval::*;
use gen_guidance::*;
#[test]
fn chunks_respect_clock_and_padding() -> Result<()> {
    let mut pad = [0.; 4];
    let mut mask = [false; 4];
    pad_action_chunk(&[1., 2., 3.], 1, &mut pad, &mut mask)?;
    assert_eq!(slice_execution_horizon(&pad, &mask, 4)?, [1., 2., 3.]);
    assert_eq!(chunk_actions(&pad, 1, 2, 1)?.count(), 3);
    let a = Chunk {
        actions: &pad,
        valid: &mask,
        start: 10,
    };
    let b = Chunk {
        actions: &[7., 9.],
        valid: &[true, true],
        start: 12,
    };
    assert_eq!(align_chunks(a, b), (2, 0, 2));
    let mut out = [0.; 4];
    let mut valid = [false; 4];
    merge_action_chunks(&[a, b], 11, 0., &mut out, &mut valid)?;
    assert_eq!(out, [2., 5., 9., 0.]);
    assert_eq!(valid, [true, true, true, false]);
    warm_start_chunk(a, 12, &mut out, &mut valid)?;
    assert_eq!(out, [3., 5., 9., 0.]);
    let mut fixed = [false; 4];
    compute_overlap_mask(12, 13, &valid, &mut fixed)?;
    assert_eq!(fixed, [true, false, false, false]);
    compute_prefix_weights(1, 3, &mut out)?;
    assert_eq!(out, [1., 2. / 3., 1. / 3., 0.]);
    assert_eq!(compute_action_jerk(&[0., 1., 8., 27., 64.], 1, 1.)?, 6.);
    Ok(())
}
#[test]
fn bounded_worker() {
    let mut worker = async_replan(|n: u32| n + 1);
    worker.request(1).unwrap();
    assert!(worker.request(2).is_err());
    let start = std::time::Instant::now();
    loop {
        if let Ok(n) = worker.poll() {
            assert_eq!(n, 2);
            break;
        }
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now()
    }
}
#[test]
fn episode_local_windows_and_goals() -> Result<()> {
    let ep = [1, 1, 1, 2, 2, 2];
    let mut r = Rng::new(2);
    let times = [0, 1, 2, 0, 1, 2];
    for _ in 0..100 {
        let w = sample_trajectory_window(&ep, &times, 2, 2, &mut r)?;
        assert_eq!(ep[w.observations.start], ep[w.actions.end - 1])
    }
    assert!(sample_trajectory_window(&ep, &times, 3, 2, &mut r).is_err());
    let mut y = [0.; 6];
    let x = [1., 1., 1., 2., 2., 2.];
    relabel_goals(&ep, &x, &mut y, &mut r)?;
    assert_eq!(x, y);
    let stats = Stats {
        center: &[1., 0.],
        scale: &[2., 4.],
    };
    normalize_actions(&x, &stats, &mut y)?;
    let mut z = [0.; 6];
    denormalize_actions(&y, &stats, &mut z)?;
    assert_eq!(z, x);
    mix_offline_online_batches(&[3.], &[], 1., &mut r, &mut z)?;
    assert_eq!(z, [3.; 6]);
    Ok(())
}
#[test]
fn geometry_roundtrip_at_zero_and_pi() -> Result<()> {
    for t in [
        0.,
        1e-12,
        1e-5,
        0.5,
        2.,
        std::f64::consts::PI - 1e-9,
        std::f64::consts::PI,
    ] {
        let w = t / 3f64.sqrt();
        let p = se3_exp([1., -2., 0.5, w, -w, w]);
        let q = se3_exp(se3_log(p)?);
        for (a, b) in q
            .rotation
            .as_flattened()
            .iter()
            .chain(&q.translation_m)
            .zip(p.rotation.as_flattened().iter().chain(&p.translation_m))
        {
            assert!((a - b).abs() < 1e-8)
        }
        let base = se3_exp([2., 1., 3., 0.1, 0., 0.5]);
        for f in [Frame::Body, Frame::World] {
            let d = absolute_to_delta(base, p, f);
            let back = delta_to_absolute(base, d, f);
            assert!(se3_log(absolute_to_delta(p, back, f))?
                .iter()
                .all(|v| v.abs() < 1e-8))
        }
    }
    assert_eq!(
        quaternion_slerp([1., 0., 0., 0.], [-1., 0., 0., 0.], 0.5)?,
        [1., 0., 0., 0.]
    );
    assert!(rotation_6d_to_matrix([1., 0., 0., 1., 0., 0.]).is_err());
    assert_eq!(
        rotation_6d_to_matrix([1., 0., 0., 0., 1., 0.])?,
        so3_exp([0.; 3])
    );
    Ok(())
}
#[test]
fn latent_steering_and_inpainting() -> Result<()> {
    let mut z = [-1.; 2];
    let v = optimize_noise(&mut z, &mut [0.; 2], 10, 0.5, |x, g| {
        g[0] = 1. - x[0];
        g[1] = 1. - x[1];
        Ok(-g[0] * g[0] - g[1] * g[1])
    })?;
    assert!(v > -0.00001);
    inpaint_actions(&mut z, &[2., 3.], &[true, false])?;
    assert_eq!(z[0], 2.);
    let mut ranking = [(0, 0.); 2];
    rank_candidates(&z, &mut ranking, |x| x[0])?;
    assert_eq!(ranking[0].0, 0);
    assert_eq!(best_of_n_sample(&z, 2, |x| x[0])?, [2.]);
    classifier_free_guidance(&[0., 0.], &[1., 2.], 2., &mut z)?;
    assert_eq!(z, [2., 4.]);
    energy_guidance(&mut z, &[1., 2.], 1.)?;
    assert_eq!(z, [1., 2.]);
    Ok(())
}
#[test]
fn distribution_gradient_agrees_with_finite_differences() -> Result<()> {
    let a = [-1., 2., 0.5];
    let b = [0., 1.];
    let mut g = [0.; 3];
    let l = distribution_matching_loss(&a, &b, 1, 1., &mut g)?;
    assert!((l - compute_mmd(&a, &b, 1, 1.)?.powi(2)).abs() < 1e-10);
    for i in 0..3 {
        let f = |h: f32| {
            let mut x = a;
            x[i] += h;
            compute_mmd(&x, &b, 1, 1.).unwrap().powi(2)
        };
        assert!(((f(0.001) - f(-0.001)) / 0.002 - g[i] as f64).abs() < 1e-4)
    }
    assert_eq!(compute_energy_distance(&a, &a, 1)?, 0.);
    Ok(())
}
#[test]
fn synthetic_coverage_and_frontier() -> Result<()> {
    let mut r = Rng::new(42);
    let mut out = [0.; 256];
    synthetic_modes(&mut r, &[-2., 2.], 1, 0.01, &mut out)?;
    let m = evaluate_multimodality(&out, &[-2., 2.], 1, 0.1)?;
    assert_eq!((m.covered, m.valid), (2, 256));
    assert_eq!(
        evaluate_multimodality(&[2.; 20], &[-2., 2.], 1, 0.1)?.covered,
        1
    );
    assert_eq!(
        bootstrap_confidence_interval(&[1.; 10], 0.95, 100, &mut r)?,
        (1., 1.)
    );
    let a = Measurement {
        quality: 2.,
        latency_ms: 1.,
        bytes: 8,
        joules: 1.,
    };
    assert_eq!(
        compute_pareto_frontier(&[
            a,
            Measurement { bytes: 9, ..a },
            Measurement {
                joules: 2.,
                quality: 3.,
                ..a
            }
        ])?,
        [0, 2]
    );
    assert_eq!(evaluate_sample_efficiency(&[(0, 1.), (10, 2.)])?, 1.5);
    assert_eq!(
        compute_quality_latency_frontier(&[(2., 1.), (1., 2.), (2., 3.)])?,
        [(1., 2.), (2., 3.)]
    );
    Ok(())
}
#[test]
fn distillation_and_budget() -> Result<()> {
    let mut stages = vec![];
    progressive_distillation(5, |a, b| {
        stages.push((a, b));
        Ok(())
    })?;
    assert_eq!(stages, [(5, 3), (3, 2), (2, 1)]);
    let loss = distill_teacher(
        &[1., 2.],
        &mut [0.],
        |x, y| {
            y[0] = x[0] * 2.;
            Ok(())
        },
        |x, y| Ok((2. * x[0] - y[0]).powi(2)),
    )?;
    assert_eq!(loss, 0.);
    assert_eq!(select_sampling_steps(1., &[0.25, 0.5], 5, 2)?, 2);
    assert_eq!(estimate_policy_uncertainty(&[1., 3.], 1)?, 2.);
    assert!(early_exit(
        2,
        2,
        estimate_sampling_error(&[1.], &[1.], 2)?,
        0.01
    ));
    Ok(())
}

#[test]
fn tiny_bandwidth() {
    assert_eq!(compute_mmd(&[0.], &[1.], 1, 1e-200).unwrap(), 2f64.sqrt());
}
