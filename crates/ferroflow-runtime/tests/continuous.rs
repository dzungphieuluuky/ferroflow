use ferroflow_runtime::*;

fn parity(runner: impl ModelRunner, p: &FlowInferencePolicy, tol: f32) {
    let mut engine = InferenceEngine::new(runner, 32, Admission::Continuous).unwrap();
    let mut scratch = SamplerScratch::new(p, 1);
    let mut expected = [[0.; 7]; 32];
    let mut handles = [None; 32];
    for (i, y) in expected.iter_mut().enumerate() {
        let obs = [0.1, i as f32 / 32., -0.3];
        let z: [f32; 7] = std::array::from_fn(|j| (i * 7 + j) as f32 / 128. - 1.);
        let steps = [4, 8, 16, 32, 5, 11, 13, 27][i % 8];
        p.sample_batch_in_place(&obs, &z, 1, steps, y, &mut scratch);
        handles[i] = Some(engine.submit(i as u64, &obs, &z, steps).unwrap());
    }
    let mut actual = [0.; 7];
    while engine.tick().unwrap() != 0 {
        while let Some(r) = engine.poll(&mut actual).unwrap() {
            assert_eq!(r.outcome, Outcome::Completed);
            assert_eq!(handles[r.tag as usize].take(), Some(r.id));
            for (a, b) in actual.iter().zip(expected[r.tag as usize]) {
                assert!((a - b).abs() <= tol, "{a} vs {b}")
            }
        }
    }
    assert!(handles.iter().all(Option::is_none));
    assert_eq!(engine.scheduler().available(), 32)
}
#[test]
fn fixed_noise_matches_reference() {
    let p = FlowInferencePolicy::new_seeded(3, 7, 17, 42);
    parity(CpuRunner::new(&p, 5).unwrap(), &p, 0.);
}
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires hardware Vulkan"]
fn vulkan_fixed_noise_matches_reference() {
    let p = FlowInferencePolicy::new_seeded(3, 7, 17, 42);
    parity(VulkanRunner::new(&p, 5).unwrap(), &p, 1e-4);
}

struct Constant {
    fail: bool,
}
impl ModelRunner for Constant {
    fn layout(&self) -> Layout {
        Layout {
            observation: 1,
            latent: 1,
            batch: 2,
        }
    }
    fn evaluate(&mut self, _: usize, input: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        if std::mem::take(&mut self.fail) {
            out.fill(f32::NAN);
            return Err(EngineError::Runner("retry".into()));
        }
        for (dst, row) in out.iter_mut().zip(input.as_chunks::<10>().0) {
            *dst = if row[9] < 0. { f32::NAN } else { row[9] }
        }
        Ok(())
    }
}
fn engine() -> InferenceEngine<Constant> {
    InferenceEngine::new(Constant { fail: false }, 4, Admission::Continuous).unwrap()
}
#[test]
fn refill_before_long_neighbor_finishes() {
    for mode in [Admission::Continuous, Admission::Static] {
        let mut e = InferenceEngine::new(Constant { fail: false }, 4, mode).unwrap();
        let a = e.submit(1, &[1.], &[0.], 1).unwrap();
        e.submit(2, &[2.], &[0.], 8).unwrap();
        let b = e.submit(3, &[3.], &[0.], 1).unwrap();
        assert_eq!(e.tick().unwrap(), 2);
        assert_eq!(e.poll(&mut [0.]).unwrap().unwrap().id, a);
        let n = e.tick().unwrap();
        if mode == Admission::Continuous {
            assert_eq!(n, 2);
            assert_eq!(e.poll(&mut [0.]).unwrap().unwrap().id, b)
        } else {
            assert_eq!(n, 1);
            assert_eq!(e.scheduler().pending(), 1)
        }
    }
}

#[test]
fn cancellation_backpressure_and_retry() {
    let mut e = engine();
    assert_eq!(e.submit(0, &[], &[0.], 1), Err(EngineError::InvalidRequest));
    assert_eq!(
        e.submit(0, &[1.], &[f32::NAN], 2),
        Err(EngineError::InvalidRequest)
    );
    assert_eq!(
        e.submit(0, &[1.], &[1.], 0),
        Err(EngineError::InvalidRequest)
    );
    let a = e.submit(0, &[1.], &[0.], 8).unwrap();
    let b = e.submit(0, &[1.], &[0.], 2).unwrap();
    let c = e.submit(0, &[1.], &[0.], 3).unwrap();
    let d = e.submit(0, &[-1.], &[0.], 3).unwrap();
    assert_eq!(e.tick().unwrap(), 2);
    assert!(e.cancel(a));
    assert!(!e.cancel(a));
    assert!(e.cancel(c));
    assert_eq!(e.submit(0, &[1.], &[0.], 1), Err(EngineError::Full));
    let mut out = [-1.];
    for (id, steps) in [(a, 1), (c, 0)] {
        let r = e.poll(&mut out).unwrap().unwrap();
        assert_eq!((r.id, r.outcome, r.steps), (id, Outcome::Cancelled, steps));
        assert_eq!(out, [-1.]);
    }
    assert_eq!(e.tick().unwrap(), 2);
    assert!(!e.cancel(b));
    assert_eq!(e.poll(&mut out).unwrap().unwrap().id, d);
    assert_eq!(out, [-1.]);
    assert_eq!(e.poll(&mut []), Err(EngineError::Layout));
    assert_eq!(e.poll(&mut out).unwrap().unwrap().id, b);
    assert_eq!(out, [1.]);
    let fresh = e.submit(0, &[3.], &[7.], 1).unwrap();
    assert!(!e.cancel(b));
    e.tick().unwrap();
    assert_eq!(e.poll(&mut out).unwrap().unwrap().id, fresh);
    assert_eq!(out, [10.]);
    assert_eq!(e.tick(), Ok(0));
}
#[test]
fn failed_dispatch_does_not_advance() {
    let mut e = InferenceEngine::new(Constant { fail: true }, 2, Admission::Continuous).unwrap();
    e.submit(0, &[2.], &[3.], 1).unwrap();
    assert!(matches!(e.tick(), Err(EngineError::Runner(_))));
    assert_eq!(e.scheduler().active(), 1);
    assert_eq!(e.tick(), Ok(1));
    let mut out = [0.];
    assert_eq!(
        e.poll(&mut out).unwrap().unwrap().outcome,
        Outcome::Completed
    );
    assert_eq!(out, [5.]);
}
#[test]
fn bounded_churn() {
    let mut e = engine();
    let bytes = e.pool().bytes();
    let mut accepted = 0;
    let mut terminal = 0;
    for round in 0..25_000 {
        let mut ids = [None; 4];
        for (i, entry) in ids.iter_mut().enumerate() {
            *entry = Some(
                e.submit(i as u64, &[1.], &[round as f32], 1 + (round + i) % 5)
                    .unwrap(),
            );
            accepted += 1;
        }
        e.tick().unwrap();
        if round % 2 == 0 {
            assert!(e.cancel(ids[3].unwrap()))
        }
        if round % 3 == 0 {
            e.cancel(ids[1].unwrap());
        }
        while e.tick().unwrap() > 0 {}
        assert_eq!(e.scheduler().ready(), 4);
        assert_eq!(e.scheduler().available(), 0);
        let mut out = [0.];
        while let Some(event) = e.poll(&mut out).unwrap() {
            assert_eq!(ids[event.tag as usize].take(), Some(event.id));
            assert!(matches!(
                event.outcome,
                Outcome::Completed | Outcome::Cancelled
            ));
            terminal += 1;
        }
        assert_eq!(e.scheduler().available(), 4);
        assert_eq!(e.pool().bytes(), bytes);
    }
    assert_eq!((accepted, terminal), (100000, 100000));
}
#[test]
fn invalid_layout_is_rejected_before_allocation() {
    assert!(matches!(
        InferenceEngine::new(Constant { fail: false }, 1, Admission::Continuous),
        Err(EngineError::Layout)
    ));
    let mut p = FlowInferencePolicy::new_seeded(3, 7, 17, 42);
    p.layers[1].in_dim += 1;
    assert!(matches!(CpuRunner::new(&p, 2), Err(EngineError::Layout)));
}

#[cfg(feature = "diffusion")]
#[test]
fn mixed_ddim_levels_match_serial_updates() {
    struct TimeEpsilon;
    impl ModelRunner for TimeEpsilon {
        fn layout(&self) -> Layout {
            Layout {
                observation: 1,
                latent: 1,
                batch: 2,
            }
        }
        fn evaluate(
            &mut self,
            _: usize,
            input: &[f32],
            out: &mut [f32],
        ) -> Result<(), EngineError> {
            for (y, row) in out.iter_mut().zip(input.as_chunks::<10>().0) {
                *y = row[1] + row[9];
            }
            Ok(())
        }
    }
    let schedule = [0.95, 0.8, 0.5, 0.3, 0.2];
    assert!(Ddim::new(&[0.5, 0.6]).is_err());
    let mut e = InferenceEngine::with_rule(
        TimeEpsilon,
        4,
        Admission::Continuous,
        Ddim::new(&schedule).unwrap(),
    )
    .unwrap();
    assert_eq!(
        e.submit(0, &[1.], &[0.], 6),
        Err(EngineError::InvalidRequest)
    );
    let levels: [&[usize]; 4] = [&[4, 3, 2, 1, 0], &[4], &[4, 2, 0], &[4, 0]];
    let mut expected = [0.5; 4];
    for (tag, indices) in levels.iter().enumerate() {
        e.submit(tag as u64, &[0.2], &[0.5], indices.len()).unwrap();
        for (i, &j) in indices.iter().enumerate() {
            let prev = indices.get(i + 1).map_or(1., |&k| schedule[k]);
            gen_samplers::ddim_step(
                &mut expected[tag..=tag],
                &[0.2 + (std::f32::consts::TAU * (j as f32 / schedule.len() as f32)).sin()],
                schedule[j],
                prev,
                0.,
                &[0.],
            )
            .unwrap();
        }
    }
    let mut done = 0;
    while e.tick().unwrap() > 0 {
        let mut y = [0.];
        while let Some(c) = e.poll(&mut y).unwrap() {
            assert_eq!(c.outcome, Outcome::Completed);
            assert_eq!(y[0], expected[c.tag as usize]);
            done += 1;
        }
    }
    assert_eq!(done, 4);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires hardware Vulkan"]
fn resident_cancellation_and_reuse() {
    let p = FlowInferencePolicy::new_seeded(3, 7, 17, 42);
    let mut e = ResidentRunner::new(&p, 2, 3)
        .unwrap()
        .engine(3, Admission::Continuous)
        .unwrap();
    let mut sc = SamplerScratch::new(&p, 1);
    let obs = [0.1, -0.2, 0.3];
    let mut out = [0.; 7];
    assert_eq!(e.advance(0), Err(EngineError::InvalidRequest));
    for round in 0..64 {
        let noise = [round as f32 / 64.; 7];
        let a = e.submit(0, &obs, &noise, 4).unwrap();
        let b = e.submit(1, &obs, &noise, 37).unwrap();
        let c = e.submit(2, &obs, &noise, 3).unwrap();
        let before = e.resident_stats();
        assert_eq!(e.advance(1).unwrap(), 2);
        assert_eq!(e.resident_stats().readbacks, before.readbacks);
        assert!(e.cancel(a));
        assert!(e.cancel(c));
        for (id, steps) in [(a, 1), (c, 0)] {
            let event = e.poll(&mut out).unwrap().unwrap();
            assert_eq!(
                (event.id, event.outcome, event.steps),
                (id, Outcome::Cancelled, steps)
            );
        }
        let d = e.submit(3, &obs, &[0.75; 7], 3).unwrap();
        let f = e.submit(4, &obs, &[0.25; 7], 1).unwrap();
        assert!(!e.cancel(a));
        for (id, steps, z, evals) in [
            (d, 3, [0.75; 7], 6),
            (f, 1, [0.25; 7], 2),
            (b, 37, noise, 32),
        ] {
            assert_eq!(e.advance(100).unwrap(), evals);
            let event = e.poll(&mut out).unwrap().unwrap();
            assert_eq!(
                (event.id, event.steps, event.outcome),
                (id, steps, Outcome::Completed)
            );
            let mut expected = [0.; 7];
            p.sample_batch_in_place(&obs, &z, 1, steps, &mut expected, &mut sc);
            for (x, y) in out.iter().zip(expected) {
                assert!((x - y).abs() < 1e-4)
            }
        }
        assert_eq!(e.advance(1).unwrap(), 0);
        assert_eq!(e.scheduler().available(), 3);
        let after = e.resident_stats();
        assert_eq!(after.readbacks - before.readbacks, 3);
        assert_eq!(after.downloaded_bytes - before.downloaded_bytes, 3 * 7 * 4);
        assert_eq!(
            after.uploaded_bytes - before.uploaded_bytes,
            4 * 10 * 4 + 7 * 16
        );
    }
}
