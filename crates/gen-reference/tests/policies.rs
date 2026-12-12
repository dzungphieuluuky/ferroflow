use ferroflow::{
    env,
    gen_policy::{DiffusionPolicy, FlowPolicy},
};
use gen_core::*;
use gen_reference::{diffusion, flow, Model, ALL};
use gen_samplers::*;
#[test]
fn packed_and_fallback_parity() -> Result<()> {
    for (b, c, width) in [
        (1, 7, 11),
        (8, 16, 24),
        (8, 13, 24),
        (8, 256, 64),
        (3, 4, 8),
    ] {
        let mut rng = env::Rng::new(42);
        let p = FlowPolicy::new(&mut rng, 3, c, width);
        let z: Vec<_> = (0..b * c).map(|_| rng.normal()).collect();
        let obs: Vec<_> = (0..3 * b).map(|_| rng.normal()).collect();
        let shape = Shape(b, 1, c);
        let mut s = flow::Workspace::new(&p, b);
        let mut out = vec![0.; b * c];
        let cfg = SamplingConfig::unit(Method::Euler, 8);
        let d = flow::Flow(&p).sample_into(&obs, shape, &z, &cfg, &mut out, &mut s)?;
        assert_eq!(d.nfe, 8);
        assert_eq!(d.trace_bytes, 0);
        for i in 0..b {
            let a = p.sample_chunk(&obs[3 * i..][..3], &z[i * c..][..c], 8);
            for (x, y) in a.iter().zip(&out[i * c..]) {
                assert!((x - y).abs() < 1e-5)
            }
        }
    }
    Ok(())
}
#[test]
fn euler_adjoint() -> Result<()> {
    let p = FlowPolicy::new(&mut env::Rng::new(1), 2, 2, 8);
    let f = flow::Flow(&p);
    let sh = Shape(1, 2, 1);
    let obs = [0.2, 0.4];
    let z = [1., 2.];
    let cfg = SamplingConfig::unit(Method::Euler, 5);
    let mut g = [0.; 2];
    f.noise_vjp(&obs, sh, &z, &cfg, &[1., -1.], &mut g)?;
    for i in 0..2 {
        let val = |h| {
            let mut v = z;
            v[i] += h;
            let y = f.sample_from_noise(&obs, sh, &v, &cfg).unwrap();
            y.actions[0] - y.actions[1]
        };
        assert!((g[i] - (val(0.001) - val(-0.001)) / 0.002).abs() < 0.001)
    }
    assert_eq!(
        f.noise_vjp(
            &obs,
            sh,
            &z,
            &SamplingConfig::unit(Method::Heun, 4),
            &z,
            &mut g
        ),
        Err(PolicyError::Unsupported)
    );
    Ok(())
}
#[test]
fn replay_diffusion_with_explicit_innovations() -> Result<()> {
    let p = DiffusionPolicy::new(&mut env::Rng::new(1), 2, 4, 8, 5);
    let shape = Shape(2, 2, 2);
    let obs = [0.25; 4];
    let z = [1.; 8];
    let mut w = diffusion::Workspace::new(&p, 2);
    let mut out = [0.; 8];
    for eta in [0., 0.5, 1.] {
        let policy = diffusion::Diffusion {
            model: &p,
            innovations: &[0.3; 40],
        };
        let y = policy.sample_from_noise(&obs, shape, &z, &eta)?;
        let d = policy.sample_into(&obs, shape, &z, &eta, &mut out, &mut w)?;
        assert_eq!(d.nfe, 5);
        assert_eq!(out.as_slice(), y.actions);
        assert_eq!(y.trace.unwrap().state(5)?, out)
    }
    let bad = diffusion::Diffusion {
        model: &p,
        innovations: &[],
    };
    assert!(bad.sample_from_noise(&obs, shape, &z, &1.).is_err());
    Ok(())
}
#[test]
fn bandit_learning() -> Result<()> {
    for algo in ALL {
        let mut r = Rng::new(42);
        let mut m = Model::default();
        let initial = m.evaluate(algo, 1042)?;
        for _ in 0..2000 {
            let c = if r.uniform() < 0.5 { -1. } else { 1. };
            m.update(algo, c, &mut r)?
        }
        let end = m.evaluate(algo, 1042)?;
        assert!(end.is_finite() && end > initial, "{algo:?}")
    }
    Ok(())
}
