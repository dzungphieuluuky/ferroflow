//! Shared deterministic FP32 fixture for the PyTorch integration tests.
use gen_core::{GaussianTransition, Result};
use gen_objectives::*;
use gen_samplers::*;

fn main() -> Result<()> {
    let clean = [1., -0.5, 2., 0.25];
    let noise = [-0.25, 1., 0.5, -1.];
    let pred = [0.25, 0.5, -1.5, 1.];
    let valid = [true, false];
    let mut y = [0.; 4];
    let alpha: f32 = 0.36;
    let p = Path {
        a: alpha.sqrt(),
        b: (1. - alpha).sqrt(),
        da: 0.,
        db: 0.,
    };
    let mut x = [0.; 4];
    add_noise(p, &clean, &noise, &mut x)?;
    println!("add_noise {x:?}");
    println!("compute_snr {}", compute_snr(p));
    predict_x0(p, Prediction::Noise, &x, &noise, &mut y)?;
    println!("predict_x0 {y:?}");
    for (name, kind) in [("score", Prediction::Score), ("v", Prediction::V)] {
        convert_prediction(p, Prediction::Noise, kind, &x, &noise, &mut y)?;
        println!("{name} {y:?}");
    }
    interpolate_path(linear(0.3), &clean, &noise, &mut y)?;
    println!("interpolate_path {y:?}");
    compute_target_velocity(linear(0.3), &clean, &noise, &mut y)?;
    println!("compute_target_velocity {y:?}");
    let loss = flow_matching_loss(&pred, &clean, &valid, 1.5, &mut y)?;
    println!("mse {loss}");
    println!("gradient {y:?}");
    println!("masked_reduce {}", masked_reduce(&clean, &valid)?);
    let mut state = clean;
    euler_step(&mut state, &pred, 0.25)?;
    println!("euler_step {state:?}");
    state = clean;
    heun_step(
        &mut |x: &[f32], t, out: &mut [f32]| {
            for (o, &v) in out.iter_mut().zip(x) {
                *o = v + t
            }
            Ok(())
        },
        &mut state,
        0.25,
        0.25,
        &mut Scratch::default(),
    )?;
    println!("heun_step {state:?}");
    state = clean;
    ddim_step(&mut state, &pred, alpha, 0.75, 0., &noise)?;
    println!("ddim_step {state:?}");
    state = clean;
    ddpm_step(&mut state, &pred, alpha, 0.75, &noise)?;
    println!("ddpm_step {state:?}");
    let step = transition_log_prob(
        &clean,
        GaussianTransition {
            mean: &pred,
            std: &[0.8; 4],
        },
    )?;
    println!("transition_log_prob {}", step.0);
    println!("path_log_prob {}", path_log_prob(-0.5, &[step, step])?.0);
    let ratio = compute_flow_surrogate_ratio(0.25, 0.35)?;
    println!("compute_flow_surrogate_ratio {}", ratio.0);
    println!("ppo_clip_loss {}", ppo_clip_loss(ratio.0, 2., 0.2)?.0);
    Ok(())
}
