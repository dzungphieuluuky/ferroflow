//! Two equiprobable conditional modes, with held-out contexts and noise.
use ferroflow::{
    env::Rng,
    gen_policy::{DiffusionPolicy, FlowPolicy},
};
use std::time::Instant;

fn main() {
    println!("policy,seed,updates,examples,train_mse,eval_mode_mae,positive_fraction,training_s");
    for seed in 11..=15 {
        for diffusion in [false, true] {
            let mut rng = Rng::new(seed);
            let mut init = Rng::new(seed + 1000);
            let mut f = FlowPolicy::new(&mut init, 1, 1, 32);
            let mut d = DiffusionPolicy::new(&mut Rng::new(seed + 1000), 1, 1, 32, 100);
            let mut loss = 0.;
            let mut train_s = 0.;
            for step in 0..=2000 {
                if step % 500 == 0 {
                    let mut eval = Rng::new(500001);
                    let mut chain = Rng::new(600001);
                    let mut err = 0.;
                    let mut pos = 0;
                    for _ in 0..512 {
                        let c = eval.uniform(-1., 1.);
                        let z = [eval.normal()];
                        let x = if diffusion {
                            d.sample_chunk(&[c], &z, &mut chain).0[0]
                        } else {
                            f.sample_chunk(&[c], &z, 16)[0]
                        };
                        assert!(x.is_finite());
                        let residual = x - 0.5 * c;
                        err += (residual.abs() - 0.75).abs();
                        pos += usize::from(residual > 0.);
                    }
                    let label = if diffusion { "diffusion" } else { "flow" };
                    let avg = if step == 0 {
                        String::new()
                    } else {
                        (loss / 500.).to_string()
                    };
                    println!(
                        "{label},{seed},{step},{},{avg},{},{},{train_s}",
                        step * 64,
                        err / 512.,
                        pos as f32 / 512.
                    );
                    loss = 0.;
                }
                if step == 2000 {
                    break;
                }
                let start = Instant::now();
                let mut obs = [0.; 64];
                let mut act = [0.; 64];
                for (x, y) in obs.iter_mut().zip(&mut act) {
                    *x = rng.uniform(-1., 1.);
                    *y = 0.5 * *x + if rng.next_f32() < 0.5 { -0.75 } else { 0.75 };
                }
                loss += if diffusion {
                    d.train_step(&obs, &act, 64, 0.001, &mut rng)
                } else {
                    f.train_step(&obs, &act, 64, 0.001, &mut rng)
                };
                assert!(loss.is_finite());
                train_s += start.elapsed().as_secs_f64();
            }
        }
    }
}
