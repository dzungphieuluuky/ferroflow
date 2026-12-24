#![cfg(all(feature = "rl", feature = "cpu"))]
use burn::prelude::Device;
use ferroflow::{env::Pendulum, vec_env::VecEnv};
use gen_burn::*;

#[derive(Default)]
struct Progress(Vec<(usize, usize)>);
impl Progress {
    fn observe<B>(&mut self) -> impl FnMut(&B, usize, usize, f32) + '_ {
        |_, t, n, loss| {
            assert!(loss.is_finite());
            self.0.push((t, n));
        }
    }
    fn check(&self, ret: f32) {
        assert!(ret.is_finite());
        assert_eq!(self.0.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 2, 4, 5]);
        assert_eq!(self.0[0].1, 0);
        assert!(self.0.last().unwrap().1 > 0);
    }
}

fn a2c() -> ferroflow::ppo::A2cConfig {
    ferroflow::ppo::A2cConfig {
        total_steps: 5,
        rollout_steps: 2,
        ..Default::default()
    }
}

fn env() -> VecEnv {
    VecEnv::new(vec![Box::new(Pendulum::new(2))])
}

#[test]
fn a2c_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_a2c_observed(&a2c(), &mut env(), &Device::flex(), progress.observe());
    progress.check(ret);
    assert_eq!(
        progress.0.iter().map(|x| x.1).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
}

#[test]
fn tqc_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_tqc_observed(
        &TqcConfig {
            total_steps: 5,
            learning_starts: 3,
            batch_size: 4,
            capacity: 8,
            ..Default::default()
        },
        &mut Pendulum::new(2),
        &Device::flex(),
        2,
        progress.observe(),
    );
    progress.check(ret);
}
