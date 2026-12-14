#![cfg(all(feature = "rl", feature = "cpu"))]
use burn::prelude::Device;
use ferroflow::{env::Pendulum, vec_env::VecEnv};
use gen_burn::*;
#[path = "../examples/shared/toy_reach.rs"]
mod toy_reach;

#[derive(Default)]
struct Progress(Vec<(usize, usize)>);
impl Progress {
    fn observe<B>(&mut self) -> impl FnMut(&B, usize, usize, f32) + '_ {
        |_, t, n, loss| {
            assert!(loss.is_finite());
            self.0.push((t, n));
        }
    }
    fn check(self, ret: f32) {
        assert!(ret.is_finite());
        assert_eq!(self.0.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 2, 4, 5]);
        assert_eq!(self.0[0].1, 0);
        assert!(self.0.last().unwrap().1 > 0);
    }
}
fn ddpg() -> ferroflow::td3::Config {
    ferroflow::td3::Config {
        total_steps: 5,
        learning_starts: 3,
        batch_size: 4,
        buffer_size: 32,
        ..Default::default()
    }
}
fn ppo() -> ferroflow::ppo::Config {
    ferroflow::ppo::Config {
        total_steps: 5,
        rollout_steps: 2,
        minibatch: 2,
        epochs: 1,
        ..Default::default()
    }
}
fn env() -> VecEnv {
    VecEnv::new(vec![Box::new(Pendulum::new(2))])
}
#[test]
fn ddpg_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_ddpg_observed(
        &ddpg(),
        &mut Pendulum::new(2),
        &Device::flex(),
        2,
        progress.observe(),
    );
    progress.check(ret);
}
#[test]
fn her_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_her_ddpg_observed(
        &HerConfig {
            ddpg: ddpg(),
            future_goals_per_transition: 1,
        },
        &mut toy_reach::ToyReach::new(),
        &Device::flex(),
        2,
        progress.observe(),
    );
    progress.check(ret);
}
#[test]
fn a2c_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_a2c_observed(&ppo(), &mut env(), &Device::flex(), progress.observe());
    progress.check(ret);
}
#[test]
fn rnd_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_rnd_ppo_observed(
        &RndPpoConfig {
            ppo: ppo(),
            ..Default::default()
        },
        &mut env(),
        &Device::flex(),
        progress.observe(),
    );
    progress.check(ret);
}
#[test]
fn c51_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_c51_cartpole_observed(
        &C51Config {
            total_steps: 5,
            learning_starts: 3,
            batch_size: 4,
            capacity: 8,
            ..Default::default()
        },
        &Device::flex(),
        2,
        progress.observe(),
    );
    progress.check(ret);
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
#[test]
fn qdagger_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_qdagger_cartpole_observed(
        &QdaggerConfig {
            total_steps: 5,
            learning_starts: 3,
            batch_size: 4,
            capacity: 8,
            ..Default::default()
        },
        &Device::flex(),
        |_| [0., 1.],
        2,
        progress.observe(),
    );
    progress.check(ret);
}
#[test]
fn ppg_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_ppg_cartpole_observed(
        &PpgConfig {
            total_steps: 5,
            rollout_steps: 2,
            policy_epochs: 1,
            aux_epochs: 1,
            aux_every: 2,
            ..Default::default()
        },
        &Device::flex(),
        2,
        progress.observe(),
    );
    progress.check(ret);
}
#[test]
fn recurrent_loop() {
    let mut progress = Progress::default();
    let ret = run_burn_recurrent_ppo_cartpole_observed(
        &RecurrentPpoConfig {
            total_steps: 5,
            rollout_steps: 2,
            epochs: 1,
            ..Default::default()
        },
        &Device::flex(),
        2,
        progress.observe(),
    );
    progress.check(ret);
}

#[test]
#[should_panic(expected = "learning_starts must be below total_steps")]
fn ddpg_rejects_warmup_only() {
    let cfg = ferroflow::td3::Config {
        learning_starts: 5,
        ..ddpg()
    };
    run_burn_ddpg(&cfg, &mut Pendulum::new(2), &Device::flex());
}
#[test]
#[should_panic(expected = "replay must be able to fill")]
fn her_rejects_insufficient_capacity() {
    let cfg = HerConfig {
        ddpg: ferroflow::td3::Config {
            buffer_size: 3,
            ..ddpg()
        },
        future_goals_per_transition: 1,
    };
    run_burn_her_ddpg(&cfg, &mut toy_reach::ToyReach::new(), &Device::flex());
}
