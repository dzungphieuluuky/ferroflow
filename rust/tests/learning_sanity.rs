use ferroflow::{
    env::{ActionRef, ActionSpace, Env, ObsMut, ObsSpec, Rng, Termination},
    fpo, ppo, sac, td3,
};

#[derive(Default)]
struct Bandit {
    sign: f32,
    scores: Vec<f32>,
}
impl Env for Bandit {
    fn obs_spec(&self) -> ObsSpec {
        ObsSpec {
            actor_dim: 2,
            critic_dim: None,
        }
    }
    fn action_space(&self) -> ActionSpace {
        ActionSpace::Continuous { bounds: vec![1.] }
    }
    fn reset(&mut self, _: &mut Rng, out: ObsMut<'_>) {
        self.sign = if self.scores.len().is_multiple_of(2) {
            1.
        } else {
            -1.
        };
        out.actor.copy_from_slice(&[self.sign, 1.]);
    }
    fn step(&mut self, action: ActionRef<'_>, out: ObsMut<'_>) -> (f32, Termination) {
        let a = action.continuous(1);
        let score = -(a[0] - 0.6 * self.sign).powi(2);
        self.scores.push(score);
        out.actor.copy_from_slice(&[self.sign, 1.]);
        (
            score,
            Termination {
                terminated: true,
                truncated: false,
            },
        )
    }
}
fn check(train: impl FnOnce(&mut Bandit) -> f32) {
    let mut env = Bandit::default();
    train(&mut env);
    let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
    let initial = mean(&env.scores[..64]);
    let final_ret = mean(env.scores.last_chunk::<64>().unwrap());
    eprintln!("{initial} -> {final_ret}");
    assert!(
        final_ret > -0.25 && final_ret > initial + 0.15,
        "{initial} -> {final_ret}"
    );
}

#[test]
fn ppo_improves_return_on_quadratic_bandit() {
    check(|env| {
        ppo::run(
            &ppo::Config {
                seed: 1,
                total_steps: 2048,
                rollout_steps: 64,
                actor_hidden: vec![8],
                critic_hidden: vec![8],
                layer_norm: false,
                lr: 0.01,
                update: ferroflow::backend::PpoHyperparams {
                    minibatch: 32,
                    epochs: 4,
                    ..Default::default()
                },
                ..Default::default()
            },
            env,
        )
    })
}
#[test]
fn sac_improves_return_on_quadratic_bandit() {
    check(|env| {
        sac::run(
            &sac::Config {
                seed: 1,
                total_steps: 512,
                learning_starts: 64,
                batch_size: 16,
                buffer_size: 512,
                hidden: 16,
                layer_norm: false,
                policy_lr: 0.003,
                q_lr: 0.005,
                alpha: 0.05,
                autotune: false,
                ..Default::default()
            },
            env,
        )
    })
}
#[test]
fn td3_improves_return_on_quadratic_bandit() {
    check(|env| {
        td3::run(
            &td3::Config {
                seed: 1,
                total_steps: 512,
                learning_starts: 64,
                batch_size: 16,
                buffer_size: 512,
                hidden: 16,
                layer_norm: false,
                lr: 0.005,
                ..Default::default()
            },
            env,
        )
    })
}
#[test]
fn fpo_pp_improves_return_on_quadratic_bandit() {
    check(|env| {
        fpo::run(
            &fpo::Config {
                seed: 1,
                total_steps: 1536,
                rollout_steps: 64,
                minibatch: 32,
                epochs: 3,
                hidden_dim: 8,
                integration_steps: 4,
                num_mc: 2,
                lr: 0.005,
                ..Default::default()
            },
            env,
        )
    })
}
