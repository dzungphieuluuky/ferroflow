//! QF3 (Kim et al., arXiv:2610.08789, equations 3–5).
//! TD3 supplies replay, target smoothing, delayed updates and scalar twin critics.
//! Flow matching operates in normalized action units, critics in environment units.

use crate::env::{Env, Rng};
use crate::fpo::VelocityNet;
use crate::mlp::Net;
use crate::replay::ReplayBatch;
use crate::td3::{self, Policy};
use crate::vec_env::VecEnv;

#[derive(Clone)]
pub struct Config {
    pub td3: td3::Config,
    pub alpha: f32,
    pub cfm_weight: f32,
    pub integration_steps: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            td3: td3::Config::default(),
            alpha: 1.,
            cfm_weight: 0.1,
            integration_steps: 5,
        }
    }
}

#[derive(Clone)]
struct Actor {
    flow: VelocityNet,
    alpha: f32,
    weight: f32,
    steps: usize,
}

impl Config {
    fn actor(&self, rng: &mut Rng, od: usize, ad: usize) -> Actor {
        assert!(self.alpha.is_finite() && self.alpha > 0.);
        assert!(self.cfm_weight.is_finite() && self.cfm_weight >= 0.);
        assert!(self.integration_steps > 0);
        Actor {
            flow: VelocityNet::new(rng, od, ad, self.td3.hidden),
            alpha: self.alpha,
            weight: self.cfm_weight,
            steps: self.integration_steps,
        }
    }
}

// The derivative is zero at either boundary. Do not clip the CFM residual.
pub(crate) fn proposal(action: f32, gap: f32, time: f32, alpha: f32) -> (f32, f32) {
    let remaining = 1. - time;
    (
        action + remaining * gap.clamp(-alpha, alpha),
        if gap.abs() < alpha { remaining } else { 0. },
    )
}

impl Policy for Actor {
    const NAME: &'static str = "qf3";
    fn sample(&self, obs: &[f32], b: usize, rng: &mut Rng) -> Vec<f32> {
        self.flow.euler_sample_batch(obs, b, self.steps, rng)
    }

    fn update(
        &mut self,
        batch: &ReplayBatch,
        bound: &[f32],
        critic: &mut Net,
        rng: &mut Rng,
        lr: f32,
        t: f32,
    ) {
        let b = batch.rew.len();
        let ad = bound.len();
        let times: Vec<_> = (0..b).map(|_| rng.next_f32()).collect();
        let mut target = Vec::with_capacity(b * ad);
        let mut x = Vec::with_capacity(b * ad);
        for (i, &action) in batch.act.iter().enumerate() {
            let noise = rng.normal();
            let velocity = action / bound[i % ad] - noise;
            target.push(velocity);
            x.push(noise + times[i / ad] * velocity);
        }
        let (prediction, cache) = self.flow.forward(&x, &times, &batch.obs, b);
        let mut endpoint = Vec::with_capacity(b * ad);
        let mut jacobian = Vec::with_capacity(b * ad);
        let mut grad = Vec::with_capacity(b * ad);
        for (i, (&v, u)) in prediction.iter().zip(target).enumerate() {
            let scale = bound[i % ad];
            let gap = v - u;
            let (a, j) = proposal(batch.act[i] / scale, gap, times[i / ad], self.alpha);
            endpoint.push(a * scale);
            jacobian.push(j * scale);
            grad.push(2. * self.weight * gap / (b * ad) as f32);
        }
        // action_gradient already includes the minus sign and batch reduction.
        let dq = td3::action_gradient(critic, batch, &endpoint);
        for ((g, j), q) in grad.iter_mut().zip(jacobian).zip(dq) {
            *g += j * q;
        }
        self.flow.net.zero_grad();
        self.flow.net.backward_parameters(&cache, b, &grad);
        self.flow.net.adam_step(lr, t);
    }

    fn polyak_from(&mut self, src: &Self, tau: f32) {
        self.flow.net.polyak_from(&src.flow.net, tau);
    }
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    train_flow(cfg, env).0
}

/// Return the trained velocity network for downstream fine-tuning.
pub fn train_flow(cfg: &Config, env: &mut dyn Env) -> (f32, VelocityNet) {
    train_flow_observed(cfg, env, |_, _| {})
}

/// Inspect the initial and final velocity networks without consuming training noise.
pub fn train_flow_observed(
    cfg: &Config,
    env: &mut dyn Env,
    mut observe: impl FnMut(&VelocityNet, usize),
) -> (f32, VelocityNet) {
    let (ret, actor) = td3::train(
        &cfg.td3,
        env,
        |rng, od, ad| cfg.actor(rng, od, ad),
        |a, n| observe(&a.flow, n),
    );
    (ret, actor.flow)
}

pub fn run_vec(cfg: &Config, env: &mut VecEnv, parallel: bool) -> f32 {
    td3::train_vec(&cfg.td3, env, parallel, |rng, od, ad| {
        cfg.actor(rng, od, ad)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Pendulum;
    #[test]
    fn clipped_coordinates_block_only_q_gradients() {
        for gap in [-2., -1., -0.25, 0.25, 1., 2.] {
            let (x, j) = proposal(0.25, gap, 0.5, 1.);
            assert_eq!(x, 0.25 + 0.5 * gap.clamp(-1., 1.));
            assert_eq!(j, if gap.abs() < 1. { 0.5 } else { 0. });
            if gap.abs() != 1. {
                let loss = |g| {
                    let a = proposal(0.25, g, 0.5, 1.).0;
                    0.1 * g * g - (2. * a).powi(2)
                };
                let fd = (loss(gap + 0.001) - loss(gap - 0.001)) / 0.002;
                assert!((fd - (0.2 * gap - 8. * x * j)).abs() < 0.001);
            }
        }
    }
    #[test]
    fn actor_step_masks_one_coordinate_and_scales_the_other() {
        let cfg = Config {
            alpha: 0.5,
            cfm_weight: 0.2,
            ..Default::default()
        };
        let mut init = Rng::new(19);
        let mut actor = cfg.actor(&mut init, 1, 2);
        let mut critic = Net::new(&mut init, &[3, 1]);
        // Q(s,a) = 3*a0 + 4*a1. Force one coordinate outside the box.
        critic.layers[0].w.copy_from_slice(&[0., 3., 4.]);
        let mut rng = Rng::new(11);
        let mut probe = rng.clone();
        let time = probe.next_f32();
        let noise = [probe.normal(), probe.normal()];
        let gap = [0.25, -1.];
        let last = actor.flow.net.layers.last_mut().unwrap();
        last.b
            .copy_from_slice(&[gap[0] - noise[0], gap[1] - noise[1]]);
        let batch = ReplayBatch {
            obs: vec![0.],
            act: vec![0., 0.],
            sa: vec![0., 0., 0.],
            rew: vec![0.],
            next_obs: vec![0.],
            done: vec![0.],
        };
        actor.update(&batch, &[2., 5.], &mut critic, &mut rng, 0.001, 1.);
        // First Adam moment equals 0.1 times the gradient. CFM is averaged over both axes.
        let moment = &actor.flow.net.layers.last().unwrap().mb;
        assert!((moment[0] - 0.1 * (0.2 * gap[0] - 6. * (1. - time))).abs() < 1e-6);
        assert!((moment[1] - 0.1 * 0.2 * gap[1]).abs() < 1e-6);
        assert_eq!(critic.layers[0].w, [0., 3., 4.]);
    }

    #[test]
    fn single_and_one_lane_training_agree() {
        let cfg = Config {
            td3: td3::Config {
                hidden: 8,
                batch_size: 8,
                learning_starts: 16,
                total_steps: 256,
                ..Default::default()
            },
            ..Default::default()
        };
        let ret = run(&cfg, &mut Pendulum::new(32));
        let mut env = VecEnv::new(vec![Box::new(Pendulum::new(32))]);
        assert!(ret.is_finite() && ret < 0.);
        assert_eq!(ret, run_vec(&cfg, &mut env, false));
    }
}
