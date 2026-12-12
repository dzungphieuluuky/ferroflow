// PPO for continuous control over any Env and any PolicyBackend.
// Single-env and VecEnv rollouts, GAE, clipped surrogate, optional clipped value loss.

use crate::backend::{PolicyBackend, PpoBatch, PpoUpdateParams, StdBackend};
use crate::env::{Env, Rng};
use crate::mlp::ActorCritic;
use crate::storage::{RolloutShape, TrajectoryStorage};
use std::path::Path;
use std::time::Instant;

/// Preallocated reusable minibatch gather buffers (0 allocations per minibatch update).
struct MinibatchScratch {
    obs: Vec<f32>,
    act: Vec<f32>,
    logp: Vec<f32>,
    val: Vec<f32>,
    adv: Vec<f32>,
    ret: Vec<f32>,
}

impl MinibatchScratch {
    fn new(cap: usize, od: usize, ad: usize) -> Self {
        Self {
            obs: vec![0.0; cap * od],
            act: vec![0.0; cap * ad],
            logp: vec![0.0; cap],
            val: vec![0.0; cap],
            adv: vec![0.0; cap],
            ret: vec![0.0; cap],
        }
    }
}

#[derive(Clone)]
pub struct Config {
    pub seed: u64,
    pub total_steps: usize,
    pub lr: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub rollout_steps: usize,
    pub epochs: usize,
    pub minibatch: usize,
    pub clip: f32,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub max_grad_norm: f32,
    pub clip_vloss: bool,
    pub target_kl: Option<f32>,
    pub norm_reward: bool,
    pub load_checkpoint: Option<String>,
    pub save_checkpoint: Option<String>,
    pub parallel_steps: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 1,
            total_steps: 100_000,
            lr: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            rollout_steps: 2048,
            epochs: 10,
            minibatch: 64,
            clip: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            max_grad_norm: 0.5,
            clip_vloss: false,
            target_kl: Some(0.02),
            norm_reward: true,
            load_checkpoint: None,
            save_checkpoint: None,
            parallel_steps: false,
        }
    }
}

struct RewardNormalizer {
    mean: f64,
    var: f64,
    count: f64,
    ret: Vec<f32>,
    gamma: f32,
}

impl RewardNormalizer {
    fn new(n_envs: usize, gamma: f32) -> Self {
        RewardNormalizer {
            mean: 0.0,
            var: 1.0,
            count: 1e-4,
            ret: vec![0.0; n_envs],
            gamma,
        }
    }

    fn normalize(&mut self, env_idx: usize, reward: f32, done: bool) -> f32 {
        self.ret[env_idx] = self.ret[env_idx] * self.gamma + reward;
        let x = self.ret[env_idx] as f64;
        self.count += 1.0;
        let delta = x - self.mean;
        self.mean += delta / self.count;
        let delta2 = x - self.mean;
        // Welford M2 tracked via var * count
        let m2 = self.var * (self.count - 1.0) + delta * delta2;
        self.var = (m2 / self.count).max(1e-8);
        if done {
            self.ret[env_idx] = 0.0;
        }
        (reward / (self.var.sqrt() as f32 + 1e-8)).clamp(-10.0, 10.0)
    }
}

pub fn gae(
    rewards: &[f32],
    values: &[f32],
    dones: &[f32],
    last_value: f32,
    gamma: f32,
    lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    let mut adv = vec![0.0f32; n];
    let mut last = 0.0f32;
    for i in (0..n).rev() {
        let next_v = if i + 1 == n {
            last_value
        } else {
            values[i + 1]
        };
        let next_nd = 1.0 - dones[i];
        let delta = rewards[i] + gamma * next_v * next_nd - values[i];
        last = delta + gamma * lambda * next_nd * last;
        adv[i] = last;
    }
    let ret: Vec<f32> = adv.iter().zip(values.iter()).map(|(a, v)| a + v).collect();
    (adv, ret)
}

pub fn bench_single_env(env: &mut dyn Env, steps: usize, seed: u64) -> (f64, f64) {
    let mut rng = Rng::new(seed);
    let net = ActorCritic::new(&mut rng, env.obs_dim(), env.act_dim(), env.act_bound());
    let mut obs = env.reset(&mut rng);
    let t0 = Instant::now();
    for _ in 0..steps {
        let (a, _, _, _) = net.act(&mut rng, &obs);
        let (next, _, done) = env.step(&a);
        obs = next;
        if done {
            obs = env.reset(&mut rng);
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    (steps as f64 / elapsed, elapsed / steps as f64 * 1000.0)
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    let mut rng = Rng::new(cfg.seed);
    let mut backend = StdBackend::new(&mut rng, env.obs_dim(), env.act_dim(), env.act_bound());
    run_with_backend(cfg, env, &mut backend, &mut rng)
}

pub fn run_with_backend<B: PolicyBackend>(
    cfg: &Config,
    env: &mut dyn Env,
    backend: &mut B,
    rng: &mut Rng,
) -> f32 {
    let od = env.obs_dim();
    let ad = env.act_dim();
    assert_eq!(backend.obs_dim(), od, "backend obs dim mismatch");
    assert_eq!(backend.act_dim(), ad, "backend act dim mismatch");
    if let Some(p) = &cfg.load_checkpoint {
        backend
            .load_checkpoint(Path::new(p))
            .expect("load checkpoint");
    }
    let mut obs = env.reset(rng);
    let n = cfg.rollout_steps;
    let mut global = 0usize;
    let total_iters = cfg.total_steps / n;
    let mut recent: Vec<f32> = Vec::new();
    let mut ep_ret = 0.0f32;
    let mut rew_norm = RewardNormalizer::new(1, cfg.gamma);
    let mut storage = TrajectoryStorage::new(RolloutShape::new(n, 1, od, ad).unwrap());
    let mut mb_scratch = MinibatchScratch::new(cfg.minibatch.min(n), od, ad);
    let mut order: Vec<usize> = (0..n).collect();
    let start = Instant::now();
    for iter in 0..total_iters {
        for step in 0..n {
            global += 1;
            let (a, logp, _, value) = backend.act(rng, &obs);
            let (next, rew, terminated, truncated) = env.step_ex(&a);
            let done = terminated || truncated;
            let scaled_rew = if cfg.norm_reward {
                rew_norm.normalize(0, rew, done)
            } else {
                rew
            };
            let boot_rew = if truncated && !terminated {
                scaled_rew + cfg.gamma * backend.value(&next)
            } else {
                scaled_rew
            };
            let d_f = if done { 1.0 } else { 0.0 };
            storage
                .write_step(step, &obs, &a, &[logp], &[boot_rew], &[d_f], &[value])
                .unwrap();
            ep_ret += rew;
            obs = next;
            if done {
                recent.push(ep_ret);
                if recent.len() > 20 {
                    recent.remove(0);
                }
                ep_ret = 0.0;
                obs = env.reset(rng);
            }
        }
        let last_value = backend.value(&obs);
        storage
            .compute_gae(&[last_value], cfg.gamma, cfg.gae_lambda)
            .unwrap();
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let params = PpoUpdateParams {
            lr: lr_now,
            clip: cfg.clip,
            vf_coef: cfg.vf_coef,
            ent_coef: cfg.ent_coef,
            max_grad_norm: cfg.max_grad_norm,
            clip_vloss: cfg.clip_vloss,
        };
        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, rng);
            let mut start_idx = 0usize;
            let mut kl_sum = 0.0f32;
            let mut mb_count = 0usize;
            while start_idx != n {
                let end = (start_idx + cfg.minibatch).min(n);
                let mb = &order[start_idx..end];
                let st = update_minibatch(backend, &storage, &mut mb_scratch, mb, &params);
                kl_sum += st.approx_kl;
                mb_count += 1;
                start_idx = end;
            }
            if let Some(tkl) = cfg.target_kl {
                if mb_count > 0 && kl_sum / mb_count as f32 > tkl {
                    break;
                }
            }
        }
        if iter % 10 == 9 || iter + 1 == total_iters {
            let mean_ret = if recent.is_empty() {
                0.0
            } else {
                recent.iter().sum::<f32>() / recent.len() as f32
            };
            let v_mse: f32 = storage
                .val
                .iter()
                .zip(storage.ret.iter())
                .map(|(v, r)| (v - r) * (v - r))
                .sum::<f32>()
                / n as f32;
            println!(
                "iter {}/{} steps {} ep_return {:.1} v_mse {:.1} log_std {:.2} elapsed {:.1}s",
                iter + 1,
                total_iters,
                global,
                mean_ret,
                v_mse,
                backend.log_std_mean(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    if let Some(p) = &cfg.save_checkpoint {
        backend
            .save_checkpoint(Path::new(p))
            .expect("save checkpoint");
    }
    if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    }
}

// Batched PPO over a VecEnv. cfg.rollout_steps is steps per env per
// iteration, so each iteration collects rollout_steps by num_envs samples.
// cfg.total_steps counts env steps across all envs.
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv) -> f32 {
    let mut rng = Rng::new(cfg.seed);
    let mut backend = StdBackend::new(&mut rng, venv.obs_dim(), venv.act_dim(), venv.act_bound());
    run_vec_with_backend(cfg, venv, &mut backend, &mut rng)
}

pub fn run_vec_with_backend<B: PolicyBackend>(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
) -> f32 {
    let od = venv.obs_dim();
    let ad = venv.act_dim();
    let n_envs = venv.num_envs();
    assert_eq!(backend.obs_dim(), od, "backend obs dim mismatch");
    assert_eq!(backend.act_dim(), ad, "backend act dim mismatch");
    if let Some(p) = &cfg.load_checkpoint {
        backend
            .load_checkpoint(Path::new(p))
            .expect("load checkpoint");
    }
    let mut obs = venv.reset_all(rng);
    let steps_per_env = cfg.rollout_steps;
    let batch = steps_per_env * n_envs;
    let total_iters = cfg.total_steps / batch;
    let mut global = 0usize;
    let mut recent: Vec<f32> = Vec::new();
    let mut ep_ret = vec![0.0f32; n_envs];
    let mut rew_norm = RewardNormalizer::new(n_envs, cfg.gamma);
    let mut storage =
        TrajectoryStorage::new(RolloutShape::new(steps_per_env, n_envs, od, ad).unwrap());
    let mut mb_scratch = MinibatchScratch::new(cfg.minibatch.min(batch), od, ad);
    let mut order: Vec<usize> = (0..batch).collect();
    let mut step_rew = vec![0.0f32; n_envs];
    let start = Instant::now();
    for iter in 0..total_iters {
        for step in 0..steps_per_env {
            let (actions, logps, vals) = backend.act_batch(rng, &obs, n_envs);
            let (next, rews, dones, trunc_obs) = if cfg.parallel_steps {
                venv.step_batch_par_ex(&actions, rng)
            } else {
                venv.step_batch_ex(&actions, rng)
            };
            for e in 0..n_envs {
                let done = dones[e] == 1.0;
                step_rew[e] = if cfg.norm_reward {
                    rew_norm.normalize(e, rews[e], done)
                } else {
                    rews[e]
                };
                ep_ret[e] += rews[e];
                if done {
                    recent.push(ep_ret[e]);
                    if recent.len() > 20 {
                        recent.remove(0);
                    }
                    ep_ret[e] = 0.0;
                }
            }
            for (e, fobs) in trunc_obs {
                step_rew[e] += cfg.gamma * backend.value(&fobs);
            }
            storage
                .write_step(step, &obs, &actions, &logps, &step_rew, &dones, &vals)
                .unwrap();
            global += n_envs;
            obs = next;
        }
        let last_values = backend.value_batch(&obs, n_envs);
        storage
            .compute_gae(&last_values, cfg.gamma, cfg.gae_lambda)
            .unwrap();
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let params = PpoUpdateParams {
            lr: lr_now,
            clip: cfg.clip,
            vf_coef: cfg.vf_coef,
            ent_coef: cfg.ent_coef,
            max_grad_norm: cfg.max_grad_norm,
            clip_vloss: cfg.clip_vloss,
        };
        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, rng);
            let mut start_idx = 0usize;
            let mut kl_sum = 0.0f32;
            let mut mb_count = 0usize;
            while start_idx != batch {
                let end = (start_idx + cfg.minibatch).min(batch);
                let mb = &order[start_idx..end];
                let st = update_minibatch(backend, &storage, &mut mb_scratch, mb, &params);
                kl_sum += st.approx_kl;
                mb_count += 1;
                start_idx = end;
            }
            if let Some(tkl) = cfg.target_kl {
                if mb_count > 0 && kl_sum / mb_count as f32 > tkl {
                    break;
                }
            }
        }
        if iter % 10 == 9 || iter + 1 == total_iters {
            let mean_ret = if recent.is_empty() {
                0.0
            } else {
                recent.iter().sum::<f32>() / recent.len() as f32
            };
            let v_mse: f32 = storage
                .val
                .iter()
                .zip(storage.ret.iter())
                .map(|(v, r)| (v - r) * (v - r))
                .sum::<f32>()
                / batch as f32;
            println!(
                "iter {}/{} steps {} ep_return {:.1} v_mse {:.1} log_std {:.2} elapsed {:.1}s",
                iter + 1,
                total_iters,
                global,
                mean_ret,
                v_mse,
                backend.log_std_mean(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    if let Some(p) = &cfg.save_checkpoint {
        backend
            .save_checkpoint(Path::new(p))
            .expect("save checkpoint");
    }
    if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    }
}

fn shuffle(v: &mut [usize], rng: &mut Rng) {
    let mut i = v.len() - 1;
    while i > 0 {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
        i -= 1;
    }
}

fn update_minibatch<B: PolicyBackend>(
    backend: &mut B,
    st: &TrajectoryStorage,
    sc: &mut MinibatchScratch,
    mb: &[usize],
    params: &PpoUpdateParams,
) -> crate::backend::UpdateStats {
    let b = mb.len();
    let od = st.shape.obs_dim;
    let ad = st.shape.act_dim;
    for (k, &i) in mb.iter().enumerate() {
        sc.obs[k * od..(k + 1) * od].copy_from_slice(&st.obs[i * od..(i + 1) * od]);
        sc.act[k * ad..(k + 1) * ad].copy_from_slice(&st.act[i * ad..(i + 1) * ad]);
        sc.logp[k] = st.logp[i];
        sc.val[k] = st.val[i];
        sc.adv[k] = st.adv[i];
        sc.ret[k] = st.ret[i];
    }
    let adv_b = &mut sc.adv[..b];
    let mean_a: f32 = adv_b.iter().sum::<f32>() / b as f32;
    let var_a: f32 = adv_b
        .iter()
        .map(|a| (a - mean_a) * (a - mean_a))
        .sum::<f32>()
        / b as f32;
    let std_a = var_a.sqrt() + 1e-8;
    for a in adv_b.iter_mut() {
        *a = (*a - mean_a) / std_a;
    }
    let batch = PpoBatch {
        batch_size: b,
        obs: &sc.obs[..b * od],
        act: &sc.act[..b * ad],
        old_logp: &sc.logp[..b],
        old_val: &sc.val[..b],
        adv: &sc.adv[..b],
        ret: &sc.ret[..b],
    };
    backend.ppo_update(&batch, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_vec_smoke_pendulum() {
        use crate::env::Pendulum;
        use crate::vec_env::VecEnv;
        let envs: Vec<Box<dyn Env>> = (0..4)
            .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
            .collect();
        let mut venv = VecEnv::new(envs);
        let cfg = Config {
            total_steps: 4096,
            rollout_steps: 64,
            epochs: 2,
            minibatch: 32,
            ..Default::default()
        };
        let ret = run_vec(&cfg, &mut venv);
        assert!(ret.is_finite());
    }

    #[test]
    fn gae_hand_case() {
        let r = vec![1.0, 1.0, 1.0];
        let v = vec![0.0, 0.0, 0.0];
        let d = vec![0.0, 0.0, 1.0];
        let (adv, ret) = gae(&r, &v, &d, 0.0, 1.0, 1.0);
        assert!(adv[0] == 3.0);
        assert!(adv[1] == 2.0);
        assert!(adv[2] == 1.0);
        assert!(ret[0] == 3.0);
    }

    #[test]
    fn old_policy_ratio_is_one_at_unchanged_params() {
        use crate::backend::{PolicyBackend, PpoBatch, PpoUpdateParams, StdBackend};
        let mut rng = Rng::new(7);
        let mut be = StdBackend::new(&mut rng, 3, 1, vec![2.0]);
        let obs = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        let (act, logp, val) = be.act_batch(&mut rng, &obs, 2);
        let batch = PpoBatch {
            batch_size: 2,
            obs: &obs,
            act: &act,
            old_logp: &logp,
            old_val: &val,
            adv: &[1.0, -1.0],
            ret: &val,
        };
        let params = PpoUpdateParams {
            lr: 0.0,
            clip: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            max_grad_norm: 0.5,
            clip_vloss: false,
        };
        let st = be.ppo_update(&batch, &params);
        assert!(
            st.approx_kl.abs() < 1e-6,
            "expected ~0 KL, got {}",
            st.approx_kl
        );
    }
}
