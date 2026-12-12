// PPO for continuous control over any Env and any PolicyBackend.
// Single-env and VecEnv rollouts, GAE, clipped surrogate, optional clipped value loss.

use crate::backend::{PolicyBackend, PpoBatch, PpoUpdateParams, StdBackend};
use crate::collector::{Collector, Envs};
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
    train(cfg, Envs::Single(env), backend, rng)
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
    train(cfg, Envs::Batch(venv, cfg.parallel_steps), backend, rng)
}
/// Exact-budget PPO with a read-only observer at initialization and after every update.
/// The observer owns any evaluation environments and RNGs; its time is excluded
/// from the reported training time. The ordinary PPO entry points retain their
/// historical full-rollout budget behavior.
pub fn run_vec_observed(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut StdBackend,
    rng: &mut Rng,
    observe: impl FnMut(&StdBackend, usize, f64),
) -> f32 {
    train_observed(
        cfg,
        Envs::Batch(venv, cfg.parallel_steps),
        backend,
        rng,
        true,
        observe,
    )
}

fn train<B: PolicyBackend>(cfg: &Config, envs: Envs<'_>, backend: &mut B, rng: &mut Rng) -> f32 {
    train_observed(cfg, envs, backend, rng, false, |_, _, _| {})
}

fn train_observed<B: PolicyBackend>(
    cfg: &Config,
    envs: Envs<'_>,
    backend: &mut B,
    rng: &mut Rng,
    exact_budget: bool,
    mut observe: impl FnMut(&B, usize, f64),
) -> f32 {
    let (od, ad, n_envs) = envs.shape();
    let single = envs.single();
    assert_eq!(backend.obs_dim(), od, "backend obs dim mismatch");
    assert_eq!(backend.act_dim(), ad, "backend act dim mismatch");
    if let Some(p) = &cfg.load_checkpoint {
        backend
            .load_checkpoint(Path::new(p))
            .expect("load checkpoint");
    }
    let (mut rollout, mut obs) = Collector::start(envs, rng);
    let steps_per_env = cfg.rollout_steps;
    let batch = steps_per_env * n_envs;
    let total_iters = if exact_budget {
        assert!(n_envs > 0 && steps_per_env > 0 && cfg.minibatch > 0 && cfg.epochs > 0);
        assert!(
            cfg.total_steps > 0 && cfg.total_steps.is_multiple_of(n_envs),
            "exact budget must be a positive multiple of environment count"
        );
        cfg.total_steps.div_ceil(batch)
    } else {
        cfg.total_steps / batch
    };
    let mut global = 0usize;
    let mut rew_norm = RewardNormalizer::new(n_envs, cfg.gamma);
    let mut storage =
        TrajectoryStorage::new(RolloutShape::new(steps_per_env, n_envs, od, ad).unwrap());
    let mut mb_scratch = MinibatchScratch::new(cfg.minibatch.min(batch), od, ad);
    let mut order: Vec<usize> = (0..batch).collect();
    let (mut logps, mut vals) = (vec![0.], vec![0.]);
    let start = Instant::now();
    let mut observer_time = std::time::Duration::ZERO;
    if exact_budget {
        let t = Instant::now();
        observe(backend, 0, 0.0);
        observer_time += t.elapsed();
    }
    for iter in 0..total_iters {
        let steps_this = if exact_budget {
            steps_per_env.min((cfg.total_steps - global) / n_envs)
        } else {
            steps_per_env
        };
        let batch = steps_this * n_envs;
        if steps_this != steps_per_env {
            storage =
                TrajectoryStorage::new(RolloutShape::new(steps_this, n_envs, od, ad).unwrap());
            // The preceding order is a shuffled permutation of a larger batch.
            // Rebuild it rather than truncating to potentially invalid indices.
            order.clear();
            order.extend(0..batch);
        }
        for step in 0..steps_this {
            // Scalar backends may implement act and act_batch differently.
            let actions;
            if single {
                (actions, logps[0], _, vals[0]) = backend.act(rng, &obs);
            } else {
                (actions, logps, vals) = backend.act_batch(rng, &obs, n_envs);
            }
            if exact_budget {
                assert!(
                    obs.iter()
                        .chain(&actions)
                        .chain(&logps)
                        .chain(&vals)
                        .all(|v| v.is_finite()),
                    "nonfinite policy rollout"
                );
            }
            let next = rollout.step(&actions, rng, None);
            if exact_budget {
                assert!(
                    next.iter().chain(&rollout.rewards).all(|v| v.is_finite()),
                    "nonfinite environment rollout"
                );
            }
            if cfg.norm_reward {
                for (i, r) in rollout.rewards.iter_mut().enumerate() {
                    *r = rew_norm.normalize(i, *r, rollout.dones[i] == 1.);
                }
            }
            for (i, last) in &rollout.timeouts {
                rollout.rewards[*i] += cfg.gamma * backend.value(last);
            }
            storage
                .write_step(
                    step,
                    &obs,
                    &actions,
                    &logps,
                    &rollout.rewards,
                    &rollout.dones,
                    &vals,
                )
                .unwrap();
            global += n_envs;
            obs = next;
        }
        let last_values = if single {
            vec![backend.value(&obs)]
        } else {
            backend.value_batch(&obs, n_envs)
        };
        storage
            .compute_gae(&last_values, cfg.gamma, cfg.gae_lambda)
            .unwrap();
        if exact_budget {
            assert!(
                last_values
                    .iter()
                    .chain(&storage.adv)
                    .chain(&storage.ret)
                    .all(|v| v.is_finite()),
                "nonfinite PPO targets"
            );
        }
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
                if exact_budget {
                    assert!(
                        [st.pg_loss, st.vf_loss, st.entropy, st.approx_kl]
                            .iter()
                            .all(|v| v.is_finite()),
                        "nonfinite PPO update"
                    );
                }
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
        if exact_budget {
            let train_s = start.elapsed().saturating_sub(observer_time).as_secs_f64();
            let t = Instant::now();
            observe(backend, global, train_s);
            observer_time += t.elapsed();
        }
        if iter % 10 == 9 || iter + 1 == total_iters {
            let mean_ret = rollout.average();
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
                start.elapsed().saturating_sub(observer_time).as_secs_f64()
            );
        }
    }
    if exact_budget {
        assert_eq!(global, cfg.total_steps);
    }
    if let Some(p) = &cfg.save_checkpoint {
        backend
            .save_checkpoint(Path::new(p))
            .expect("save checkpoint");
    }
    rollout.average()
}

pub(crate) fn shuffle(v: &mut [usize], rng: &mut Rng) {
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

    fn observed_test_env() -> crate::vec_env::VecEnv {
        use crate::env::Pendulum;
        crate::vec_env::VecEnv::new(
            (0..4)
                .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
                .collect(),
        )
    }

    #[test]
    fn observed_training_preserves_full_rollout_updates() {
        let cfg = Config {
            total_steps: 128,
            rollout_steps: 16,
            epochs: 1,
            minibatch: 16,
            ..Default::default()
        };
        let mut a = observed_test_env();
        let mut b = observed_test_env();
        let mut ra = Rng::new(cfg.seed);
        let mut rb = Rng::new(cfg.seed);
        let mut ba = StdBackend::new(&mut ra, a.obs_dim(), a.act_dim(), a.act_bound());
        let mut bb = StdBackend::new(&mut rb, b.obs_dim(), b.act_dim(), b.act_bound());
        let legacy = run_vec_with_backend(&cfg, &mut a, &mut ba, &mut ra);
        let mut observed = Vec::new();
        let result = run_vec_observed(&cfg, &mut b, &mut bb, &mut rb, |policy, steps, seconds| {
            assert!(seconds.is_finite() && seconds >= 0.0);
            let mut independent_rng = Rng::new(99991);
            let _ = policy.act(&mut independent_rng, &[0.0, 1.0, 0.0]);
            observed.push(steps);
        });
        assert_eq!(observed, [0, 64, 128]);
        assert_eq!(legacy.to_bits(), result.to_bits());
        assert_eq!(ra.next_u64(), rb.next_u64());
        assert_eq!(ba.adam_t.to_bits(), bb.adam_t.to_bits());
        assert_eq!(ba.net.log_std.to_bits(), bb.net.log_std.to_bits());
        for (la, lb) in ba
            .net
            .actor
            .layers
            .iter()
            .chain(&ba.net.critic.layers)
            .zip(bb.net.actor.layers.iter().chain(&bb.net.critic.layers))
        {
            assert_eq!(la.w, lb.w);
            assert_eq!(la.b, lb.b);
            assert_eq!(la.mw, lb.mw);
            assert_eq!(la.vw, lb.vw);
        }
    }

    #[test]
    fn observed_training_collects_final_partial_rollout() {
        let cfg = Config {
            total_steps: 132,
            rollout_steps: 16,
            epochs: 1,
            minibatch: 16,
            ..Default::default()
        };
        let mut env = observed_test_env();
        let mut rng = Rng::new(cfg.seed);
        let mut backend = StdBackend::new(&mut rng, env.obs_dim(), env.act_dim(), env.act_bound());
        let mut steps = Vec::new();
        let ret = run_vec_observed(&cfg, &mut env, &mut backend, &mut rng, |_, n, _| {
            steps.push(n)
        });
        assert_eq!(steps, [0, 64, 128, 132]);
        assert!(ret.is_finite());
        assert_eq!(backend.adam_t, 10.0);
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
