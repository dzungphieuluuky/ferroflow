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
    critic_obs: Vec<f32>,
    act: Vec<f32>,
    logp: Vec<f32>,
    val: Vec<f32>,
    adv: Vec<f32>,
    ret: Vec<f32>,
}

impl MinibatchScratch {
    fn new(cap: usize, od: usize, cod: usize, ad: usize, asymmetric: bool) -> Self {
        Self {
            obs: vec![0.0; cap * od],
            critic_obs: if asymmetric {
                vec![0.0; cap * cod]
            } else {
                Vec::new()
            },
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
    /// RSL-RL KL-adaptive learning rate target; overrides linear LR decay when set.
    pub desired_kl: Option<f32>,
    pub norm_obs: bool,
    pub norm_reward: bool,
    pub ortho_init: bool,
    pub actor_hidden: Vec<usize>,
    pub critic_hidden: Vec<usize>,
    pub activation: crate::mlp::Activation,
    pub layer_norm: bool,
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
            desired_kl: None,
            norm_obs: false,
            norm_reward: true,
            ortho_init: false,
            actor_hidden: vec![256, 128, 64],
            critic_hidden: vec![256, 128, 64],
            activation: crate::mlp::Activation::ELU,
            layer_norm: true,
            load_checkpoint: None,
            save_checkpoint: None,
            parallel_steps: false,
        }
    }
}

impl Config {
    /// Reject invalid or unrepresentable PPO schedules before collecting data.
    pub fn validate(&self, n_envs: usize) -> Result<(), String> {
        if n_envs == 0 || self.rollout_steps == 0 || self.minibatch == 0 || self.epochs == 0 {
            return Err(
                "PPO environment count, rollout, minibatch and epochs must be positive".into(),
            );
        }
        if self.total_steps == 0 || !self.total_steps.is_multiple_of(n_envs) {
            return Err(
                "PPO total_steps must be positive and divisible by environment count".into(),
            );
        }
        self.rollout_steps
            .checked_mul(n_envs)
            .ok_or("PPO rollout batch size overflow")?;
        if !self.lr.is_finite()
            || self.lr <= 0.0
            || !self.gamma.is_finite()
            || !(0.0..=1.0).contains(&self.gamma)
            || !self.gae_lambda.is_finite()
            || !(0.0..=1.0).contains(&self.gae_lambda)
            || !self.clip.is_finite()
            || !(0.0..1.0).contains(&self.clip)
            || !self.vf_coef.is_finite()
            || self.vf_coef < 0.0
            || !self.ent_coef.is_finite()
            || self.ent_coef < 0.0
            || !self.max_grad_norm.is_finite()
            || self.max_grad_norm < 0.0
            || self.target_kl.is_some_and(|v| !v.is_finite() || v <= 0.0)
            || self.desired_kl.is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err("PPO hyperparameters must be finite and within supported ranges".into());
        }
        Ok(())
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
    let mut backend = StdBackend::new_with_arch(
        &mut rng,
        env.obs_dim(),
        env.critic_obs_dim(),
        env.act_dim(),
        env.act_bound(),
        &cfg.actor_hidden,
        &cfg.critic_hidden,
        cfg.activation,
        cfg.ortho_init,
        cfg.layer_norm,
    );
    run_with_backend(cfg, env, &mut backend, &mut rng)
}

pub fn run_with_backend<B: PolicyBackend>(
    cfg: &Config,
    env: &mut dyn Env,
    backend: &mut B,
    rng: &mut Rng,
) -> f32 {
    train(cfg, Envs::Single(env), backend, rng, |_, _, _| {})
}

// Batched PPO over a VecEnv. cfg.rollout_steps is steps per env per
// iteration, so each iteration collects rollout_steps by num_envs samples.
// cfg.total_steps counts env steps across all envs.
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv) -> f32 {
    let mut rng = Rng::new(cfg.seed);
    let mut backend = StdBackend::new_with_arch(
        &mut rng,
        venv.obs_dim(),
        venv.critic_obs_dim(),
        venv.act_dim(),
        venv.act_bound(),
        &cfg.actor_hidden,
        &cfg.critic_hidden,
        cfg.activation,
        cfg.ortho_init,
        cfg.layer_norm,
    );
    run_vec_with_backend(cfg, venv, &mut backend, &mut rng)
}

pub fn run_vec_with_backend<B: PolicyBackend>(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
) -> f32 {
    run_vec_observed(cfg, venv, backend, rng, |_, _, _| {})
}

/// Report the initial policy and each complete rollout without consuming trainer RNG.
pub fn run_vec_observed<B: PolicyBackend>(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
    observe: impl FnMut(&B, usize, f32),
) -> f32 {
    train(
        cfg,
        Envs::Batch(venv, cfg.parallel_steps),
        backend,
        rng,
        observe,
    )
}
/// W7 reports cumulative training seconds, excluding observer evaluation and checkpoint I/O.
pub fn run_vec_timed(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut StdBackend,
    rng: &mut Rng,
    mut observe: impl FnMut(&StdBackend, usize, f64),
) -> f32 {
    let mut elapsed = std::time::Duration::ZERO;
    let mut last = Instant::now();
    train_impl::<_, true>(
        cfg,
        Envs::Batch(venv, cfg.parallel_steps),
        backend,
        rng,
        |policy, steps, avg| {
            if steps != 0 {
                elapsed += last.elapsed();
            }
            assert!(avg.is_finite(), "nonfinite collection return");
            observe(policy, steps, elapsed.as_secs_f64());
            last = Instant::now();
        },
        false,
        None,
    )
}

/// A2C: n-step GAE rollout, one synchronous full-batch update, no policy
/// clipping, constant learning rate, and no advantage normalization.
pub fn run_vec_a2c_observed<B: PolicyBackend>(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
    observe: impl FnMut(&B, usize, f32),
) -> f32 {
    train_impl::<_, false>(
        cfg,
        Envs::Batch(venv, cfg.parallel_steps),
        backend,
        rng,
        observe,
        true,
        None,
    )
}

fn train<B: PolicyBackend>(
    cfg: &Config,
    envs: Envs<'_>,
    backend: &mut B,
    rng: &mut Rng,
    observe: impl FnMut(&B, usize, f32),
) -> f32 {
    train_impl::<_, false>(cfg, envs, backend, rng, observe, false, None)
}

/// PPO with an opt-in state-novelty reward hook. Called before each environment
/// step with the current observation batch; return one intrinsic bonus per env.
/// By default PPO does not allocate or evaluate intrinsic rewards.
pub fn run_vec_with_backend_and_intrinsic_observed<B: PolicyBackend>(
    cfg: &Config,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
    mut intrinsic: impl FnMut(&[f32], usize) -> Vec<f32>,
    observe: impl FnMut(&B, usize, f32),
) -> f32 {
    train_impl::<_, false>(
        cfg,
        Envs::Batch(venv, cfg.parallel_steps),
        backend,
        rng,
        observe,
        false,
        Some(&mut intrinsic),
    )
}

fn add_intrinsic_rewards(rewards: &mut [f32], bonuses: &[f32]) {
    assert_eq!(
        rewards.len(),
        bonuses.len(),
        "intrinsic reward shape mismatch"
    );
    for (reward, &bonus) in rewards.iter_mut().zip(bonuses) {
        assert!(bonus.is_finite() && bonus >= 0., "invalid intrinsic reward");
        *reward += bonus;
    }
}

type IntrinsicRewardHook<'a> = dyn FnMut(&[f32], usize) -> Vec<f32> + 'a;

fn train_impl<B: PolicyBackend, const CHECK_FINITE: bool>(
    cfg: &Config,
    envs: Envs<'_>,
    backend: &mut B,
    rng: &mut Rng,
    mut observe: impl FnMut(&B, usize, f32),
    a2c: bool,
    mut intrinsic: Option<&mut IntrinsicRewardHook<'_>>,
) -> f32 {
    let (od, ad, n_envs) = envs.shape();
    let cod = envs.critic_obs_dim();
    cfg.validate(n_envs)
        .unwrap_or_else(|e| panic!("invalid PPO config: {e}"));
    let single = envs.single();
    assert_eq!(backend.obs_dim(), od, "backend obs dim mismatch");
    assert_eq!(
        backend.critic_obs_dim(),
        cod,
        "backend critic obs dim mismatch"
    );
    assert_eq!(backend.act_dim(), ad, "backend act dim mismatch");
    if let Some(p) = &cfg.load_checkpoint {
        backend
            .load_checkpoint(Path::new(p))
            .expect("load checkpoint");
    }
    let (mut rollout, mut obs) = Collector::start(envs, rng);
    let asymmetric = rollout.critic_obs.is_some();
    let mut critic_obs = rollout.critic_obs.clone();
    let mut obs_norm = cfg.norm_obs.then(|| crate::env::ObsNormalizer::new(od));
    let mut critic_obs_norm =
        (cfg.norm_obs && asymmetric).then(|| crate::env::ObsNormalizer::new(cod));
    if let Some(norm) = &mut obs_norm {
        norm.update(&obs);
        obs = norm.normalize(&obs);
        backend.sync_obs_norm(norm);
    }
    if let (Some(norm), Some(co)) = (&mut critic_obs_norm, &mut critic_obs) {
        norm.update(co);
        *co = norm.normalize(co);
        backend.sync_critic_obs_norm(norm);
    }
    let full_batch = cfg.rollout_steps * n_envs;
    if a2c {
        assert!(
            cfg.epochs == 1 && cfg.minibatch >= full_batch,
            "A2C requires exactly one update over a full rollout"
        );
        assert!(
            cfg.target_kl.is_none() && !cfg.clip_vloss,
            "A2C does not use PPO clipping or target KL"
        );
    }
    let total_iters = (cfg.total_steps / n_envs).div_ceil(cfg.rollout_steps);
    let mut global = 0usize;
    let mut adaptive_lr = cfg.lr;
    let mut rew_norm = RewardNormalizer::new(n_envs, cfg.gamma);
    let mut storage =
        TrajectoryStorage::new(RolloutShape::new(cfg.rollout_steps, n_envs, od, ad).unwrap());
    let mut critic_obs_storage = if asymmetric {
        vec![0.0f32; full_batch * cod]
    } else {
        Vec::new()
    };
    let mut mb_scratch =
        MinibatchScratch::new(cfg.minibatch.min(full_batch), od, cod, ad, asymmetric);
    let mut order: Vec<usize> = (0..full_batch).collect();
    let (mut logps, mut vals) = (vec![0.], vec![0.]);
    let start = Instant::now();
    observe(backend, 0, 0.);
    for iter in 0..total_iters {
        let remaining_per_env = (cfg.total_steps - global) / n_envs;
        let steps_per_env = remaining_per_env.min(cfg.rollout_steps);
        let batch = steps_per_env * n_envs;
        if storage.shape.steps != steps_per_env {
            // Only the final partial rollout changes shape; full updates reuse scratch.
            storage =
                TrajectoryStorage::new(RolloutShape::new(steps_per_env, n_envs, od, ad).unwrap());
            if asymmetric {
                critic_obs_storage.resize(batch * cod, 0.0);
            }
        }
        if order.len() != batch {
            order.clear();
            order.extend(0..batch);
        }
        // Only use ping-pong when both halves stay >= 16 rows (keeps SGEMM active on both halves).
        let pingpong_split = if !single && !asymmetric && intrinsic.is_none() {
            rollout
                .pingpong_split()
                .filter(|&s| s >= 16 && n_envs - s >= 16)
        } else {
            None
        };
        for step in 0..steps_per_env {
            // Scalar backends may implement act and act_batch differently.
            let actions;
            let mut next;
            if let Some(split) = pingpong_split {
                // Ping-pong: infer Half B, launch Half B physics asynchronously,
                // overlap Half A policy inference with Half B physics, then step Half A + join.
                let (act_b, logp_b, val_b) =
                    backend.act_batch(rng, &obs[split * od..], n_envs - split);
                rollout.begin_step_half_b(&act_b, rng);
                let (mut act_a, mut logp_a, mut val_a) =
                    backend.act_batch(rng, &obs[..split * od], split);
                next = rollout.finish_step_pingpong(&act_a, rng);
                act_a.extend_from_slice(&act_b);
                logp_a.extend_from_slice(&logp_b);
                val_a.extend_from_slice(&val_b);
                actions = act_a;
                logps = logp_a;
                vals = val_a;
                if CHECK_FINITE {
                    assert!(
                        obs.iter()
                            .chain(&actions)
                            .chain(&logps)
                            .chain(&vals)
                            .all(|v| v.is_finite()),
                        "nonfinite policy rollout"
                    );
                }
            } else {
                if let Some(co) = &critic_obs {
                    if single {
                        (actions, logps[0], _, vals[0]) = backend.act_asymmetric(rng, &obs, co);
                    } else {
                        (actions, logps, vals) =
                            backend.act_batch_asymmetric(rng, &obs, co, n_envs);
                    }
                    let base = step * n_envs * cod;
                    critic_obs_storage[base..base + n_envs * cod].copy_from_slice(co);
                } else if single {
                    (actions, logps[0], _, vals[0]) = backend.act(rng, &obs);
                } else {
                    (actions, logps, vals) = backend.act_batch(rng, &obs, n_envs);
                }
                if CHECK_FINITE {
                    assert!(
                        obs.iter()
                            .chain(&actions)
                            .chain(&logps)
                            .chain(&vals)
                            .all(|v| v.is_finite()),
                        "nonfinite policy rollout"
                    );
                }
                // Evaluate novelty on the pre-step observation, never on the
                // auto-reset observation returned after a terminal transition.
                let bonuses = intrinsic.as_mut().map(|hook| hook(&obs, n_envs));
                next = rollout.step(&actions, rng, None);
                if let Some(bonuses) = bonuses {
                    add_intrinsic_rewards(&mut rollout.rewards, &bonuses);
                }
            }
            if CHECK_FINITE {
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
            if asymmetric {
                for (i, last) in &rollout.critic_timeouts {
                    let v = if let Some(norm) = &critic_obs_norm {
                        backend.value(&norm.normalize(last))
                    } else {
                        backend.value(last)
                    };
                    rollout.rewards[*i] += cfg.gamma * v;
                }
            } else {
                for (i, last) in &rollout.timeouts {
                    let v = if let Some(norm) = &obs_norm {
                        backend.value(&norm.normalize(last))
                    } else {
                        backend.value(last)
                    };
                    rollout.rewards[*i] += cfg.gamma * v;
                }
            }
            if let Some(norm) = &mut obs_norm {
                norm.update(&next);
                next = norm.normalize(&next);
            }
            if asymmetric {
                let mut next_co = rollout
                    .critic_obs
                    .clone()
                    .expect("asymmetric env must provide critic_obs");
                if let Some(norm) = &mut critic_obs_norm {
                    norm.update(&next_co);
                    next_co = norm.normalize(&next_co);
                }
                critic_obs = Some(next_co);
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
        let val_obs = critic_obs.as_deref().unwrap_or(&obs);
        let last_values = if single {
            vec![backend.value(val_obs)]
        } else {
            backend.value_batch(val_obs, n_envs)
        };
        storage
            .compute_gae(&last_values, cfg.gamma, cfg.gae_lambda)
            .unwrap();
        if CHECK_FINITE {
            assert!(
                last_values
                    .iter()
                    .chain(&storage.adv)
                    .chain(&storage.ret)
                    .all(|v| v.is_finite()),
                "nonfinite PPO targets"
            );
        }
        let lr_now = if a2c {
            cfg.lr
        } else if cfg.desired_kl.is_some() {
            adaptive_lr
        } else {
            cfg.lr * (1.0 - iter as f32 / total_iters as f32)
        };
        let mut params = PpoUpdateParams {
            a2c,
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
                let end = start_idx.saturating_add(cfg.minibatch).min(batch);
                let mb = &order[start_idx..end];
                let st = update_minibatch(
                    backend,
                    &storage,
                    if asymmetric {
                        Some((&critic_obs_storage, cod))
                    } else {
                        None
                    },
                    &mut mb_scratch,
                    mb,
                    &params,
                );
                if CHECK_FINITE {
                    assert!(
                        [st.pg_loss, st.vf_loss, st.entropy, st.approx_kl]
                            .iter()
                            .all(|v| v.is_finite()),
                        "nonfinite PPO update"
                    );
                }
                if let Some(dkl) = cfg.desired_kl {
                    if !a2c {
                        if st.approx_kl > dkl * 2.0 {
                            adaptive_lr = (adaptive_lr / 1.5).max(1e-5);
                        } else if st.approx_kl < dkl * 0.5 && st.approx_kl > 0.0 {
                            adaptive_lr = (adaptive_lr * 1.5).min(1e-2);
                        }
                        params.lr = adaptive_lr;
                    }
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
        if let Some(norm) = &obs_norm {
            backend.sync_obs_norm(norm);
        }
        if let Some(norm) = &critic_obs_norm {
            backend.sync_critic_obs_norm(norm);
        }
        observe(backend, global, rollout.average());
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
                start.elapsed().as_secs_f64()
            );
        }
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
    critic_obs: Option<(&[f32], usize)>,
    sc: &mut MinibatchScratch,
    mb: &[usize],
    params: &PpoUpdateParams,
) -> crate::backend::UpdateStats {
    let b = mb.len();
    let od = st.shape.obs_dim;
    let ad = st.shape.act_dim;
    for (k, &i) in mb.iter().enumerate() {
        sc.obs[k * od..(k + 1) * od].copy_from_slice(&st.obs[i * od..(i + 1) * od]);
        if let Some((co, cod)) = critic_obs {
            sc.critic_obs[k * cod..(k + 1) * cod].copy_from_slice(&co[i * cod..(i + 1) * cod]);
        }
        sc.act[k * ad..(k + 1) * ad].copy_from_slice(&st.act[i * ad..(i + 1) * ad]);
        sc.logp[k] = st.logp[i];
        sc.val[k] = st.val[i];
        sc.adv[k] = st.adv[i];
        sc.ret[k] = st.ret[i];
    }
    let adv_b = &mut sc.adv[..b];
    if !params.a2c {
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
    }
    let critic_slice = if let Some((_, cod)) = critic_obs {
        &sc.critic_obs[..b * cod]
    } else {
        &sc.obs[..b * od]
    };
    let batch = PpoBatch {
        batch_size: b,
        obs: &sc.obs[..b * od],
        critic_obs: critic_slice,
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
    fn intrinsic_bonus_keeps_environment_reward_and_rejects_invalid_shapes() {
        let mut rewards = vec![1.5, -2.0, 0.0];
        add_intrinsic_rewards(&mut rewards, &[0.0, 0.5, 1.2]);
        assert_eq!(rewards, [1.5, -1.5, 1.2]);
        assert!(std::panic::catch_unwind(|| {
            add_intrinsic_rewards(&mut [0.], &[0., 1.]);
        })
        .is_err());
        assert!(std::panic::catch_unwind(|| {
            add_intrinsic_rewards(&mut [0.], &[f32::NAN]);
        })
        .is_err());
    }

    #[test]
    fn invalid_configurations_are_rejected_before_collection() {
        let defaults = Config::default();
        assert!(defaults.validate(1).is_ok());
        for count in [0, 3] {
            let mut cfg = defaults.clone();
            cfg.total_steps = 10;
            assert!(cfg.validate(count).is_err());
        }
        for change in [(0, 64, 10), (128, 0, 10), (128, 64, 0)] {
            let mut cfg = defaults.clone();
            (cfg.rollout_steps, cfg.minibatch, cfg.epochs) = change;
            assert!(cfg.validate(1).is_err());
        }
        for bad in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            let mut cfg = defaults.clone();
            cfg.lr = bad;
            assert!(cfg.validate(1).is_err());
        }
        let mut cfg = defaults.clone();
        cfg.target_kl = Some(f32::NAN);
        assert!(cfg.validate(1).is_err());
        let mut cfg = defaults;
        cfg.rollout_steps = usize::MAX;
        assert!(cfg.validate(2).is_err());
    }

    #[test]
    fn partial_final_rollout_consumes_entire_requested_budget() {
        use crate::env::Pendulum;
        use crate::vec_env::VecEnv;
        let envs: Vec<Box<dyn Env>> = (0..3)
            .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
            .collect();
        let mut venv = VecEnv::new(envs);
        let cfg = Config {
            total_steps: 33,
            rollout_steps: 4,
            epochs: 1,
            minibatch: 3,
            norm_reward: false,
            ..Default::default()
        };
        let mut rng = Rng::new(113);
        let mut backend = StdBackend::new(&mut rng, 3, 1, vec![2.]);
        let mut progress = Vec::new();
        run_vec_observed(&cfg, &mut venv, &mut backend, &mut rng, |_, steps, avg| {
            assert!(avg.is_finite());
            progress.push(steps);
        });
        assert_eq!(progress, [0, 12, 24, 33]);
    }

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
        let result = run_vec_timed(&cfg, &mut b, &mut bb, &mut rb, |policy, steps, seconds| {
            assert!(seconds.is_finite());
            assert_eq!(seconds == 0., steps == 0);
            let mut independent_rng = Rng::new(99991);
            let _ = policy.act(&mut independent_rng, &[0.0, 1.0, 0.0]);
            observed.push(steps);
        });
        assert_eq!(observed, [0, 64, 128]);
        assert_eq!(legacy.to_bits(), result.to_bits());
        assert_eq!(ra.next_u64(), rb.next_u64());
        assert_eq!(ba.adam_t.to_bits(), bb.adam_t.to_bits());
        assert_eq!(ba.net.log_std.len(), bb.net.log_std.len());
        for (a, b) in ba.net.log_std.iter().zip(&bb.net.log_std) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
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
        let ret = run_vec_timed(&cfg, &mut env, &mut backend, &mut rng, |_, n, _| {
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
            critic_obs: &obs,
            act: &act,
            old_logp: &logp,
            old_val: &val,
            adv: &[1.0, -1.0],
            ret: &val,
        };
        let params = PpoUpdateParams {
            a2c: false,
            lr: 0.0,
            clip: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            max_grad_norm: 0.5,
            clip_vloss: false,
        };
        let st = be.ppo_update(&batch, &params);
        let stale = PpoBatch {
            old_logp: &[-30.; 2],
            adv: &[1.; 2],
            ..batch
        };
        let a2c = be.ppo_update(
            &stale,
            &PpoUpdateParams {
                a2c: true,
                ..params
            },
        );
        assert!((a2c.pg_loss + (logp[0] + logp[1]) * 0.5).abs() < 1e-5);
        assert!(
            st.approx_kl.abs() < 1e-6,
            "expected ~0 KL, got {}",
            st.approx_kl
        );
    }
}

#[cfg(test)]
mod trainer_contract {
    use super::*;
    use crate::{backend::UpdateStats, vec_env::VecEnv};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct OneStep(Arc<AtomicUsize>);
    impl Env for OneStep {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            1
        }
        fn act_bound(&self) -> Vec<f32> {
            vec![1.]
        }
        fn reset(&mut self, _: &mut Rng) -> Vec<f32> {
            vec![self.0.load(Ordering::SeqCst) as f32]
        }
        fn step(&mut self, _: &[f32]) -> (Vec<f32>, f32, bool) {
            self.0.fetch_add(1, Ordering::SeqCst);
            (vec![-1.], 3., true)
        }
    }

    #[test]
    fn complete_vector_budgets_count_transitions() {
        use crate::{fpo, sac, td3};
        let steps = Arc::new(AtomicUsize::new(0));
        let mut env = VecEnv::new(vec![
            Box::new(OneStep(steps.clone())),
            Box::new(OneStep(steps.clone())),
        ]);
        td3::run_vec(
            &td3::Config {
                total_steps: 8,
                ..Default::default()
            },
            &mut env,
            false,
        );
        assert_eq!(steps.swap(0, Ordering::SeqCst), 8);
        sac::run_vec(
            &sac::Config {
                total_steps: 8,
                ..Default::default()
            },
            &mut env,
            false,
        );
        assert_eq!(steps.swap(0, Ordering::SeqCst), 8);
        fpo::run_vec(
            &fpo::Config {
                total_steps: 8,
                rollout_steps: 2,
                ..Default::default()
            },
            &mut env,
            false,
        );
        assert_eq!(steps.load(Ordering::SeqCst), 8);
    }

    #[derive(Default)]
    struct Recorder(Vec<(PpoUpdateParams, Vec<f32>, Vec<f32>)>);
    impl PolicyBackend for Recorder {
        fn obs_dim(&self) -> usize {
            1
        }
        fn act_dim(&self) -> usize {
            1
        }
        fn act_bound(&self) -> &[f32] {
            &[1.]
        }
        fn act(&self, _: &mut Rng, _: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
            unreachable!()
        }
        fn act_batch(&self, _: &mut Rng, _: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            (vec![0.; n], vec![0.; n], vec![1.; n])
        }
        fn value(&self, _: &[f32]) -> f32 {
            1.
        }
        fn value_batch(&self, _: &[f32], n: usize) -> Vec<f32> {
            vec![1.; n]
        }
        fn ppo_update(&mut self, b: &PpoBatch<'_>, p: &PpoUpdateParams) -> UpdateStats {
            self.0.push((*p, b.adv.to_vec(), b.ret.to_vec()));
            UpdateStats::default()
        }
        fn log_std_mean(&self) -> f32 {
            0.
        }
        fn save_checkpoint(&self, _: &Path) -> std::io::Result<()> {
            unreachable!()
        }
        fn load_checkpoint(&mut self, _: &Path) -> std::io::Result<()> {
            unreachable!()
        }
    }
    #[test]
    fn objective_advantages_and_pre_step_bonus() {
        let cfg = Config {
            total_steps: 4,
            rollout_steps: 2,
            minibatch: 2,
            epochs: 1,
            norm_reward: false,
            target_kl: None,
            clip_vloss: false,
            ..Default::default()
        };
        let mut rng = Rng::new(77);
        let steps = Arc::new(AtomicUsize::new(0));
        let mut env = VecEnv::new(vec![Box::new(OneStep(steps.clone()))]);
        let mut backend = Recorder::default();
        run_vec_a2c_observed(&cfg, &mut env, &mut backend, &mut rng, |_, _, _| {});
        assert_eq!(backend.0.len(), 2);
        for (p, adv, ret) in backend.0.drain(..) {
            assert!(p.a2c);
            assert_eq!(p.lr, cfg.lr);
            assert_eq!(adv, [2.; 2]);
            assert_eq!(ret, [3.; 2]);
        }
        let mut seen = 4;
        run_vec_with_backend_and_intrinsic_observed(
            &cfg,
            &mut env,
            &mut backend,
            &mut rng,
            |obs, n| {
                assert_eq!(steps.load(Ordering::SeqCst), seen);
                assert_eq!(obs, [seen as f32]);
                seen += 1;
                vec![0.5; n]
            },
            |_, _, _| {},
        );
        assert_eq!(seen, 8);
        assert_eq!(backend.0.len(), 2);
        for (p, _, ret) in backend.0 {
            assert!(!p.a2c);
            assert_eq!(ret, [3.5; 2]);
        }
    }

    #[test]
    fn rslrl_adaptive_kl_lr_scales_up_and_down_within_bounds() {
        struct FixedKlBackend(f32, Vec<f32>);
        impl PolicyBackend for FixedKlBackend {
            fn obs_dim(&self) -> usize {
                1
            }
            fn act_dim(&self) -> usize {
                1
            }
            fn act_bound(&self) -> &[f32] {
                &[1.]
            }
            fn act(&self, _: &mut Rng, _: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
                (vec![0.], 0., vec![0.], 0.)
            }
            fn act_batch(
                &self,
                _: &mut Rng,
                _: &[f32],
                b: usize,
            ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                (vec![0.; b], vec![0.; b], vec![0.; b])
            }
            fn value(&self, _: &[f32]) -> f32 {
                0.
            }
            fn value_batch(&self, _: &[f32], b: usize) -> Vec<f32> {
                vec![0.; b]
            }
            fn ppo_update(&mut self, _: &PpoBatch<'_>, p: &PpoUpdateParams) -> UpdateStats {
                self.1.push(p.lr);
                UpdateStats {
                    approx_kl: self.0,
                    ..Default::default()
                }
            }
            fn log_std_mean(&self) -> f32 {
                0.
            }
            fn save_checkpoint(&self, _: &Path) -> std::io::Result<()> {
                unreachable!()
            }
            fn load_checkpoint(&mut self, _: &Path) -> std::io::Result<()> {
                unreachable!()
            }
        }
        let cfg = Config {
            total_steps: 4,
            rollout_steps: 2,
            minibatch: 2,
            epochs: 2,
            lr: 1e-3,
            desired_kl: Some(0.01),
            target_kl: None,
            norm_reward: false,
            ..Default::default()
        };
        // High KL (> 2 * 0.01) shrinks LR by 1.5x per minibatch.
        let mut rng = Rng::new(1);
        let mut hi = FixedKlBackend(0.05, Vec::new());
        let mut env = VecEnv::new(vec![Box::new(OneStep(Arc::new(AtomicUsize::new(0))))]);
        run_vec_observed(&cfg, &mut env, &mut hi, &mut rng, |_, _, _| {});
        assert!(hi.1.len() == 4 && hi.1[1] < hi.1[0] && hi.1[3] < hi.1[2]);
        // Low nonzero KL (< 0.5 * 0.01) grows LR by 1.5x per minibatch.
        let mut lo = FixedKlBackend(0.001, Vec::new());
        run_vec_observed(&cfg, &mut env, &mut lo, &mut rng, |_, _, _| {});
        assert!(lo.1.len() == 4 && lo.1[1] > lo.1[0] && lo.1[3] > lo.1[2]);
    }

    #[test]
    fn asymmetric_privileged_critic_runs_and_roundtrips_checkpoint() {
        use crate::env::PrivilegedPendulum;
        let envs: Vec<Box<dyn Env>> = (0..4)
            .map(|_| Box::new(PrivilegedPendulum::new(32)) as Box<dyn Env>)
            .collect();
        let mut venv = VecEnv::new(envs);
        assert_eq!(venv.obs_dim(), 2);
        assert_eq!(venv.critic_obs_dim(), 3);
        let cfg = Config {
            seed: 7,
            total_steps: 256,
            rollout_steps: 32,
            minibatch: 32,
            epochs: 2,
            norm_obs: true,
            ortho_init: true,
            desired_kl: Some(0.01),
            ..Default::default()
        };
        let mut rng = Rng::new(cfg.seed);
        let mut backend = StdBackend::new_asymmetric(
            &mut rng,
            venv.obs_dim(),
            venv.critic_obs_dim(),
            venv.act_dim(),
            venv.act_bound(),
            cfg.ortho_init,
        );
        let ret = run_vec_with_backend(&cfg, &mut venv, &mut backend, &mut rng);
        assert!(ret.is_finite());
        assert!(backend.obs_norm.is_some());
        assert!(backend.critic_obs_norm.is_some());
        let path = std::env::temp_dir().join(format!("ff-asym-{}.bin", std::process::id()));
        backend.save_checkpoint(&path).unwrap();
        let mut loaded = StdBackend::new_asymmetric(&mut rng, 2, 3, 1, vec![2.], false);
        loaded.load_checkpoint(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.obs_dim(), 2);
        assert_eq!(loaded.critic_obs_dim(), 3);
    }
}
