// PPO for continuous control over any Env and any PolicyBackend.
// Single-env and VecEnv rollouts, GAE, clipped surrogate, optional clipped value loss.

use crate::backend::{
    OnPolicyUpdate, PolicyBackend, PpoBatch, PpoHyperparams, StdBackend, UpdateParams,
};
use crate::collector::{Collector, Envs};
use crate::env::{Env, Rng};
use crate::mlp::ActorCritic;
use crate::storage::{PpoRolloutExtra, RolloutCore, RolloutShape};
use crate::vec_env::ActionBatch;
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
pub struct PolicyConfig<S> {
    pub update: S,
    pub seed: u64,
    pub total_steps: usize,
    pub lr: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub rollout_steps: usize,
    pub vf_coef: f32,
    pub ent_coef: f32,
    pub max_grad_norm: f32,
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

pub type Config = PolicyConfig<PpoHyperparams>;
pub type A2cConfig = PolicyConfig<crate::backend::A2cHyperparams>;
impl<S: Default> Default for PolicyConfig<S> {
    fn default() -> Self {
        Self {
            update: S::default(),
            seed: 1,
            total_steps: 100_000,
            lr: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            rollout_steps: 2048,
            vf_coef: 0.5,
            ent_coef: 0.0,
            max_grad_norm: 0.5,
            norm_obs: false,
            norm_reward: true,
            ortho_init: false,
            actor_hidden: vec![256, 128, 64],
            critic_hidden: vec![256, 128, 64],
            activation: crate::mlp::Activation::Elu,
            layer_norm: true,
            load_checkpoint: None,
            save_checkpoint: None,
            parallel_steps: false,
        }
    }
}

impl<S: Copy + Into<OnPolicyUpdate>> PolicyConfig<S> {
    /// Reject invalid or unrepresentable PPO schedules before collecting data.
    pub fn validate(&self, n_envs: usize) -> Result<(), String> {
        if n_envs == 0 || self.rollout_steps == 0 {
            return Err(
                "PPO environment count, rollout, minibatch and epochs must be positive".into(),
            );
        }
        if let OnPolicyUpdate::Ppo(p) = self.update.into() {
            if p.epochs == 0
                || p.minibatch == 0
                || !(0.0..1.).contains(&p.clip)
                || p.clip == 0.
                || [p.target_kl, p.desired_kl]
                    .into_iter()
                    .flatten()
                    .any(|x| !x.is_finite() || x <= 0.)
            {
                return Err("invalid PPO epochs, minibatch, clipping or KL target".into());
            }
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
            || !self.vf_coef.is_finite()
            || self.vf_coef < 0.0
            || !self.ent_coef.is_finite()
            || self.ent_coef < 0.0
            || !self.max_grad_norm.is_finite()
            || self.max_grad_norm < 0.0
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
    let bounds = env.action_space().bounds();
    let net = ActorCritic::new(&mut rng, env.obs_spec().actor_dim, bounds.len(), bounds);
    let mut rollout = Collector::start(Envs::Single(env), &mut rng);
    let t0 = Instant::now();
    for _ in 0..steps {
        let (a, _, _, _) = net.act(&mut rng, rollout.obs().actor);
        rollout.step(ActionBatch::Continuous(&a), &mut rng);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    (steps as f64 / elapsed, elapsed / steps as f64 * 1000.0)
}

pub fn run(cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>, env: &mut dyn Env) -> f32 {
    let mut rng = Rng::new(cfg.seed);
    let spec = env.obs_spec();
    let bounds = env.action_space().bounds();
    let mut backend = StdBackend::new_with_arch(
        &mut rng,
        spec.actor_dim,
        spec.critic_dim.unwrap_or(spec.actor_dim),
        bounds.len(),
        bounds,
        &cfg.actor_hidden,
        &cfg.critic_hidden,
        cfg.activation,
        cfg.ortho_init,
        cfg.layer_norm,
    );
    run_with_backend(cfg, env, &mut backend, &mut rng)
}

pub fn run_with_backend<B: PolicyBackend>(
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    env: &mut dyn Env,
    backend: &mut B,
    rng: &mut Rng,
) -> f32 {
    train(cfg, Envs::Single(env), backend, rng, |_, _, _| {})
}

// Batched PPO over a VecEnv. cfg.rollout_steps is steps per env per
// iteration, so each iteration collects rollout_steps by num_envs samples.
// cfg.total_steps counts env steps across all envs.
pub fn run_vec(
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    venv: &mut crate::vec_env::VecEnv,
) -> f32 {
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
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
) -> f32 {
    run_vec_observed(cfg, venv, backend, rng, |_, _, _| {})
}

/// Report the initial policy and each complete rollout without consuming trainer RNG.
pub fn run_vec_observed<B: PolicyBackend>(
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
    observe: impl FnMut(&mut B, usize, f32),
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
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut StdBackend,
    rng: &mut Rng,
    mut observe: impl FnMut(&mut StdBackend, usize, f64),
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
        None,
    )
}

fn train<B: PolicyBackend>(
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    envs: Envs<'_>,
    backend: &mut B,
    rng: &mut Rng,
    observe: impl FnMut(&mut B, usize, f32),
) -> f32 {
    train_impl::<_, false>(cfg, envs, backend, rng, observe, None)
}

/// PPO with an opt-in state-novelty reward hook. Called before each environment
/// step with the current observation batch; return one intrinsic bonus per env.
/// By default PPO does not allocate or evaluate intrinsic rewards.
pub fn run_vec_with_backend_and_intrinsic_observed<B: PolicyBackend>(
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    venv: &mut crate::vec_env::VecEnv,
    backend: &mut B,
    rng: &mut Rng,
    mut intrinsic: impl FnMut(&[f32], usize) -> Vec<f32>,
    observe: impl FnMut(&mut B, usize, f32),
) -> f32 {
    train_impl::<_, false>(
        cfg,
        Envs::Batch(venv, cfg.parallel_steps),
        backend,
        rng,
        observe,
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
    cfg: &PolicyConfig<impl Copy + Into<OnPolicyUpdate>>,
    envs: Envs<'_>,
    backend: &mut B,
    rng: &mut Rng,
    mut observe: impl FnMut(&mut B, usize, f32),
    mut intrinsic: Option<&mut IntrinsicRewardHook<'_>>,
) -> f32 {
    let (od, ad, n_envs) = envs.shape();
    let asymmetric = envs.obs_spec().critic_dim.is_some();
    let cod = envs.obs_spec().critic_dim.unwrap_or(od);
    cfg.validate(n_envs)
        .unwrap_or_else(|e| panic!("invalid PPO config: {e}"));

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
    let full_batch = cfg.rollout_steps * n_envs;
    let update = cfg.update.into();
    let (epochs, minibatch, target_kl, desired_kl) = match update {
        OnPolicyUpdate::Ppo(p) => (p.epochs, p.minibatch, p.target_kl, p.desired_kl),
        OnPolicyUpdate::A2c(_) => (1, full_batch, None, None),
    };

    assert!(
        backend.health_mode() == crate::backend::HealthMode::Enabled
            || (target_kl.is_none() && desired_kl.is_none()),
        "target_kl and desired_kl require enabled update health"
    );
    backend.sync_policy_for_rollout();
    let mut rollout = Collector::start(envs, rng);
    let mut obs = rollout.obs().actor.to_vec();
    let mut critic_obs = rollout.obs().critic.map(<[f32]>::to_vec);
    let mut rewards = vec![0.; n_envs];
    let mut final_val = vec![0.; n_envs];
    backend.observe(
        rollout.obs(),
        cfg.norm_obs,
        crate::env::ObsMut {
            actor: &mut obs,
            critic: critic_obs.as_deref_mut(),
        },
    );
    let total_iters = (cfg.total_steps / n_envs).div_ceil(cfg.rollout_steps);
    let mut global = 0usize;
    let mut adaptive_lr = cfg.lr;
    let mut rew_norm = RewardNormalizer::new(n_envs, cfg.gamma);
    let allocate = |steps| {
        RolloutCore::new(
            RolloutShape::new(steps, n_envs, od, ad).unwrap(),
            asymmetric.then_some(cod),
        )
    };
    let mut storage = allocate(cfg.rollout_steps);
    let mut extra = PpoRolloutExtra {
        logp: vec![0.; full_batch],
    };
    let mut mb_scratch = MinibatchScratch::new(minibatch.min(full_batch), od, cod, ad, asymmetric);
    let mut order: Vec<usize> = (0..full_batch).collect();
    let mut out = crate::backend::ActBatchOut::default();
    let start = Instant::now();
    observe(backend, 0, 0.);
    for iter in 0..total_iters {
        let remaining_per_env = (cfg.total_steps - global) / n_envs;
        let steps_per_env = remaining_per_env.min(cfg.rollout_steps);
        let batch = steps_per_env * n_envs;
        if storage.shape.steps != steps_per_env {
            // Only the final partial rollout changes shape; full updates reuse scratch.
            storage = allocate(steps_per_env);
        }
        if order.len() != batch {
            order.clear();
            order.extend(0..batch);
        }
        // Keep PPO on the joined rollout path until split-policy parity has its own gate.
        for step in 0..steps_per_env {
            backend.act_batch(rng, rollout.obs(), &mut out);
            let crate::backend::ActBatchOut {
                actions,
                logp: logps,
                values: vals,
            } = &out;
            if CHECK_FINITE {
                assert!(
                    obs.iter()
                        .chain(actions)
                        .chain(logps)
                        .chain(vals)
                        .all(|v| v.is_finite()),
                    "nonfinite policy rollout"
                );
            }
            // Evaluate novelty on the pre-step observation, never on the
            // auto-reset observation returned after a terminal transition.
            let bonuses = intrinsic.as_mut().map(|hook| hook(&obs, n_envs));
            let transition = rollout.step(ActionBatch::Continuous(actions), rng);
            let next = transition.obs.actor;
            rewards.copy_from_slice(transition.rewards);
            if let Some(bonuses) = bonuses {
                add_intrinsic_rewards(&mut rewards, &bonuses);
            }
            if CHECK_FINITE {
                assert!(
                    next.iter().chain(&rewards).all(|v| v.is_finite()),
                    "nonfinite environment rollout"
                );
            }
            if cfg.norm_reward {
                for (i, r) in rewards.iter_mut().enumerate() {
                    *r = rew_norm.normalize(i, *r, transition.termination(i).is_done());
                }
            }
            let finals = transition.final_critic_obs.unwrap_or(transition.final_obs);
            final_val.fill(0.);
            for (i, last) in finals.iter().enumerate() {
                if transition.truncated[i] && !transition.terminated[i] {
                    final_val[i] = backend.value(last.as_deref().unwrap());
                }
            }
            storage
                .write_step(
                    step,
                    crate::env::ObsBatch {
                        actor: &obs,
                        critic: critic_obs.as_deref(),
                        batch_size: n_envs,
                    },
                    actions,
                    &rewards,
                    transition.terminated,
                    transition.truncated,
                    &final_val,
                    vals,
                )
                .unwrap();
            extra.logp[step * n_envs..(step + 1) * n_envs].copy_from_slice(logps);
            backend.observe(
                transition.obs,
                cfg.norm_obs,
                crate::env::ObsMut {
                    actor: &mut obs,
                    critic: critic_obs.as_deref_mut(),
                },
            );
            global += n_envs;
        }
        let last = rollout.obs();
        let val_obs = last.critic.unwrap_or(last.actor);
        let last_values = backend.value_batch(val_obs, n_envs);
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
        let lr_now = match update {
            OnPolicyUpdate::A2c(_) => cfg.lr,
            OnPolicyUpdate::Ppo(_) if desired_kl.is_some() => adaptive_lr,
            OnPolicyUpdate::Ppo(_) => cfg.lr * (1. - iter as f32 / total_iters as f32),
        };
        let mut params = UpdateParams {
            update,
            lr: lr_now,
            vf_coef: cfg.vf_coef,
            ent_coef: cfg.ent_coef,
            max_grad_norm: cfg.max_grad_norm,
        };
        for _epoch in 0..epochs {
            shuffle(&mut order, rng);
            let mut start_idx = 0usize;
            let mut kl_sum = 0.0f32;
            let mut mb_count = 0usize;
            while start_idx != batch {
                let end = start_idx.saturating_add(minibatch).min(batch);
                let mb = &order[start_idx..end];
                let st = update_minibatch(backend, &storage, &extra, &mut mb_scratch, mb, &params);
                start_idx = end;
                let Some(st) = st else {
                    assert!(
                        target_kl.is_none() && desired_kl.is_none(),
                        "KL controls require update health"
                    );
                    continue;
                };
                if CHECK_FINITE {
                    assert!(
                        [st.pg_loss, st.vf_loss, st.entropy, st.approx_kl]
                            .iter()
                            .all(|v| v.is_finite()),
                        "nonfinite PPO update"
                    );
                }
                if let Some(dkl) = desired_kl {
                    if st.approx_kl > dkl * 2.0 {
                        adaptive_lr = (adaptive_lr / 1.5).max(1e-5);
                    } else if st.approx_kl < dkl * 0.5 && st.approx_kl > 0.0 {
                        adaptive_lr = (adaptive_lr * 1.5).min(1e-2);
                    }
                    params.lr = adaptive_lr;
                }
                kl_sum += st.approx_kl;
                mb_count += 1;
            }
            if let Some(tkl) = target_kl {
                if mb_count > 0 && kl_sum / mb_count as f32 > tkl {
                    break;
                }
            }
        }
        backend.sync_policy_for_rollout();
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
    st: &RolloutCore,
    extra: &PpoRolloutExtra,
    sc: &mut MinibatchScratch,
    mb: &[usize],
    params: &UpdateParams,
) -> Option<crate::backend::UpdateStats> {
    let b = mb.len();
    let critic_obs = st
        .critic_obs
        .as_deref()
        .map(|co| (co, backend.critic_obs_dim()));
    let od = st.shape.obs_dim;
    let ad = st.shape.act_dim;
    for (k, &i) in mb.iter().enumerate() {
        sc.obs[k * od..(k + 1) * od].copy_from_slice(&st.obs[i * od..(i + 1) * od]);
        if let Some((co, cod)) = critic_obs {
            sc.critic_obs[k * cod..(k + 1) * cod].copy_from_slice(&co[i * cod..(i + 1) * cod]);
        }
        sc.act[k * ad..(k + 1) * ad].copy_from_slice(&st.act[i * ad..(i + 1) * ad]);
        sc.logp[k] = extra.logp[i];
        sc.val[k] = st.val[i];
        sc.adv[k] = st.adv[i];
        sc.ret[k] = st.ret[i];
    }
    let adv_b = &mut sc.adv[..b];
    if matches!(params.update, OnPolicyUpdate::Ppo(_)) {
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
    backend.ppo_update_prepared(&batch, params)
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
            (cfg.rollout_steps, cfg.update.minibatch, cfg.update.epochs) = change;
            assert!(cfg.validate(1).is_err());
        }
        for bad in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            let mut cfg = defaults.clone();
            cfg.lr = bad;
            assert!(cfg.validate(1).is_err());
        }
        let mut cfg = defaults.clone();
        cfg.update.target_kl = Some(f32::NAN);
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
            norm_reward: false,
            update: crate::backend::PpoHyperparams {
                epochs: 1,
                minibatch: 3,
                ..Default::default()
            },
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
            update: crate::backend::PpoHyperparams {
                epochs: 2,
                minibatch: 32,
                ..Default::default()
            },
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
            update: crate::backend::PpoHyperparams {
                epochs: 1,
                minibatch: 16,
                ..Default::default()
            },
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
            let _ = policy.net.act(&mut independent_rng, &[0.0, 1.0, 0.0]);
            observed.push(steps);
        });
        assert_eq!(observed, [0, 64, 128]);
        assert_eq!(legacy.to_bits(), result.to_bits());
        assert_eq!(ra.next_u64(), rb.next_u64());
        assert_eq!(ba.optimizer, bb.optimizer);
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
        }
    }

    #[test]
    fn observed_training_collects_final_partial_rollout() {
        let cfg = Config {
            total_steps: 132,
            rollout_steps: 16,
            update: crate::backend::PpoHyperparams {
                epochs: 1,
                minibatch: 16,
                ..Default::default()
            },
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
        assert_eq!(backend.optimizer.steps(), 9);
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
        use crate::backend::{OnPolicyUpdate, PolicyBackend, PpoBatch, StdBackend, UpdateParams};
        let mut rng = Rng::new(7);
        let mut be = StdBackend::new(&mut rng, 3, 1, vec![2.0]);
        let obs = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        let crate::backend::ActBatchOut {
            actions: act,
            logp,
            values: val,
        } = crate::backend::ActBatchOut::sample(
            &mut be,
            &mut rng,
            crate::env::ObsBatch {
                actor: &obs,
                critic: None,
                batch_size: 2,
            },
        );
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
        let params = UpdateParams {
            update: OnPolicyUpdate::Ppo(Default::default()),
            lr: 0.0,
            vf_coef: 0.5,
            ent_coef: 0.0,
            max_grad_norm: 0.5,
        };
        let st = be.ppo_update(&batch, &params).unwrap();
        let stale = PpoBatch {
            old_logp: &[-30.; 2],
            adv: &[1.; 2],
            ..batch
        };
        let a2c = be
            .ppo_update(
                &stale,
                &UpdateParams {
                    update: OnPolicyUpdate::A2c(Default::default()),
                    ..params
                },
            )
            .unwrap();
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
    use crate::env::{ActionRef, ActionSpace, ObsMut, ObsSpec, Termination};
    impl Env for OneStep {
        fn obs_spec(&self) -> ObsSpec {
            ObsSpec {
                actor_dim: 1,
                critic_dim: None,
            }
        }
        fn action_space(&self) -> ActionSpace {
            ActionSpace::Continuous { bounds: vec![1.] }
        }
        fn reset(&mut self, _: &mut Rng, out: ObsMut<'_>) {
            out.actor[0] = self.0.load(Ordering::SeqCst) as f32;
        }
        fn step(&mut self, _: ActionRef<'_>, out: ObsMut<'_>) -> (f32, Termination) {
            self.0.fetch_add(1, Ordering::SeqCst);
            out.actor[0] = -1.;
            (
                3.,
                Termination {
                    terminated: true,
                    truncated: false,
                },
            )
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
    struct Recorder(Vec<(UpdateParams, Vec<f32>, Vec<f32>)>);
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
        fn act_batch(
            &mut self,
            _: &mut Rng,
            obs: crate::env::ObsBatch<'_>,
            out: &mut crate::backend::ActBatchOut,
        ) {
            let b = obs.batch_size;
            out.actions = vec![0.; b];
            out.logp = vec![0.; b];
            out.values = vec![1.; b];
        }
        fn value(&self, _: &[f32]) -> f32 {
            1.
        }
        fn value_batch(&self, _: &[f32], n: usize) -> Vec<f32> {
            vec![1.; n]
        }
        fn ppo_update_prepared(
            &mut self,
            b: &PpoBatch<'_>,
            p: &UpdateParams,
        ) -> Option<UpdateStats> {
            self.0.push((*p, b.adv.to_vec(), b.ret.to_vec()));
            Some(UpdateStats::default())
        }
        fn log_std_mean(&self) -> f32 {
            0.
        }
        fn save_checkpoint(&mut self, _: &Path) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }
        fn load_checkpoint(&mut self, _: &Path) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }
    #[test]
    fn objective_advantages_and_pre_step_bonus() {
        let cfg = Config {
            total_steps: 4,
            rollout_steps: 2,
            norm_reward: false,
            update: crate::backend::PpoHyperparams {
                minibatch: 2,
                epochs: 1,
                target_kl: None,
                clip_vloss: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut rng = Rng::new(77);
        let steps = Arc::new(AtomicUsize::new(0));
        let mut env = VecEnv::new(vec![Box::new(OneStep(steps.clone()))]);
        let mut backend = Recorder::default();
        let a2c = A2cConfig {
            total_steps: 4,
            rollout_steps: 2,
            norm_reward: false,
            ..Default::default()
        };
        run_vec_observed(&a2c, &mut env, &mut backend, &mut rng, |_, _, _| {});
        assert_eq!(backend.0.len(), 2);
        for (p, adv, ret) in backend.0.drain(..) {
            assert!(matches!(p.update, OnPolicyUpdate::A2c(_)));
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
            assert!(matches!(p.update, OnPolicyUpdate::Ppo(_)));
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
            fn act_batch(
                &mut self,
                _: &mut Rng,
                obs: crate::env::ObsBatch<'_>,
                out: &mut crate::backend::ActBatchOut,
            ) {
                let b = obs.batch_size;
                out.actions = vec![0.; b];
                out.logp = vec![0.; b];
                out.values = vec![0.; b];
            }
            fn value(&self, _: &[f32]) -> f32 {
                0.
            }
            fn value_batch(&self, _: &[f32], b: usize) -> Vec<f32> {
                vec![0.; b]
            }
            fn ppo_update_prepared(
                &mut self,
                _: &PpoBatch<'_>,
                p: &UpdateParams,
            ) -> Option<UpdateStats> {
                self.1.push(p.lr);
                Some(UpdateStats {
                    approx_kl: self.0,
                    ..Default::default()
                })
            }
            fn log_std_mean(&self) -> f32 {
                0.
            }
            fn save_checkpoint(&mut self, _: &Path) -> std::io::Result<()> {
                Err(std::io::ErrorKind::Unsupported.into())
            }
            fn load_checkpoint(&mut self, _: &Path) -> std::io::Result<()> {
                Err(std::io::ErrorKind::Unsupported.into())
            }
        }
        let cfg = Config {
            total_steps: 4,
            rollout_steps: 2,
            lr: 1e-3,
            norm_reward: false,
            update: crate::backend::PpoHyperparams {
                minibatch: 2,
                epochs: 2,
                desired_kl: Some(0.01),
                target_kl: None,
                ..Default::default()
            },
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
            norm_obs: true,
            ortho_init: true,
            update: crate::backend::PpoHyperparams {
                minibatch: 32,
                epochs: 2,
                desired_kl: Some(0.01),
                ..Default::default()
            },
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
        assert!(backend.net.obs_norm.is_some());
        assert!(backend.net.critic_obs_norm.is_some());
        let path = std::env::temp_dir().join(format!("ff-asym-{}.bin", std::process::id()));
        backend.save_checkpoint(&path).unwrap();
        let mut loaded = StdBackend::new_asymmetric(&mut rng, 2, 3, 1, vec![2.], false);
        loaded.load_checkpoint(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.obs_dim(), 2);
        assert_eq!(loaded.critic_obs_dim(), 3);
        let actor = [0.7, -0.1];
        let critic = [0.7, -0.1, 0.5];
        assert_eq!(
            crate::backend::ActBatchOut::sample(
                &mut backend,
                &mut Rng::new(5),
                crate::env::ObsBatch {
                    actor: &actor,
                    critic: Some(&critic),
                    batch_size: 1
                }
            ),
            crate::backend::ActBatchOut::sample(
                &mut loaded,
                &mut Rng::new(5),
                crate::env::ObsBatch {
                    actor: &actor,
                    critic: Some(&critic),
                    batch_size: 1
                }
            )
        );
        assert_eq!(backend.value(&critic), loaded.value(&critic));
        assert_eq!(
            loaded.net.critic_obs_norm.unwrap().count,
            backend.net.critic_obs_norm.unwrap().count
        );
    }
}
