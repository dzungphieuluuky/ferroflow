// PPO for continuous control over any Env. Single-env rollout, GAE, clipped surrogate, clipped value loss.
// Loss gradient convention: per-sample derivatives already include the 1/batch mean factor.

use crate::env::{Env, Rng};
use crate::mlp::ActorCritic;
use std::time::Instant;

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
            gamma: 0.9,
            gae_lambda: 0.95,
            rollout_steps: 2048,
            epochs: 10,
            minibatch: 64,
            clip: 0.2,
            vf_coef: 0.5,
            load_checkpoint: None,
            save_checkpoint: None,
            parallel_steps: false,
        }
    }
}

pub fn gae(rewards: &[f32], values: &[f32], dones: &[f32], last_value: f32, gamma: f32, lambda: f32) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    let mut adv = vec![0.0f32; n];
    let mut last = 0.0f32;
    for i in (0..n).rev() {
        let next_v = if i + 1 == n { last_value } else { values[i + 1] };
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

fn maybe_load(cfg: &Config, net: &mut ActorCritic, od: usize, ad: usize) -> f32 {
    if let Some(p) = &cfg.load_checkpoint {
        let (loaded, t) = crate::checkpoint::load(std::path::Path::new(p)).expect("load checkpoint");
        assert_eq!(loaded.actor.layers[0].in_dim, od, "checkpoint obs dim mismatch");
        assert_eq!(loaded.actor.layers.last().unwrap().out_dim, ad, "checkpoint act dim mismatch");
        assert_eq!(loaded.critic.layers.last().unwrap().out_dim, 1, "checkpoint critic dim mismatch");
        assert_eq!(loaded.act_bound.len(), ad, "checkpoint act_bound mismatch");
        *net = loaded;
        return t.max(1.0);
    }
    1.0
}

fn maybe_save(cfg: &Config, net: &ActorCritic, adam_t: f32) {
    if let Some(p) = &cfg.save_checkpoint {
        crate::checkpoint::save(net, adam_t, std::path::Path::new(p)).expect("save checkpoint");
    }
}
pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    let od = env.obs_dim();
    let ad = env.act_dim();
    let mut rng = Rng::new(cfg.seed);
    let mut net = ActorCritic::new(&mut rng, od, ad, env.act_bound());
    let mut adam_t = maybe_load(cfg, &mut net, od, ad);
    let mut obs = env.reset(&mut rng);
    let n = cfg.rollout_steps;
    let mut global = 0usize;
    let total_iters = cfg.total_steps / n;
    let mut recent: Vec<f32> = Vec::new();
    let mut ep_ret = 0.0f32;
    let start = Instant::now();
    for iter in 0..total_iters {
        let mut s_obs = vec![0.0f32; n * od];
        let mut s_act = vec![0.0f32; n * ad];
        let mut s_logp = vec![0.0f32; n];
        let mut s_rew = vec![0.0f32; n];
        let mut s_done = vec![0.0f32; n];
        let mut s_val = vec![0.0f32; n];
        for step in 0..n {
            global += 1;
            s_obs[step * od..(step + 1) * od].copy_from_slice(&obs);
            let (a, logp, _, value) = net.act(&mut rng, &obs);
            s_act[step * ad..(step + 1) * ad].copy_from_slice(&a);
            s_logp[step] = logp;
            s_val[step] = value;
            let (next, rew, done) = env.step(&a);
            s_rew[step] = rew;
            s_done[step] = if done { 1.0 } else { 0.0 };
            ep_ret += rew;
            obs = next;
            if done {
                recent.push(ep_ret);
                if recent.len() > 20 {
                    recent.remove(0);
                }
                ep_ret = 0.0;
                obs = env.reset(&mut rng);
            }
        }
        let last_value = net.mean_value(&obs).1;
        let (adv, ret) = gae(&s_rew, &s_val, &s_done, last_value, cfg.gamma, cfg.gae_lambda);
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let mut order: Vec<usize> = (0..n).collect();
        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, &mut rng);
            let mut start_idx = 0usize;
            while start_idx != n {
                let end = (start_idx + cfg.minibatch).min(n);
                let mb = &order[start_idx..end];
                update_minibatch(&mut net, mb, od, ad, &s_obs, &s_act, &s_logp, &s_val, &adv, &ret, lr_now, cfg, adam_t);
                adam_t += 1.0;
                start_idx = end;
            }
        }
        if iter % 10 == 9 || iter + 1 == total_iters {
            let mean_ret = if recent.is_empty() { 0.0 } else { recent.iter().sum::<f32>() / recent.len() as f32 };
            let v_mse: f32 = s_val.iter().zip(ret.iter()).map(|(v, r)| (v - r) * (v - r)).sum::<f32>() / n as f32;
            println!(
                "iter {}/{} steps {} ep_return {:.1} v_mse {:.1} log_std {:.2} elapsed {:.1}s",
                iter + 1,
                total_iters,
                global,
                mean_ret,
                v_mse,
                net.log_std,
                start.elapsed().as_secs_f64()
            );
        }
    }
    maybe_save(cfg, &net, adam_t);
    if recent.is_empty() { 0.0 } else { recent.iter().sum::<f32>() / recent.len() as f32 }
}

// Batched PPO over a VecEnv. cfg.rollout_steps is steps per env per
// iteration, so each iteration collects rollout_steps by num_envs samples.
// cfg.total_steps counts env steps across all envs.
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv) -> f32 {
    let od = venv.obs_dim();
    let ad = venv.act_dim();
    let n_envs = venv.num_envs();
    let mut rng = Rng::new(cfg.seed);
    let mut net = ActorCritic::new(&mut rng, od, ad, venv.act_bound());
    let mut adam_t = maybe_load(cfg, &mut net, od, ad);
    let mut obs = venv.reset_all(&mut rng);
    let steps_per_env = cfg.rollout_steps;
    let batch = steps_per_env * n_envs;
    let total_iters = cfg.total_steps / batch;
    let mut global = 0usize;
    let mut recent: Vec<f32> = Vec::new();
    let mut ep_ret = vec![0.0f32; n_envs];
    let start = Instant::now();
    for iter in 0..total_iters {
        let mut s_obs = vec![0.0f32; batch * od];
        let mut s_act = vec![0.0f32; batch * ad];
        let mut s_logp = vec![0.0f32; batch];
        let mut s_rew = vec![0.0f32; batch];
        let mut s_done = vec![0.0f32; batch];
        let mut s_val = vec![0.0f32; batch];
        for step in 0..steps_per_env {
            let base = step * n_envs;
            s_obs[base * od..(base + n_envs) * od].copy_from_slice(&obs);
            let (actions, logps, vals) = net.act_batch(&mut rng, &obs, n_envs);
            s_act[base * ad..(base + n_envs) * ad].copy_from_slice(&actions);
            s_logp[base..base + n_envs].copy_from_slice(&logps);
            s_val[base..base + n_envs].copy_from_slice(&vals);
            let (next, rews, dones) = if cfg.parallel_steps {
                venv.step_batch_par(&actions, &mut rng)
            } else {
                venv.step_batch(&actions, &mut rng)
            };
            for e in 0..n_envs {
                s_rew[base + e] = rews[e];
                s_done[base + e] = dones[e];
                ep_ret[e] += rews[e];
                if dones[e] == 1.0 {
                    recent.push(ep_ret[e]);
                    if recent.len() > 20 {
                        recent.remove(0);
                    }
                    ep_ret[e] = 0.0;
                }
            }
            global += n_envs;
            obs = next;
        }
        let last_values = net.critic.forward(&obs, n_envs).0;
        let mut adv = vec![0.0f32; batch];
        let mut ret = vec![0.0f32; batch];
        for e in 0..n_envs {
            let mut r_e = vec![0.0f32; steps_per_env];
            let mut v_e = vec![0.0f32; steps_per_env];
            let mut d_e = vec![0.0f32; steps_per_env];
            for s in 0..steps_per_env {
                let idx = s * n_envs + e;
                r_e[s] = s_rew[idx];
                v_e[s] = s_val[idx];
                d_e[s] = s_done[idx];
            }
            let (a_e, ret_e) = gae(&r_e, &v_e, &d_e, last_values[e], cfg.gamma, cfg.gae_lambda);
            for s in 0..steps_per_env {
                let idx = s * n_envs + e;
                adv[idx] = a_e[s];
                ret[idx] = ret_e[s];
            }
        }
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let mut order: Vec<usize> = (0..batch).collect();
        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, &mut rng);
            let mut start_idx = 0usize;
            while start_idx != batch {
                let end = (start_idx + cfg.minibatch).min(batch);
                let mb = &order[start_idx..end];
                update_minibatch(&mut net, mb, od, ad, &s_obs, &s_act, &s_logp, &s_val, &adv, &ret, lr_now, cfg, adam_t);
                adam_t += 1.0;
                start_idx = end;
            }
        }
        if iter % 10 == 9 || iter + 1 == total_iters {
            let mean_ret = if recent.is_empty() { 0.0 } else { recent.iter().sum::<f32>() / recent.len() as f32 };
            let v_mse: f32 = s_val.iter().zip(ret.iter()).map(|(v, r)| (v - r) * (v - r)).sum::<f32>() / batch as f32;
            println!(
                "iter {}/{} steps {} ep_return {:.1} v_mse {:.1} log_std {:.2} elapsed {:.1}s",
                iter + 1,
                total_iters,
                global,
                mean_ret,
                v_mse,
                net.log_std,
                start.elapsed().as_secs_f64()
            );
        }
    }
    maybe_save(cfg, &net, adam_t);
    if recent.is_empty() { 0.0 } else { recent.iter().sum::<f32>() / recent.len() as f32 }
}
fn shuffle(v: &mut [usize], rng: &mut Rng) {
    let mut i = v.len() - 1;
    while i > 0 {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
        i -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn update_minibatch(
    net: &mut ActorCritic,
    mb: &[usize],
    od: usize,
    ad: usize,
    s_obs: &[f32],
    s_act: &[f32],
    s_logp: &[f32],
    s_val: &[f32],
    adv_all: &[f32],
    ret_all: &[f32],
    lr: f32,
    cfg: &Config,
    adam_t: f32,
) {
    let b = mb.len();
    let mut obs_b = vec![0.0f32; b * od];
    let mut act_b = vec![0.0f32; b * ad];
    let mut adv_b = vec![0.0f32; b];
    for (k, i) in mb.iter().enumerate() {
        obs_b[k * od..(k + 1) * od].copy_from_slice(&s_obs[i * od..(i + 1) * od]);
        act_b[k * ad..(k + 1) * ad].copy_from_slice(&s_act[i * ad..(i + 1) * ad]);
        adv_b[k] = adv_all[*i];
    }
    let mean_a: f32 = adv_b.iter().sum::<f32>() / b as f32;
    let var_a: f32 = adv_b.iter().map(|a| (a - mean_a) * (a - mean_a)).sum::<f32>() / b as f32;
    let std_a = var_a.sqrt() + 1e-8;
    for a in adv_b.iter_mut() {
        *a = (*a - mean_a) / std_a;
    }
    net.zero_grad();
    let std = net.std_dev();
    let log_std = net.log_std;
    let (raw, acts) = net.actor.forward(&obs_b, b);
    let mut grad_raw = vec![0.0f32; b * ad];
    let mut grad_log_std = 0.0f32;
    for k in 0..b {
        let i = mb[k];
        let mut new_logp = 0.0f32;
        let mut means = vec![0.0f32; ad];
        for d in 0..ad {
            let idx = k * ad + d;
            let mean = net.act_bound[d] * raw[idx].tanh();
            means[d] = mean;
            let z = (act_b[idx] - mean) / std;
            new_logp += -0.5 * z * z - log_std - 0.9189385332046727;
        }
        let ratio = (new_logp - s_logp[i]).exp();
        let unclipped = ratio * adv_b[k];
        let clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv_b[k];
        let active = if unclipped > clipped { 0.0 } else { 1.0 };
        let dlogp = -active * adv_b[k] * ratio / b as f32;
        for d in 0..ad {
            let idx = k * ad + d;
            let z = (act_b[idx] - means[d]) / std;
            grad_log_std += dlogp * (z * z - 1.0);
            let dmean = dlogp * (act_b[idx] - means[d]) / (std * std);
            let t = raw[idx].tanh();
            grad_raw[idx] = dmean * net.act_bound[d] * (1.0 - t * t);
        }
    }
    net.add_log_std_grad(grad_log_std);
    let _ = net.actor.backward(&acts, b, &grad_raw, false);
    let (vals, vacts) = net.critic.forward(&obs_b, b);
    let mut grad_v = vec![0.0f32; b];
    for k in 0..b {
        let i = mb[k];
        let e = vals[k] - ret_all[i];
        let vc = s_val[i] + (vals[k] - s_val[i]).clamp(-cfg.clip, cfg.clip);
        let ec = vc - ret_all[i];
        let dval = if ec * ec > e * e {
            if (vals[k] - s_val[i]).abs() > cfg.clip { 0.0 } else { ec }
        } else {
            e
        };
        grad_v[k] = cfg.vf_coef * dval / b as f32;
    }
    let _ = net.critic.backward(&vacts, b, &grad_v, false);
    net.adam_step(lr, adam_t);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_vec_smoke_pendulum() {
        use crate::env::Pendulum;
        use crate::vec_env::VecEnv;
        let envs: Vec<Box<dyn Env>> = (0..4).map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>).collect();
        let mut venv = VecEnv::new(envs);
        let mut cfg = Config::default();
        cfg.total_steps = 4096;
        cfg.rollout_steps = 64;
        cfg.epochs = 2;
        cfg.minibatch = 32;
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
}
