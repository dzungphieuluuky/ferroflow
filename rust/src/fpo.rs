//! FPO & FPO++ (Flow Matching Policy Gradients) for continuous control.
//! Rust port of `leanrl/common/flow.py`, `leanrl/fpo_continuous_action.py`,
//! and `leanrl/fpo_pp_continuous_action.py`. Std-only.

use crate::env::{Env, Rng};
use crate::mlp::{Activation, Net};
use crate::ppo::gae;
use std::time::Instant;

const TIME_DIM: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Surrogate {
    Ppo,
    Spo,
    Aspo,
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
    pub max_grad_norm: f32,
    pub surrogate: Surrogate,
    pub fpo_pp: bool,
    pub integration_steps: usize,
    pub num_mc: usize,
    pub group_size: usize,
    pub t_beta: f32,
    pub min_t: f32,
    pub max_t: f32,
    pub hidden_dim: usize,
    pub cfm_clamp: f32,
    pub neg_adv_clamp: f32,
    pub cfm_diff_clamp: f32,
    pub huber_delta: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 1,
            total_steps: 40_960,
            lr: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            rollout_steps: 1024,
            epochs: 4,
            minibatch: 64,
            clip: 0.2,
            vf_coef: 0.5,
            max_grad_norm: 0.5,
            surrogate: Surrogate::Aspo,
            fpo_pp: true,
            integration_steps: 10,
            num_mc: 8,
            group_size: 1,
            t_beta: 1.0,
            min_t: 0.1,
            max_t: 0.9,
            hidden_dim: 64,
            cfm_clamp: 20.0,
            neg_adv_clamp: 20.0,
            cfm_diff_clamp: 10.0,
            huber_delta: 0.5,
        }
    }
}

#[derive(Clone)]
pub struct VelocityNet {
    pub net: Net,
    pub obs_dim: usize,
    pub act_dim: usize,
}

impl VelocityNet {
    pub fn new(rng: &mut Rng, obs_dim: usize, act_dim: usize, hidden_dim: usize) -> Self {
        let in_dim = act_dim + TIME_DIM + obs_dim;
        // Zero-init output layer gives identity-noise start.
        let net = Net::new_with_act_and_last_scale(
            rng,
            &[in_dim, hidden_dim, hidden_dim, hidden_dim, act_dim],
            Activation::SiLU,
            0.0,
        );
        VelocityNet {
            net,
            obs_dim,
            act_dim,
        }
    }

    fn build_input(&self, x_t: &[f32], t: &[f32], obs: &[f32], batch: usize) -> Vec<f32> {
        let in_dim = self.act_dim + TIME_DIM + self.obs_dim;
        let half = TIME_DIM / 2;
        let mut freqs = [0.0f32; TIME_DIM / 2];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = ((2 * i) as f32 * -(10_000.0f32.ln()) / TIME_DIM as f32).exp();
        }
        let mut inp = vec![0.0f32; batch * in_dim];
        for k in 0..batch {
            let base = k * in_dim;
            inp[base..base + self.act_dim]
                .copy_from_slice(&x_t[k * self.act_dim..(k + 1) * self.act_dim]);
            for i in 0..half {
                let arg = t[k] * freqs[i] * 2.0 * std::f32::consts::PI;
                inp[base + self.act_dim + i] = arg.sin();
                inp[base + self.act_dim + half + i] = arg.cos();
            }
            inp[base + self.act_dim + TIME_DIM..base + in_dim]
                .copy_from_slice(&obs[k * self.obs_dim..(k + 1) * self.obs_dim]);
        }
        inp
    }

    pub fn forward(
        &self,
        x_t: &[f32],
        t: &[f32],
        obs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let inp = self.build_input(x_t, t, obs, batch);
        self.net.forward(&inp, batch)
    }

    pub fn euler_sample(&self, obs: &[f32], steps: usize, rng: &mut Rng) -> Vec<f32> {
        self.euler_sample_batch(obs, 1, steps, rng)
    }

    pub fn euler_sample_batch(
        &self,
        obs: &[f32],
        batch: usize,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut x: Vec<f32> = (0..batch * self.act_dim).map(|_| rng.normal()).collect();
        let dt = 1.0 / steps as f32;
        let mut t = vec![0.0f32; batch];
        for i in 0..steps {
            let tv = i as f32 * dt;
            for v in t.iter_mut() {
                *v = tv;
            }
            let inp = self.build_input(&x, &t, obs, batch);
            let v = self.net.forward_eval(&inp, batch);
            for (xi, &vi) in x.iter_mut().zip(v.iter()) {
                *xi += vi * dt;
            }
        }
        for v in x.iter_mut() {
            *v = v.clamp(-1.0, 1.0);
        }
        x
    }
}

fn sample_t_beta(beta: f32, rng: &mut Rng) -> f32 {
    let u = rng.next_f32().clamp(0.0, 1.0 - 1e-7);
    let t_up = 0.005 + 0.99 * (1.0 - (1.0 - u).powf(1.0 / beta));
    1.0 - t_up
}

#[allow(clippy::too_many_arguments)]
fn cfm_eval(
    vel: &VelocityNet,
    actions: &[f32],
    obs: &[f32],
    t_draw: &[f32],
    eps_draw: &[f32],
    b: usize,
    m: usize,
    huber_delta: f32,
    sqrt_reduction: bool,
) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let ad = vel.act_dim;
    let od = vel.obs_dim;
    let bm = b * m;
    let mut x_t = vec![0.0f32; bm * ad];
    let mut obs_flat = vec![0.0f32; bm * od];
    for k in 0..b {
        for j in 0..m {
            let row = k * m + j;
            let t = t_draw[row];
            obs_flat[row * od..(row + 1) * od].copy_from_slice(&obs[k * od..(k + 1) * od]);
            for d in 0..ad {
                let eps = eps_draw[row * ad + d];
                let act = actions[k * ad + d];
                x_t[row * ad + d] = eps + t * (act - eps);
            }
        }
    }
    let (v_out, cache) = vel.forward(&x_t, t_draw, &obs_flat, bm);
    let mut diff = vec![0.0f32; bm * ad];
    let mut losses = vec![0.0f32; bm];
    let denom = if sqrt_reduction {
        (ad as f32).sqrt()
    } else {
        ad as f32
    };
    for k in 0..b {
        for j in 0..m {
            let row = k * m + j;
            let mut sum = 0.0f32;
            for d in 0..ad {
                let target = actions[k * ad + d] - eps_draw[row * ad + d];
                let df = v_out[row * ad + d] - target;
                diff[row * ad + d] = df;
                if huber_delta > 0.0 {
                    let abs_d = df.abs();
                    sum += if abs_d > huber_delta {
                        2.0 * huber_delta * abs_d - huber_delta * huber_delta
                    } else {
                        df * df
                    };
                } else {
                    sum += df * df;
                }
            }
            losses[row] = sum / denom;
        }
    }
    (losses, diff, cache)
}

fn shuffle(v: &mut [usize], rng: &mut Rng) {
    let mut i = v.len() - 1;
    while i > 0 {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
        i -= 1;
    }
}

fn surrogate_grad_ratio(ratio: f32, adv: f32, clip: f32, surr: Surrogate) -> f32 {
    let use_ppo = match surr {
        Surrogate::Ppo => true,
        Surrogate::Spo => false,
        Surrogate::Aspo => adv > 0.0,
    };
    if use_ppo {
        let unclipped = ratio * adv;
        let clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * adv;
        if unclipped > clipped {
            0.0
        } else {
            adv
        }
    } else {
        adv - (adv.abs() / clip) * (ratio - 1.0)
    }
}

pub fn run(cfg: &Config, env: &mut dyn Env) -> f32 {
    let od = env.obs_dim();
    let ad = env.act_dim();
    let bound = env.act_bound();
    let mut rng = Rng::new(cfg.seed);

    let mut vel = VelocityNet::new(&mut rng, od, ad, cfg.hidden_dim);
    let mut critic = Net::new(&mut rng, &[od, 64, 64, 1]);

    let m = cfg.num_mc;
    let group = if cfg.fpo_pp {
        cfg.group_size.max(1).min(m)
    } else {
        m
    };
    assert_eq!(m % group, 0, "group_size must divide num_mc");
    let n_groups = m / group;

    let n = cfg.rollout_steps;
    let total_iters = (cfg.total_steps / n).max(1);
    let mut obs = env.reset(&mut rng);
    let mut ep_ret = 0.0f32;
    let mut recent: Vec<f32> = Vec::new();
    let mut adam_t = 1.0f32;
    let start = Instant::now();

    for iter in 0..total_iters {
        let mut s_obs = vec![0.0f32; n * od];
        let mut s_act = vec![0.0f32; n * ad];
        let mut s_rew = vec![0.0f32; n];
        let mut s_done = vec![0.0f32; n];
        let mut s_val = vec![0.0f32; n];
        let mut s_t = vec![0.0f32; if cfg.fpo_pp { n * m } else { 0 }];
        let mut s_eps = vec![0.0f32; if cfg.fpo_pp { n * m * ad } else { 0 }];
        let mut s_cfm_old = vec![0.0f32; if cfg.fpo_pp { n * m } else { 0 }];

        for step in 0..n {
            s_obs[step * od..(step + 1) * od].copy_from_slice(&obs);
            let flow_act = vel.euler_sample(&obs, cfg.integration_steps, &mut rng);
            let val = critic.forward_eval(&obs, 1)[0];
            s_act[step * ad..(step + 1) * ad].copy_from_slice(&flow_act);
            s_val[step] = val;

            if cfg.fpo_pp {
                let t_base = step * m;
                let eps_base = step * m * ad;
                for j in 0..m {
                    s_t[t_base + j] = sample_t_beta(cfg.t_beta, &mut rng);
                    for d in 0..ad {
                        s_eps[eps_base + j * ad + d] = rng.normal();
                    }
                }
                let (old_l, _, _) = cfm_eval(
                    &vel,
                    &flow_act,
                    &obs,
                    &s_t[t_base..t_base + m],
                    &s_eps[eps_base..eps_base + m * ad],
                    1,
                    m,
                    0.0,
                    true,
                );
                s_cfm_old[t_base..t_base + m].copy_from_slice(&old_l);
            }

            let env_act: Vec<f32> = flow_act
                .iter()
                .zip(bound.iter())
                .map(|(&a, &b)| a.clamp(-1.0, 1.0) * b)
                .collect();
            let (next, rew, terminated, truncated) = env.step_ex(&env_act);
            let done = terminated || truncated;
            let boot_rew = if truncated && !terminated {
                rew + cfg.gamma * critic.forward_eval(&next, 1)[0]
            } else {
                rew
            };
            s_rew[step] = boot_rew;
            s_done[step] = if done { 1.0 } else { 0.0 };
            ep_ret += rew;
            obs = if done {
                recent.push(ep_ret);
                if recent.len() > 20 {
                    recent.remove(0);
                }
                ep_ret = 0.0;
                env.reset(&mut rng)
            } else {
                next
            };
        }

        let last_val = critic.forward_eval(&obs, 1)[0];
        let (adv, ret) = gae(&s_rew, &s_val, &s_done, last_val, cfg.gamma, cfg.gae_lambda);
        let old_vel = if cfg.fpo_pp { None } else { Some(vel.clone()) };
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let mut order: Vec<usize> = (0..n).collect();

        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, &mut rng);
            let mut start_idx = 0usize;
            while start_idx != n {
                let end = (start_idx + cfg.minibatch).min(n);
                let mb = &order[start_idx..end];
                let b = mb.len();
                let mut obs_b = vec![0.0f32; b * od];
                let mut act_b = vec![0.0f32; b * ad];
                let mut raw_adv_b = vec![0.0f32; b];
                let mut ret_b = vec![0.0f32; b];
                let mut t_b = vec![0.0f32; b * m];
                let mut eps_b = vec![0.0f32; b * m * ad];
                let mut old_l_b = vec![0.0f32; b * m];

                for (k, &idx) in mb.iter().enumerate() {
                    obs_b[k * od..(k + 1) * od].copy_from_slice(&s_obs[idx * od..(idx + 1) * od]);
                    act_b[k * ad..(k + 1) * ad].copy_from_slice(&s_act[idx * ad..(idx + 1) * ad]);
                    raw_adv_b[k] = adv[idx];
                    ret_b[k] = ret[idx];
                    if cfg.fpo_pp {
                        t_b[k * m..(k + 1) * m].copy_from_slice(&s_t[idx * m..(idx + 1) * m]);
                        eps_b[k * m * ad..(k + 1) * m * ad]
                            .copy_from_slice(&s_eps[idx * m * ad..(idx + 1) * m * ad]);
                        old_l_b[k * m..(k + 1) * m]
                            .copy_from_slice(&s_cfm_old[idx * m..(idx + 1) * m]);
                    } else {
                        for j in 0..m {
                            t_b[k * m + j] = rng.uniform(cfg.min_t, cfg.max_t);
                            for d in 0..ad {
                                eps_b[(k * m + j) * ad + d] = rng.normal();
                            }
                        }
                    }
                }

                let mean_a: f32 = raw_adv_b.iter().sum::<f32>() / b as f32;
                let var_a: f32 = raw_adv_b
                    .iter()
                    .map(|a| (a - mean_a) * (a - mean_a))
                    .sum::<f32>()
                    / b as f32;
                let std_a = var_a.sqrt() + 1e-8;
                let adv_b: Vec<f32> = raw_adv_b.iter().map(|a| (a - mean_a) / std_a).collect();

                let huber = if cfg.fpo_pp { 0.0 } else { cfg.huber_delta };
                let sqrt_red = cfg.fpo_pp;
                if let Some(ref ov) = old_vel {
                    let (ol, _, _) =
                        cfm_eval(ov, &act_b, &obs_b, &t_b, &eps_b, b, m, huber, sqrt_red);
                    old_l_b = ol;
                }
                let (new_l_b, diff, vcache) =
                    cfm_eval(&vel, &act_b, &obs_b, &t_b, &eps_b, b, m, huber, sqrt_red);

                let denom = if sqrt_red {
                    (ad as f32).sqrt()
                } else {
                    ad as f32
                };
                let mut grad_vout = vec![0.0f32; b * m * ad];
                for k in 0..b {
                    let max_new = if cfg.fpo_pp && raw_adv_b[k] <= 0.0 {
                        cfg.cfm_clamp.min(cfg.neg_adv_clamp)
                    } else {
                        cfg.cfm_clamp
                    };
                    for g in 0..n_groups {
                        let g_start = k * m + g * group;
                        let mut lo_sum = 0.0f32;
                        let mut ln_sum = 0.0f32;
                        for j in 0..group {
                            lo_sum += old_l_b[g_start + j];
                            ln_sum += new_l_b[g_start + j];
                        }
                        let lo_g = (lo_sum / group as f32).min(cfg.cfm_clamp);
                        let ln_raw = ln_sum / group as f32;
                        let ln_g = ln_raw.min(max_new);
                        let delta = lo_g - ln_g;
                        let safe = if cfg.fpo_pp {
                            delta.min(cfg.cfm_diff_clamp)
                        } else {
                            delta.clamp(-cfg.cfm_diff_clamp, cfg.cfm_diff_clamp)
                        };
                        let ratio = safe.exp();
                        let dsurr_dr =
                            surrogate_grad_ratio(ratio, adv_b[k], cfg.clip, cfg.surrogate);
                        // d(-surr)/d(ln_g) = +dsurr_dr * ratio / (b * n_groups) if not clamped
                        let dloss_dln_g = if ln_raw <= max_new {
                            dsurr_dr * ratio / (b * n_groups) as f32
                        } else {
                            0.0
                        };
                        let dloss_ddraw = dloss_dln_g / group as f32;
                        for j in 0..group {
                            let row = g_start + j;
                            for d in 0..ad {
                                let df = diff[row * ad + d];
                                let dsq = if huber > 0.0 && df.abs() > huber {
                                    2.0 * huber * df.signum()
                                } else {
                                    2.0 * df
                                };
                                grad_vout[row * ad + d] = dloss_ddraw * dsq / denom;
                            }
                        }
                    }
                }

                vel.net.zero_grad();
                let _ = vel.net.backward(&vcache, b * m, &grad_vout, false);

                let (vals, ccache) = critic.forward(&obs_b, b);
                let mut grad_v = vec![0.0f32; b];
                for k in 0..b {
                    grad_v[k] = cfg.vf_coef * (vals[k] - ret_b[k]) / b as f32;
                }
                critic.zero_grad();
                let _ = critic.backward(&ccache, b, &grad_v, false);

                let norm = (vel.net.grad_norm_sq() + critic.grad_norm_sq()).sqrt();
                if cfg.max_grad_norm > 0.0 && norm > cfg.max_grad_norm {
                    let sc = cfg.max_grad_norm / norm;
                    vel.net.scale_grad(sc);
                    critic.scale_grad(sc);
                }
                vel.net.adam_step(lr_now, adam_t);
                critic.adam_step(lr_now, adam_t);
                adam_t += 1.0;
                start_idx = end;
            }
        }

        if iter % 5 == 4 || iter + 1 == total_iters {
            let avg = if recent.is_empty() {
                0.0
            } else {
                recent.iter().sum::<f32>() / recent.len() as f32
            };
            let tag = if cfg.fpo_pp { "fpo++" } else { "fpo" };
            println!(
                "{} iter {}/{} steps {} ep_return {:.1} elapsed {:.1}s",
                tag,
                iter + 1,
                total_iters,
                (iter + 1) * n,
                avg,
                start.elapsed().as_secs_f64()
            );
        }
    }
    if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    }
}

/// Batched FPO / FPO++ over `VecEnv` (supports persistent thread pool with `parallel_steps`).
pub fn run_vec(cfg: &Config, venv: &mut crate::vec_env::VecEnv, parallel_steps: bool) -> f32 {
    let od = venv.obs_dim();
    let ad = venv.act_dim();
    let bound = venv.act_bound();
    let n_envs = venv.num_envs();
    let mut rng = Rng::new(cfg.seed);

    let mut vel = VelocityNet::new(&mut rng, od, ad, cfg.hidden_dim);
    let mut critic = Net::new(&mut rng, &[od, 64, 64, 1]);

    let m = cfg.num_mc;
    let group = if cfg.fpo_pp {
        cfg.group_size.max(1).min(m)
    } else {
        m
    };
    assert_eq!(m % group, 0, "group_size must divide num_mc");
    let n_groups = m / group;

    let steps_per_env = cfg.rollout_steps;
    let batch = steps_per_env * n_envs;
    let total_iters = (cfg.total_steps / batch).max(1);
    let mut obs = venv.reset_all(&mut rng);
    let mut ep_ret = vec![0.0f32; n_envs];
    let mut recent: Vec<f32> = Vec::new();
    let mut adam_t = 1.0f32;
    let start = Instant::now();

    for iter in 0..total_iters {
        let mut s_obs = vec![0.0f32; batch * od];
        let mut s_act = vec![0.0f32; batch * ad];
        let mut s_rew = vec![0.0f32; batch];
        let mut s_done = vec![0.0f32; batch];
        let mut s_val = vec![0.0f32; batch];
        let mut s_t = vec![0.0f32; if cfg.fpo_pp { batch * m } else { 0 }];
        let mut s_eps = vec![0.0f32; if cfg.fpo_pp { batch * m * ad } else { 0 }];
        let mut s_cfm_old = vec![0.0f32; if cfg.fpo_pp { batch * m } else { 0 }];

        for step in 0..steps_per_env {
            let base = step * n_envs;
            s_obs[base * od..(base + n_envs) * od].copy_from_slice(&obs);
            let flow_acts = vel.euler_sample_batch(&obs, n_envs, cfg.integration_steps, &mut rng);
            let vals = critic.forward_eval(&obs, n_envs);
            s_act[base * ad..(base + n_envs) * ad].copy_from_slice(&flow_acts);
            s_val[base..base + n_envs].copy_from_slice(&vals);

            if cfg.fpo_pp {
                let t_base = base * m;
                let eps_base = base * m * ad;
                for i in 0..n_envs * m {
                    s_t[t_base + i] = sample_t_beta(cfg.t_beta, &mut rng);
                    for d in 0..ad {
                        s_eps[eps_base + i * ad + d] = rng.normal();
                    }
                }
                let (old_l, _, _) = cfm_eval(
                    &vel,
                    &flow_acts,
                    &obs,
                    &s_t[t_base..t_base + n_envs * m],
                    &s_eps[eps_base..eps_base + n_envs * m * ad],
                    n_envs,
                    m,
                    0.0,
                    true,
                );
                s_cfm_old[t_base..t_base + n_envs * m].copy_from_slice(&old_l);
            }

            let mut env_acts = vec![0.0f32; n_envs * ad];
            for e in 0..n_envs {
                for (d, &b) in bound.iter().enumerate() {
                    let idx = e * ad + d;
                    env_acts[idx] = flow_acts[idx].clamp(-1.0, 1.0) * b;
                }
            }
            let (next, rews, dones, trunc_obs) = if parallel_steps {
                venv.step_batch_par_ex(&env_acts, &mut rng)
            } else {
                venv.step_batch_ex(&env_acts, &mut rng)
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
            for (e, fobs) in trunc_obs {
                s_rew[base + e] += cfg.gamma * critic.forward_eval(&fobs, 1)[0];
            }
            obs = next;
        }

        let last_vals = critic.forward_eval(&obs, n_envs);
        let mut adv = vec![0.0f32; batch];
        let mut ret = vec![0.0f32; batch];
        for (e, &lv) in last_vals.iter().enumerate() {
            let mut r_e = vec![0.0f32; steps_per_env];
            let mut v_e = vec![0.0f32; steps_per_env];
            let mut d_e = vec![0.0f32; steps_per_env];
            for s in 0..steps_per_env {
                let idx = s * n_envs + e;
                r_e[s] = s_rew[idx];
                v_e[s] = s_val[idx];
                d_e[s] = s_done[idx];
            }
            let (a_e, ret_e) = gae(&r_e, &v_e, &d_e, lv, cfg.gamma, cfg.gae_lambda);
            for s in 0..steps_per_env {
                let idx = s * n_envs + e;
                adv[idx] = a_e[s];
                ret[idx] = ret_e[s];
            }
        }

        let old_vel = if cfg.fpo_pp { None } else { Some(vel.clone()) };
        let lr_now = cfg.lr * (1.0 - iter as f32 / total_iters as f32);
        let mut order: Vec<usize> = (0..batch).collect();

        for _epoch in 0..cfg.epochs {
            shuffle(&mut order, &mut rng);
            let mut start_idx = 0usize;
            while start_idx != batch {
                let end = (start_idx + cfg.minibatch).min(batch);
                let mb = &order[start_idx..end];
                let b = mb.len();
                let mut obs_b = vec![0.0f32; b * od];
                let mut act_b = vec![0.0f32; b * ad];
                let mut raw_adv_b = vec![0.0f32; b];
                let mut ret_b = vec![0.0f32; b];
                let mut t_b = vec![0.0f32; b * m];
                let mut eps_b = vec![0.0f32; b * m * ad];
                let mut old_l_b = vec![0.0f32; b * m];

                for (k, &idx) in mb.iter().enumerate() {
                    obs_b[k * od..(k + 1) * od].copy_from_slice(&s_obs[idx * od..(idx + 1) * od]);
                    act_b[k * ad..(k + 1) * ad].copy_from_slice(&s_act[idx * ad..(idx + 1) * ad]);
                    raw_adv_b[k] = adv[idx];
                    ret_b[k] = ret[idx];
                    if cfg.fpo_pp {
                        t_b[k * m..(k + 1) * m].copy_from_slice(&s_t[idx * m..(idx + 1) * m]);
                        eps_b[k * m * ad..(k + 1) * m * ad]
                            .copy_from_slice(&s_eps[idx * m * ad..(idx + 1) * m * ad]);
                        old_l_b[k * m..(k + 1) * m]
                            .copy_from_slice(&s_cfm_old[idx * m..(idx + 1) * m]);
                    } else {
                        for j in 0..m {
                            t_b[k * m + j] = rng.uniform(cfg.min_t, cfg.max_t);
                            for d in 0..ad {
                                eps_b[(k * m + j) * ad + d] = rng.normal();
                            }
                        }
                    }
                }

                let mean_a: f32 = raw_adv_b.iter().sum::<f32>() / b as f32;
                let var_a: f32 = raw_adv_b
                    .iter()
                    .map(|a| (a - mean_a) * (a - mean_a))
                    .sum::<f32>()
                    / b as f32;
                let std_a = var_a.sqrt() + 1e-8;
                let adv_b: Vec<f32> = raw_adv_b.iter().map(|a| (a - mean_a) / std_a).collect();

                let huber = if cfg.fpo_pp { 0.0 } else { cfg.huber_delta };
                let sqrt_red = cfg.fpo_pp;
                if let Some(ref ov) = old_vel {
                    let (ol, _, _) =
                        cfm_eval(ov, &act_b, &obs_b, &t_b, &eps_b, b, m, huber, sqrt_red);
                    old_l_b = ol;
                }
                let (new_l_b, diff, vcache) =
                    cfm_eval(&vel, &act_b, &obs_b, &t_b, &eps_b, b, m, huber, sqrt_red);

                let denom = if sqrt_red {
                    (ad as f32).sqrt()
                } else {
                    ad as f32
                };
                let mut grad_vout = vec![0.0f32; b * m * ad];
                for k in 0..b {
                    let max_new = if cfg.fpo_pp && raw_adv_b[k] <= 0.0 {
                        cfg.cfm_clamp.min(cfg.neg_adv_clamp)
                    } else {
                        cfg.cfm_clamp
                    };
                    for g in 0..n_groups {
                        let g_start = k * m + g * group;
                        let mut lo_sum = 0.0f32;
                        let mut ln_sum = 0.0f32;
                        for j in 0..group {
                            lo_sum += old_l_b[g_start + j];
                            ln_sum += new_l_b[g_start + j];
                        }
                        let lo_g = (lo_sum / group as f32).min(cfg.cfm_clamp);
                        let ln_raw = ln_sum / group as f32;
                        let ln_g = ln_raw.min(max_new);
                        let delta = lo_g - ln_g;
                        let safe = if cfg.fpo_pp {
                            delta.min(cfg.cfm_diff_clamp)
                        } else {
                            delta.clamp(-cfg.cfm_diff_clamp, cfg.cfm_diff_clamp)
                        };
                        let ratio = safe.exp();
                        let dsurr_dr =
                            surrogate_grad_ratio(ratio, adv_b[k], cfg.clip, cfg.surrogate);
                        let dloss_dln_g = if ln_raw <= max_new {
                            dsurr_dr * ratio / (b * n_groups) as f32
                        } else {
                            0.0
                        };
                        let dloss_ddraw = dloss_dln_g / group as f32;
                        for j in 0..group {
                            let row = g_start + j;
                            for d in 0..ad {
                                let df = diff[row * ad + d];
                                let dsq = if huber > 0.0 && df.abs() > huber {
                                    2.0 * huber * df.signum()
                                } else {
                                    2.0 * df
                                };
                                grad_vout[row * ad + d] = dloss_ddraw * dsq / denom;
                            }
                        }
                    }
                }

                vel.net.zero_grad();
                let _ = vel.net.backward(&vcache, b * m, &grad_vout, false);

                let (vals, ccache) = critic.forward(&obs_b, b);
                let mut grad_v = vec![0.0f32; b];
                for k in 0..b {
                    grad_v[k] = cfg.vf_coef * (vals[k] - ret_b[k]) / b as f32;
                }
                critic.zero_grad();
                let _ = critic.backward(&ccache, b, &grad_v, false);

                let norm = (vel.net.grad_norm_sq() + critic.grad_norm_sq()).sqrt();
                if cfg.max_grad_norm > 0.0 && norm > cfg.max_grad_norm {
                    let sc = cfg.max_grad_norm / norm;
                    vel.net.scale_grad(sc);
                    critic.scale_grad(sc);
                }
                vel.net.adam_step(lr_now, adam_t);
                critic.adam_step(lr_now, adam_t);
                adam_t += 1.0;
                start_idx = end;
            }
        }

        if iter % 5 == 4 || iter + 1 == total_iters {
            let avg = if recent.is_empty() {
                0.0
            } else {
                recent.iter().sum::<f32>() / recent.len() as f32
            };
            let tag = if cfg.fpo_pp { "fpo++(vec)" } else { "fpo(vec)" };
            println!(
                "{} iter {}/{} steps {} ep_return {:.1} elapsed {:.1}s",
                tag,
                iter + 1,
                total_iters,
                (iter + 1) * batch,
                avg,
                start.elapsed().as_secs_f64()
            );
        }
    }
    if recent.is_empty() {
        0.0
    } else {
        recent.iter().sum::<f32>() / recent.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Pendulum;

    #[test]
    fn fpo_and_fpo_pp_pendulum_smoke() {
        let mut env = Pendulum::new(200);
        let mut cfg = Config {
            total_steps: 512,
            rollout_steps: 256,
            epochs: 2,
            minibatch: 64,
            num_mc: 4,
            hidden_dim: 32,
            integration_steps: 4,
            fpo_pp: false,
            ..Default::default()
        };

        let r1 = run(&cfg, &mut env);
        assert!(r1.is_finite());

        cfg.fpo_pp = true;
        let r2 = run(&cfg, &mut env);
        assert!(r2.is_finite());
    }
}
