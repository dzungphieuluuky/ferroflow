//! Return-verified proximal policy iteration for single-action flow policies.
//! https://fantastic-ml.com/tasks/rl-for-flow-policies/claude-opus-5-5/
use crate::critics::concat_obs_act;
use crate::env::{Env, Rng};
use crate::fpo::VelocityNet;
use crate::mlp::{Activation, Net};
use crate::replay::{ReplayBatch, ReplayBuffer};

pub struct Config {
    pub seed: u64,
    pub steps: usize,
    pub lr: f32,
    pub integration_steps: usize,
    pub initial_scale: f32,
    pub allow_decoder_switch: bool,
    pub alpha: f32,
    pub anchor_weight: f32,
    pub reward_scale: f32,
    pub success_metric: bool,
    pub window: usize,
    pub ensemble: usize,
    pub batch: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 1,
            steps: 24000,
            lr: 0.0003,
            integration_steps: 5,
            initial_scale: 1.,
            allow_decoder_switch: true,
            alpha: 0.12,
            anchor_weight: 12.5 / 28.,
            reward_scale: 5.,
            success_metric: false,
            window: 6,
            ensemble: 10,
            batch: 64,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Stats {
    mean: f32,
    var: f32,
    n: usize,
}
impl Stats {
    fn add(&mut self, x: f32) {
        assert!(x.is_finite());
        let d = x - self.mean;
        self.n += 1;
        self.mean += d / self.n as f32;
        self.var += d * (x - self.mean);
    }
    fn z(self, other: Self, binary: bool) -> f32 {
        let (n, m) = (self.n as f32, other.n as f32);
        let variance = if binary {
            let p = (self.mean + other.mean) * 0.5;
            (p * (1. - p)).max(1e-4) * (1. / n + 1. / m)
        } else {
            self.var / (n * n) + other.var / (m * m)
        };
        (self.mean - other.mean) / (variance.max(0.) + 1e-9).sqrt()
    }
}

#[derive(Debug, PartialEq)]
enum Decision {
    Accept(bool),
    Hold,
    Restart,
    Recalibrate,
}

struct Gate {
    base: Stats,
    deployed: Stats,
    cusum: f32,
    kq: f32,
    recheck: bool,
}
impl Gate {
    fn new(base: Stats) -> Self {
        Self {
            base,
            deployed: base,
            cusum: 0.,
            kq: 0.5,
            recheck: false,
        }
    }
    fn check(&mut self, w: Stats, binary: bool) -> Decision {
        if self.recheck {
            self.deployed = w;
            self.recheck = false;
            return Decision::Recalibrate;
        }
        let z = w.z(self.deployed, binary);
        if z >= 0.5 {
            self.deployed = Stats {
                mean: self.deployed.mean + 0.25 * (w.mean - self.deployed.mean),
                ..w
            };
            self.cusum = 0.;
            self.kq = (self.kq * 1.5).min(1.);
            return Decision::Accept(!binary || w.z(self.base, true) >= 2.);
        }
        self.cusum = (self.cusum - z - 1.).max(0.);
        if self.cusum > 4. {
            self.cusum = 0.;
            self.kq = (self.kq * 0.5).max(0.05);
            self.recheck = true;
            Decision::Restart
        } else {
            Decision::Hold
        }
    }
}

struct Learner {
    actor: VelocityNet,
    anchor: VelocityNet,
    ema: VelocityNet,
    critics: Vec<Net>,
    targets: Vec<Net>,
    critic_t: usize,
    actor_t: usize,
}

impl Learner {
    fn new(cfg: &Config, base: &VelocityNet, rng: &mut Rng) -> Self {
        let critics: Vec<_> = (0..cfg.ensemble)
            .map(|_| {
                Net::new_with_act(
                    rng,
                    &[base.obs_dim + base.act_dim, 32, 32, 1],
                    Activation::ReLU,
                )
            })
            .collect();
        let mut actor =
            VelocityNet::new(rng, base.obs_dim, base.act_dim, base.net.layers[0].out_dim);
        actor.net.copy_params_from(&base.net);
        Self {
            anchor: actor.clone(),
            ema: actor.clone(),
            actor,
            targets: critics.clone(),
            critics,
            critic_t: 0,
            actor_t: 0,
        }
    }

    fn restart(&mut self, good: &VelocityNet) {
        // Reset the Adam clock together with both moments.
        self.actor = good.clone();
        for l in &mut self.actor.net.layers {
            l.mw.fill(0.);
            l.mb.fill(0.);
            l.vw.fill(0.);
            l.vb.fill(0.);
        }
        self.actor_t = 0;
        self.ema = self.actor.clone();
    }

    fn update(
        &mut self,
        cfg: &Config,
        batch: &ReplayBatch,
        rng: &mut Rng,
        kq: f32,
        scale: f32,
    ) -> f32 {
        let (od, ad, b) = (self.actor.obs_dim, self.actor.act_dim, batch.rew.len());
        let next = decode(&self.ema, &batch.next_obs, b, cfg, rng, scale);
        let next_sa = concat_obs_act(&batch.next_obs, &next, b, od, ad);
        let mut y = vec![0.; b];
        for q in &self.targets {
            for (v, t) in y.iter_mut().zip(q.forward_eval(&next_sa, b)) {
                *v += t;
            }
        }
        for (i, v) in y.iter_mut().enumerate() {
            *v = cfg.reward_scale * batch.rew[i]
                + 0.99 * (1. - batch.done[i]) * *v / cfg.ensemble as f32;
            if cfg.success_metric {
                *v = v.clamp(0., cfg.reward_scale);
            }
        }
        let sa = concat_obs_act(&batch.obs, &batch.act, b, od, ad);
        self.critic_t += 1;
        for (q, target) in self.critics.iter_mut().zip(&mut self.targets) {
            let (mut out, cache) = q.forward(&sa, b);
            for (v, t) in out.iter_mut().zip(&y) {
                *v = 2. * (*v - t) / (b * cfg.ensemble) as f32;
            }
            q.zero_grad();
            q.backward_parameters(&cache, b, &out);
            q.adam_step(0.001, self.critic_t as f32);
            target.polyak_from(q, 0.05);
        }

        // Draw one interpolation time per transition. Critic actions and replay
        // actions are both in normalized coordinates.
        let times: Vec<_> = (0..b).map(|_| rng.next_f32()).collect();
        let mut x = Vec::with_capacity(b * ad);
        let mut u = Vec::with_capacity(b * ad);
        for (i, &a) in batch.act.iter().enumerate() {
            let eps = rng.normal();
            u.push(a - eps);
            x.push(eps + times[i / ad] * (a - eps));
        }
        let (v, cache) = self.actor.forward(&x, &times, &batch.obs, b);
        let (reference, _) = self.anchor.forward(&x, &times, &batch.obs, b);
        let (endpoint, jac): (Vec<_>, Vec<_>) = v
            .iter()
            .enumerate()
            .map(|(i, &val)| {
                crate::qf3::proposal(batch.act[i], val - u[i], times[i / ad], cfg.alpha)
            })
            .unzip();
        let query = concat_obs_act(&batch.obs, &endpoint, b, od, ad);
        let dq = pessimistic_gradient(&mut self.critics, &query, b, od, ad);
        let grad: Vec<_> = (0..v.len())
            .map(|i| {
                // Sum the anchor over coordinates, average over transitions only.
                (2. * cfg.anchor_weight * (v[i] - reference[i]) - kq * jac[i] * dq[i]) / b as f32
            })
            .collect();
        assert!(
            grad.iter().all(|g| g.is_finite()),
            "nonfinite VRPI gradient"
        );
        self.actor.net.zero_grad();
        self.actor.net.backward_parameters(&cache, b, &grad);
        self.actor_t += 1;
        self.actor.net.adam_step(cfg.lr, self.actor_t as f32);
        self.ema.net.polyak_from(&self.actor.net, 0.05);
        jac.iter().filter(|j| **j > 0.).count() as f32 / jac.len() as f32
    }
}

// Select a critic per transition, then differentiate only its selected rows.
fn pessimistic_gradient(
    critics: &mut [Net],
    sa: &[f32],
    b: usize,
    od: usize,
    ad: usize,
) -> Vec<f32> {
    let mut best = vec![f32::INFINITY; b];
    let mut owner = vec![0; b];
    let mut caches = Vec::new();
    for (k, q) in critics.iter().enumerate() {
        let (values, cache) = q.forward(sa, b);
        for (i, value) in values.into_iter().enumerate() {
            assert!(value.is_finite(), "nonfinite VRPI critic");
            if value < best[i] {
                best[i] = value;
                owner[i] = k;
            }
        }
        caches.push(cache);
    }
    let mut result = vec![0.; b * ad];
    for (k, (q, cache)) in critics.iter_mut().zip(caches).enumerate() {
        // Rows are independent. Backpropagate only the winning rows of each critic.
        let rows: Vec<_> = owner
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (j == k).then_some(i))
            .collect();
        if rows.is_empty() {
            continue;
        }
        let mut selected = cache;
        for layer in &mut selected {
            let width = layer.len() / b;
            for (dst, &src) in rows.iter().enumerate() {
                layer.copy_within(src * width..(src + 1) * width, dst * width);
            }
            layer.truncate(rows.len() * width);
        }
        let g = q.backward_input(&selected, rows.len(), &vec![1.; rows.len()]);
        for (&i, row) in rows.iter().zip(g.chunks_exact(od + ad)) {
            result[i * ad..(i + 1) * ad].copy_from_slice(&row[od..]);
        }
    }
    result
}

fn decode(
    flow: &VelocityNet,
    obs: &[f32],
    b: usize,
    cfg: &Config,
    rng: &mut Rng,
    scale: f32,
) -> Vec<f32> {
    let mut actions = flow.decode(obs, b, cfg.integration_steps, rng, scale);
    for a in &mut actions {
        *a = a.clamp(-1., 1.);
    }
    actions
}

pub struct Deployment {
    pub flow: VelocityNet,
    pub noise_scale: f32,
    pub accepts: usize,
    pub restarts: usize,
}

pub fn evaluate(
    cfg: &Config,
    env: &mut dyn Env,
    flow: &VelocityNet,
    scale: f32,
    episodes: usize,
) -> f32 {
    let bound = env.act_bound();
    let mut scores = Stats::default();
    for i in 0..episodes {
        let mut rng = Rng::new(900_000 + i as u64);
        let mut obs = env.reset(&mut rng);
        let mut ret = 0.;
        loop {
            let mut a = decode(flow, &obs, 1, cfg, &mut rng, scale);
            for (x, s) in a.iter_mut().zip(&bound) {
                *x *= s;
            }
            let (next, r, term, trunc) = env.step_ex(&a);
            ret += r;
            if term || trunc {
                break;
            }
            obs = next;
        }
        scores.add(ret);
    }
    scores.mean
}

// A frozen collector owns entire episodes, so no midpoint attribution is needed.
pub fn train(cfg: &Config, env: &mut dyn Env, base: &VelocityNet) -> Deployment {
    let (od, ad) = (env.obs_dim(), env.act_dim());
    assert_eq!((od, ad), (base.obs_dim, base.act_dim));
    assert!(
        cfg.steps > 0
            && cfg.integration_steps > 0
            && cfg.batch > 0
            && cfg.ensemble > 0
            && cfg.window >= 2
    );
    assert!(cfg.alpha > 0. && cfg.lr > 0. && cfg.anchor_weight >= 0. && cfg.reward_scale > 0.);
    assert!(matches!(cfg.initial_scale, 0. | 1.));
    let mut rng = Rng::new(cfg.seed ^ 0x56525049);
    let mut learner = Learner::new(cfg, base, &mut rng);
    let mut deployed = Deployment {
        flow: base.clone(),
        noise_scale: cfg.initial_scale,
        accepts: 0,
        restarts: 0,
    };
    let mut replay = ReplayBuffer::new(cfg.steps.min(100000), od, ad);
    let mut collector = base.clone();
    let mut gate = None;
    let (mut normal, mut alternate, mut window) =
        (Stats::default(), Stats::default(), Stats::default());
    let mut ep = 0;
    let bound = env.act_bound();
    let mut obs = env.reset(&mut rng);
    let mut ret = 0.;
    let mut active = Stats::default();
    for step in 1..=cfg.steps {
        let test_alternate = gate.is_none() && ep % 4 == 3;
        let scale = if test_alternate {
            1. - cfg.initial_scale
        } else {
            deployed.noise_scale
        };
        let a = decode(&collector, &obs, 1, cfg, &mut rng, scale);
        let physical: Vec<_> = a.iter().zip(&bound).map(|(x, s)| x * s).collect();
        let (next, r, term, trunc) = env.step_ex(&physical);
        replay.push(&obs, &a, r, &next, term);
        if step % 2 == 0 && replay.len() >= cfg.batch {
            let batch = replay.sample(cfg.batch, &mut rng);
            let kq = gate.as_ref().map_or(0., |g: &Gate| g.kq);
            active.add(learner.update(cfg, &batch, &mut rng, kq, deployed.noise_scale));
        }
        obs = next;
        ret += r;
        if !(term || trunc) {
            continue;
        }
        ep += 1;
        if cfg.success_metric {
            assert!((0.0..=1.).contains(&ret));
        }
        if let Some(g) = &mut gate {
            window.add(ret);
            if window.n == cfg.window {
                let decision = g.check(window, cfg.success_metric);
                match decision {
                    Decision::Accept(move_anchor) => {
                        deployed.flow = collector.clone();
                        deployed.accepts += 1;
                        if move_anchor {
                            learner.anchor = collector.clone();
                        }
                    }
                    Decision::Restart => {
                        deployed.restarts += 1;
                        learner.restart(&deployed.flow);
                    }
                    _ => {}
                }
                println!("vrpi step {step} ep_return {:.3} decision {decision:?} reference {:.3} kq {:.3} in_clip {:.4}",window.mean,g.deployed.mean,g.kq,active.mean);
                collector = learner.actor.clone();
                window = Stats::default();
                active = Stats::default();
            }
        } else {
            if test_alternate {
                alternate.add(ret);
            } else {
                normal.add(ret);
            }
            let end = step >= cfg.steps / 5 || alternate.n >= 8;
            let z = if alternate.n >= 3 {
                alternate.z(normal, cfg.success_metric)
            } else {
                0.
            };
            if normal.n >= 3 && (end || z.abs() >= 2.) {
                let switch = cfg.allow_decoder_switch && (z >= 2. || (end && z >= 0.5));
                if switch {
                    deployed.noise_scale = 1. - cfg.initial_scale;
                }
                let reference = if switch { alternate } else { normal };
                gate = Some(Gate::new(reference));
                println!(
                    "vrpi step {step} ep_return {:.3} decoder {} z {z:.3}",
                    reference.mean, deployed.noise_scale
                );
                active = Stats::default();
            }
        }
        obs = env.reset(&mut rng);
        ret = 0.;
    }
    deployed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(mean: f32) -> Stats {
        Stats {
            mean,
            var: 10.,
            n: 10,
        }
    }

    #[test]
    fn deployment_shrinks_winning_mean_and_requires_stronger_success_for_anchor() {
        let mut gate = Gate::new(scores(0.2));
        assert_eq!(gate.check(scores(0.4), true), Decision::Accept(false));
        assert_eq!(gate.deployed.mean, 0.25);
        assert_eq!(gate.kq, 0.75);
        assert_eq!(gate.check(scores(0.9), true), Decision::Accept(true));
        assert_eq!(gate.kq, 1.);
    }

    #[test]
    fn degradation_accumulates_and_restarts_recalibrate() {
        let mut gate = Gate::new(scores(0.));
        for _ in 0..5 {
            assert_eq!(gate.check(scores(-1.2), false), Decision::Hold);
            assert_eq!(gate.check(scores(-1.2), false), Decision::Hold);
            assert_eq!(gate.check(scores(-1.2), false), Decision::Restart);
            assert_eq!(gate.check(scores(0.), false), Decision::Recalibrate);
            assert_eq!(gate.cusum, 0.);
        }
        assert_eq!(gate.kq, 0.05);
    }

    #[test]
    fn minimum_critic_is_chosen_per_row() {
        let mut a = Net::new(&mut Rng::new(1), &[3, 1]);
        a.layers[0].w.copy_from_slice(&[0., 2., 3.]);
        let mut b = a.clone();
        b.layers[0].w.copy_from_slice(&[0., -1., 4.]);
        let grad = pessimistic_gradient(&mut [a, b], &[0., 1., 0., 0., -1., 0.], 2, 1, 2);
        assert_eq!(grad, [-1., 4., 2., 3.]);
    }

    #[test]
    fn compacted_hidden_rows_preserve_relu_gradients() {
        // Q0 = x + |y|, Q1 = -x + |y|. Each wins two disjoint rows
        // with different active hidden units.
        let mut a = Net::new_with_act(&mut Rng::new(1), &[3, 4, 1], Activation::ReLU);
        a.layers[0]
            .w
            .copy_from_slice(&[0., 1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1.]);
        a.layers[1].w.copy_from_slice(&[1., -1., 1., 1.]);
        let mut b = a.clone();
        b.layers[1].w.copy_from_slice(&[-1., 1., 1., 1.]);
        let sa = [0., 1., 1., 0., -1., -1., 0., 1., -1., 0., -1., 1.];
        let grad = pessimistic_gradient(&mut [a, b], &sa, 4, 1, 2);
        assert_eq!(grad, [-1., 1., 1., -1., -1., -1., 1., 1.]);
    }

    #[test]
    fn clipped_actor_uses_summed_anchor_only() {
        let cfg = Config {
            batch: 1,
            ensemble: 2,
            alpha: 1e-10,
            ..Default::default()
        };
        let mut rng = Rng::new(123);
        let flow = VelocityNet::new(&mut rng, 1, 2, 8);
        let mut learner = Learner::new(&cfg, &flow, &mut rng);
        learner
            .actor
            .net
            .layers
            .last_mut()
            .unwrap()
            .b
            .copy_from_slice(&[1., -2.]);
        let b = ReplayBatch {
            obs: vec![0.],
            next_obs: vec![0.],
            act: vec![0., 0.],
            sa: vec![0., 0., 0.],
            rew: vec![0.],
            done: vec![1.],
        };
        assert_eq!(learner.update(&cfg, &b, &mut rng, 1., 1.), 0.);
        let moment = &learner.actor.net.layers.last().unwrap().mb;
        assert!((moment[0] - 0.2 * cfg.anchor_weight).abs() < 1e-6);
        assert!((moment[1] + 0.4 * cfg.anchor_weight).abs() < 1e-6);
        learner.restart(&flow);
        assert_eq!(learner.actor_t, 0);
        assert_eq!(learner.actor.net.layers.last().unwrap().mb, [0., 0.]);
        assert_eq!(learner.critic_t, 1);
    }
}
