//! Minimal conditional bandit references. Each update consumes helper APIs only.
//! Two planned actions, first executed. Context c in {-1,1}, reward -(a-c)^2.
pub mod diffusion;
pub mod flow;
use gen_control::slice_execution_horizon;
use gen_core::*;
pub use gen_data as data;
pub use gen_distill as distill;
pub use gen_eval as evaluation;
use gen_guidance::{freeze_policy, sample_from_noise};
use gen_objectives::*;
use gen_samplers::*;

#[derive(Clone, Copy, Debug)]
pub enum Algorithm {
    DiffusionPolicy,
    FlowBc,
    Dppo,
    Fpo,
    Fql,
    Dsrl,
}
pub const ALL: [Algorithm; 6] = [
    Algorithm::DiffusionPolicy,
    Algorithm::FlowBc,
    Algorithm::Dppo,
    Algorithm::Fpo,
    Algorithm::Fql,
    Algorithm::Dsrl,
];
#[derive(Default, Clone, Copy, Debug)]
pub struct Model {
    pub actor: f32,
    pub teacher: f32,
    pub critic: [f32; 3],
}
fn reward(c: f32, a: f32) -> f32 {
    -(a - c).powi(2)
}
fn flow_action(w: f32, c: f32, z: f32, end: f32) -> Result<f32> {
    let mut x = [z];
    let cfg = SamplingConfig {
        end,
        ..SamplingConfig::unit(Method::Euler, 4)
    };
    solve_ode(
        &mut |v: &[f32], t, out: &mut [f32]| {
            out[0] = (w * c - v[0]) / (1. - t);
            Ok(())
        },
        &mut x,
        cfg,
        &mut Scratch::default(),
    )?;
    Ok(x[0])
}
/// Loss and derivative for a flow with constant conditional endpoint w*c.
fn matching(w: f32, c: f32, target: f32, z: f32, t: f32) -> Result<(f32, f32)> {
    let p = linear(t);
    let mut x = [0.];
    let mut v = [0.];
    let mut g = [0.];
    interpolate_path(p, &[target], &[z], &mut x)?;
    compute_target_velocity(p, &[target], &[z], &mut v)?;
    let loss = flow_matching_loss(&[(w * c - x[0]) / p.b], &v, &[true], p.b * p.b, &mut g)?;
    Ok((loss, g[0] * c / p.b))
}
/// Predict the conditional clean endpoint via an epsilon parameterization.
fn diffusion(w: f32, c: f32, r: &mut Rng) -> Result<f32> {
    let mut x = [r.normal(), r.normal()];
    for (a, b) in [(0.05, 0.5), (0.5, 0.9), (0.9, 1.)] {
        let a: f32 = a;
        let eps = x.map(|v| (v - a.sqrt() * w * c) / (1. - a).sqrt());
        ddpm_step(&mut x, &eps, a, b, &[r.normal(), r.normal()])?
    }
    Ok(slice_execution_horizon(&x, &[true, true], 1)?[0])
}
/// Stochastic denoising policy with fixed variance at both reverse steps.
struct Chain {
    w: f32,
    c: f32,
}
impl StochasticTransition for Chain {
    fn transition_stats(&self, x: &[f32], _: f32, mean: &mut [f32], std: &mut [f32]) -> Result<()> {
        same(1, &[x.len(), mean.len(), std.len()])?;
        mean[0] = 0.5 * (x[0] + self.w * self.c);
        std[0] = 0.3;
        Ok(())
    }
}
impl Chain {
    fn rollout(&self, r: &mut Rng) -> Result<[f32; 3]> {
        let mut path = [r.normal(), 0., 0.];
        for i in 0..2 {
            let (mut m, mut s) = ([0.], [0.]);
            self.transition_stats(&[path[i]], i as f32, &mut m, &mut s)?;
            gaussian_step(
                GaussianTransition { mean: &m, std: &s },
                &[r.normal()],
                &mut path[i + 1..i + 2],
            )?
        }
        Ok(path)
    }
    fn density(&self, path: &[f32; 3]) -> Result<(PathLogProb, [f32; 2])> {
        let mut logs = [TransitionLogProb(0.); 2];
        let mut score = [0.; 2];
        for i in 0..2 {
            let (mut m, mut s) = ([0.], [0.]);
            self.transition_stats(&[path[i]], i as f32, &mut m, &mut s)?;
            logs[i] =
                transition_log_prob(&[path[i + 1]], GaussianTransition { mean: &m, std: &s })?;
            score[i] = 0.5 * self.c * (path[i + 1] - m[0]) / s[0].powi(2)
        }
        let init = transition_log_prob(
            &path[..1],
            GaussianTransition {
                mean: &[0.],
                std: &[1.],
            },
        )?;
        Ok((path_log_prob(init.0, &logs)?, score))
    }
}
/// Sampling-only generator. RL sees only its fixed input and output contract.
struct BlackBox;
impl GenerativePolicy for BlackBox {
    type Condition = f32;
    type Config = ();
    fn sample_from_noise(&self, c: &f32, shape: Shape, z: &[f32], _: &()) -> Result<SampleOutput> {
        shape.validate(z)?;
        let start = std::time::Instant::now();
        let mut actions = z.to_vec();
        ddim_step(
            &mut actions,
            &vec![0.; z.len()],
            0.8,
            1.,
            0.,
            &vec![0.; z.len()],
        )?;
        for v in &mut actions {
            *v = (*v + 0.1 * c).tanh()
        }
        Ok(SampleOutput {
            actions,
            shape,
            trace: None,
            diagnostics: SamplingDiagnostics {
                nfe: 1,
                elapsed: start.elapsed(),
                ..Default::default()
            },
        })
    }
}
fn steer(c: f32, z: f32) -> Result<f32> {
    Ok(sample_from_noise(&freeze_policy(&BlackBox), &c, Shape(1, 1, 1), &[z], &())?.actions[0])
}
impl Model {
    pub fn act(self, algo: Algorithm, c: f32, r: &mut Rng) -> Result<f32> {
        use Algorithm::*;
        let w = self.actor;
        match algo {
            DiffusionPolicy => diffusion(w, c, r),
            FlowBc => flow_action(w, c, r.normal(), 1.),
            Dppo => Ok(Chain { w, c }.rollout(r)?[2]),
            Fpo => flow_action(w, c, r.normal(), 0.8),
            Fql => Ok(w * c),
            Dsrl => steer(c, w * c + 0.3 * r.normal()),
        }
    }
    pub fn evaluate(self, algo: Algorithm, seed: u64) -> Result<f64> {
        let mut r = Rng::new(seed);
        let mut sum = 0.;
        for i in 0..512 {
            let c = if i % 2 == 0 { 1. } else { -1. };
            sum += reward(c, self.act(algo, c, &mut r)?) as f64
        }
        Ok(sum / 512.)
    }
    pub fn update(&mut self, algo: Algorithm, c: f32, r: &mut Rng) -> Result<()> {
        use Algorithm::*;
        let w = self.actor;
        let z = r.normal();
        let t = 0.05 + 0.9 * r.uniform();
        match algo {
            DiffusionPolicy => {
                let p = Path {
                    a: t.sqrt(),
                    b: (1. - t).sqrt(),
                    da: 0.,
                    db: 0.,
                };
                let mut x = [0.];
                add_noise(p, &[c], &[z], &mut x)?;
                let eps = (x[0] - p.a * w * c) / p.b;
                let mut g = [0.];
                diffusion_loss(&[eps], &[z], &[true], 1. / compute_snr(p), &mut g)?;
                self.actor += 0.025 * g[0] * p.a * c / p.b
            }
            FlowBc => self.actor -= 0.025 * matching(w, c, c, z, t)?.1,
            Dppo => {
                let old = Chain { w, c };
                let path = old.rollout(r)?;
                let (before, _) = old.density(&path)?;
                let mut adv = [0.; 2];
                compute_denoising_advantage(reward(c, path[2]), 0.9, &mut adv)?;
                for _ in 0..2 {
                    let (after, score) = Chain { w: self.actor, c }.density(&path)?;
                    let ratio = compute_importance_ratio(after, before)?.0;
                    for (i, a) in adv.iter().enumerate() {
                        self.actor -=
                            0.002 * ppo_clip_loss(ratio, *a as f64, 0.2)?.1 as f32 * score[i]
                    }
                }
            }
            Fpo => {
                let a = self.act(algo, c, r)?;
                let advantage = reward(c, a) - reward(c, 0.8 * w * c);
                let old = matching(w, c, a, z, t)?.0;
                for _ in 0..2 {
                    let (new, grad) = matching(self.actor, c, a, z, t)?;
                    let surrogate = compute_flow_surrogate_ratio(new as f64, old as f64)?;
                    let dl = ppo_clip_loss(surrogate.0, advantage as f64, 0.2)?.1;
                    self.actor += 0.01 * dl as f32 * grad
                }
            }
            Fql => {
                // Terminal Bellman target on offline transitions with a quadratic feature critic.
                let a = 1.5 * (2. * r.uniform() - 1.);
                let features = [1., a * c, a * a];
                let q = self
                    .critic
                    .iter()
                    .zip(features)
                    .map(|(u, v)| u * v)
                    .sum::<f32>();
                for (k, f) in self.critic.iter_mut().zip(features) {
                    *k -= 0.03 * (q - reward(c, a)) * f
                }
                self.teacher -= 0.025 * matching(self.teacher, c, 0.7 * c, z, t)?.1;
                let target = flow_action(self.teacher, c, z, 1.)?;
                let mut g = [0.];
                let mut dq = [0.];
                distillation_loss(&[w * c], &[target], &[true], 0.25, &mut g)?;
                let [b, u, v] = self.critic;
                compute_q_guidance(&[w * c], &mut dq, |x, d| {
                    d[0] = u * c + 2. * v * x[0];
                    b + u * c * x[0] + v * x[0] * x[0]
                })?;
                self.actor += 0.01 * (dq[0] - g[0]) * c
            }
            Dsrl => {
                // REINFORCE on latent Gaussian. No generator derivatives.
                let latent = w * c + 0.3 * z;
                let a = steer(c, latent)?;
                let adv = reward(c, a) - reward(c, steer(c, w * c)?);
                self.actor += 0.01 * adv * z * c / 0.3
            }
        }
        check(self.actor.is_finite())
    }
}
