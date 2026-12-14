// Deterministic RNG plus analytic Pendulum environment. Std-only, no dependencies.
// State is [theta, omega]. Theta 0 is upright. Theta wraps to [-pi, pi].

#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        let state = z ^ (z >> 31);
        Rng {
            state: if state == 0 {
                0x9E3779B97F4A7C15
            } else {
                state
            },
        }
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 16_777_216.0
    }
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-12);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

pub struct Pendulum {
    pub theta: f32,
    pub omega: f32,
    pub t: u32,
    pub max_steps: u32,
}

pub const DT: f32 = 0.05;
pub const G: f32 = 10.0;
pub const MASS: f32 = 1.0;
pub const LENGTH: f32 = 1.0;
pub const MAX_TORQUE: f32 = 2.0;

impl Pendulum {
    pub fn new(max_steps: u32) -> Self {
        Pendulum {
            theta: 0.0,
            omega: 0.0,
            t: 0,
            max_steps,
        }
    }
    pub fn observe(&self) -> [f32; 3] {
        [self.theta.cos(), self.theta.sin(), self.omega / 8.0]
    }
    pub fn reset(&mut self, rng: &mut Rng) -> [f32; 3] {
        self.theta = rng.uniform(-std::f32::consts::PI, std::f32::consts::PI);
        self.omega = rng.uniform(-1.0, 1.0);
        self.t = 0;
        self.observe()
    }
    pub fn step(&mut self, action: f32) -> ([f32; 3], f32, bool) {
        let u = action.clamp(-MAX_TORQUE, MAX_TORQUE);
        let new_omega = self.omega
            + (3.0 * G / (2.0 * LENGTH) * self.theta.sin() + 3.0 / (MASS * LENGTH * LENGTH) * u)
                * DT;
        self.omega = new_omega.clamp(-8.0, 8.0);
        self.theta += self.omega * DT;
        self.theta = (self.theta + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI)
            - std::f32::consts::PI;
        self.t += 1;
        let cost = self.theta * self.theta + 0.1 * self.omega * self.omega + 0.001 * u * u;
        let done = self.t >= self.max_steps;
        (self.observe(), -cost * 0.1, done)
    }
}

pub trait Env: Send {
    fn obs_dim(&self) -> usize;
    fn act_dim(&self) -> usize;
    fn act_bound(&self) -> Vec<f32>;
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32>;
    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool);
    /// Extended step returning `(obs, reward, terminated, truncated)`.
    /// Default treats `done` from `step` as `terminated`.
    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let (obs, rew, done) = self.step(action);
        (obs, rew, done, false)
    }
}

impl Env for Pendulum {
    fn obs_dim(&self) -> usize {
        3
    }
    fn act_dim(&self) -> usize {
        1
    }
    fn act_bound(&self) -> Vec<f32> {
        vec![MAX_TORQUE]
    }
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.reset(rng).to_vec()
    }
    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
        let (obs, reward, done) = Pendulum::step(self, action[0]);
        (obs.to_vec(), reward, done)
    }
    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let (obs, reward, truncated) = Pendulum::step(self, action[0]);
        (obs.to_vec(), reward, false, truncated)
    }
}
/// Analytic CartPole-v1 environment (discrete 2-action control for DQN).
/// State: `[x, x_dot, theta, theta_dot]`. Action: `0` (push left) or `1` (push right).
pub struct CartPole {
    pub state: [f32; 4],
    pub t: u32,
    pub max_steps: u32,
}

impl CartPole {
    pub fn new(max_steps: u32) -> Self {
        CartPole {
            state: [0.0; 4],
            t: 0,
            max_steps,
        }
    }
    pub fn reset(&mut self, rng: &mut Rng) -> [f32; 4] {
        for s in self.state.iter_mut() {
            *s = rng.uniform(-0.05, 0.05);
        }
        self.t = 0;
        self.state
    }
    pub fn step_discrete(&mut self, action: usize) -> ([f32; 4], f32, bool, bool) {
        let gravity = 9.8f32;
        let masscart = 1.0f32;
        let masspole = 0.1f32;
        let total_mass = masscart + masspole;
        let length = 0.5f32;
        let polemass_length = masspole * length;
        let force_mag = 10.0f32;
        let tau = 0.02f32;

        let [mut x, mut x_dot, mut theta, mut theta_dot] = self.state;
        let force = if action == 1 { force_mag } else { -force_mag };
        let costheta = theta.cos();
        let sintheta = theta.sin();
        let temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass;
        let thetaacc = (gravity * sintheta - costheta * temp)
            / (length * (4.0 / 3.0 - masspole * costheta * costheta / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;

        x += tau * x_dot;
        x_dot += tau * xacc;
        theta += tau * theta_dot;
        theta_dot += tau * thetaacc;
        self.state = [x, x_dot, theta, theta_dot];
        self.t += 1;

        let theta_threshold = 12.0 * std::f32::consts::PI / 180.0;
        let x_threshold = 2.4f32;
        let terminated = x.abs() > x_threshold || theta.abs() > theta_threshold;
        let truncated = !terminated && self.t >= self.max_steps;
        (self.state, 1.0, terminated, truncated)
    }
}

impl Env for CartPole {
    fn obs_dim(&self) -> usize {
        4
    }
    fn act_dim(&self) -> usize {
        2
    }
    fn act_bound(&self) -> Vec<f32> {
        vec![1.0, 1.0]
    }
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.reset(rng).to_vec()
    }
    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
        let (obs, rew, term, trunc) = self.step_ex(action);
        (obs, rew, term || trunc)
    }
    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let a = if action[0] >= 0.5 { 1 } else { 0 };
        let (obs, rew, term, trunc) = self.step_discrete(a);
        (obs.to_vec(), rew, term, trunc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upright_stays_upright_without_torque() {
        let mut e = Pendulum::new(200);
        e.theta = 0.0;
        e.omega = 0.0;
        let (obs, reward, done) = e.step(0.0);
        assert!((obs[0] - 1.0).abs() < 1e-6);
        assert!(obs[1].abs() < 1e-6);
        assert!(reward == 0.0);
        assert!(!done);
    }

    #[test]
    fn upright_is_unstable() {
        let mut e = Pendulum::new(200);
        e.theta = 0.1;
        e.omega = 0.0;
        let (_, _, _) = e.step(0.0);
        assert!(e.omega > 0.0);
    }

    #[test]
    fn torque_clamps_and_done_fires() {
        let mut e = Pendulum::new(2);
        e.theta = 0.0;
        e.omega = 0.0;
        let _ = e.step(100.0);
        assert!(e.omega > 0.0);
        let (_, _, done) = e.step(0.0);
        assert!(done);
    }

    #[test]
    fn rng_does_not_repeat_within_a_replay_batch() {
        for seed in [1, 2, 3] {
            let mut rng = Rng::new(seed);
            let mut seen = std::collections::HashSet::new();
            for draw in 0..128 {
                assert!(seen.insert(rng.next_u64()), "seed {seed}, draw {draw}");
            }
        }
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        assert!(a.next_u64() == b.next_u64());
        assert!(a.uniform(0.0, 1.0) == b.uniform(0.0, 1.0));
        let first = a.next_u64();
        assert!(first != a.next_u64());
    }
}

#[test]
fn gaussian_moments_and_lag_one_are_stable() {
    let mut rng = Rng::new(739);
    let mut prev = 0.;
    let (mut sum, mut squares, mut lag) = (0., 0., 0.);
    for _ in 0..65536 {
        let x = f64::from(rng.normal());
        sum += x;
        squares += x * x;
        lag += prev * x;
        prev = x;
    }
    assert!((sum / 65536.).abs() < 0.02);
    assert!((squares / 65536. - 1.).abs() < 0.03);
    assert!((lag / 65536.).abs() < 0.02);
}
