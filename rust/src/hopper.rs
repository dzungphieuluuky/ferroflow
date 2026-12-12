// Hopper environment via mujoco-rs. Enable with cargo feature `mujoco`.
// Observation (11): qpos[1..] concatenated with qvel, clipped to [-10, 10]. Gymnasium convention.
// Reward: forward velocity + healthy bonus - 0.001 * sum(action^2). Frame skip 4.

use crate::env::{Env, Rng};
use mujoco_rs::prelude::*;

pub struct Hopper {
    data: MjData<Box<MjModel>>,
    t: u32,
    max_steps: u32,
    frame_skip: usize,
}

impl Hopper {
    pub fn new(xml_path: &str) -> Result<Self, String> {
        let model =
            Box::new(MjModel::from_xml(xml_path).map_err(|e| format!("load {}: {}", xml_path, e))?);
        Ok(Hopper {
            data: MjData::new(model),
            t: 0,
            max_steps: 1000,
            frame_skip: 4,
        })
    }

    fn observe(&self) -> Vec<f32> {
        let mut obs = Vec::with_capacity(11);
        for v in self.data.qpos()[1..].iter().chain(self.data.qvel().iter()) {
            obs.push((*v as f32).clamp(-10.0, 10.0));
        }
        obs
    }

    fn healthy(&self) -> bool {
        let z = self.data.qpos()[1];
        let angle = self.data.qpos()[2].abs();
        z > 0.7 && 0.2 > angle
    }
}

impl Env for Hopper {
    fn obs_dim(&self) -> usize {
        11
    }
    fn act_dim(&self) -> usize {
        3
    }
    fn act_bound(&self) -> Vec<f32> {
        vec![1.0, 1.0, 1.0]
    }

    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.data.reset();
        let nq = self.data.qpos().len();
        let nv = self.data.qvel().len();
        let q0: Vec<f64> = self.data.qpos().to_vec();
        let v0: Vec<f64> = self.data.qvel().to_vec();
        for i in 0..nq {
            self.data.qpos_mut()[i] = q0[i] + rng.uniform(-0.005, 0.005) as f64;
        }
        for i in 0..nv {
            self.data.qvel_mut()[i] = v0[i] + rng.uniform(-0.005, 0.005) as f64;
        }
        self.t = 0;
        self.observe()
    }

    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
        let (obs, reward, terminated, truncated) = self.step_ex(action);
        (obs, reward, terminated || truncated)
    }

    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let x_before = self.data.qpos()[0];
        let ctrl: Vec<f64> = action.iter().map(|a| a.clamp(-1.0, 1.0) as f64).collect();
        self.data.ctrl_mut().copy_from_slice(&ctrl);
        for _ in 0..self.frame_skip {
            self.data.step();
        }
        let x_after = self.data.qpos()[0];
        let dt = self.data.model().opt().timestep * self.frame_skip as f64;
        let fwd = (x_after - x_before) / dt;
        let ctrl_cost: f64 = ctrl.iter().map(|u| u * u).sum::<f64>() * 0.001;
        let healthy = self.healthy();
        let reward = (fwd + if healthy { 1.0 } else { 0.0 } - ctrl_cost) as f32;
        self.t += 1;
        let terminated = !healthy;
        let truncated = healthy && self.t >= self.max_steps;
        (self.observe(), reward, terminated, truncated)
    }
}

/// HalfCheetah environment via mujoco-rs (17D obs, 6D action, frame skip 5).
pub struct HalfCheetah {
    data: MjData<Box<MjModel>>,
    t: u32,
    max_steps: u32,
    frame_skip: usize,
}

impl HalfCheetah {
    pub fn new(xml_path: &str) -> Result<Self, String> {
        let model =
            Box::new(MjModel::from_xml(xml_path).map_err(|e| format!("load {}: {}", xml_path, e))?);
        Ok(HalfCheetah {
            data: MjData::new(model),
            t: 0,
            max_steps: 1000,
            frame_skip: 5,
        })
    }

    fn observe(&self) -> Vec<f32> {
        let mut obs = Vec::with_capacity(17);
        for v in self.data.qpos()[1..].iter().chain(self.data.qvel().iter()) {
            obs.push(*v as f32);
        }
        obs
    }
}

impl Env for HalfCheetah {
    fn obs_dim(&self) -> usize {
        17
    }
    fn act_dim(&self) -> usize {
        6
    }
    fn act_bound(&self) -> Vec<f32> {
        vec![1.0; 6]
    }

    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.data.reset();
        let nq = self.data.qpos().len();
        let nv = self.data.qvel().len();
        let q0: Vec<f64> = self.data.qpos().to_vec();
        let v0: Vec<f64> = self.data.qvel().to_vec();
        for i in 0..nq {
            self.data.qpos_mut()[i] = q0[i] + rng.uniform(-0.1, 0.1) as f64;
        }
        for i in 0..nv {
            self.data.qvel_mut()[i] = v0[i] + (rng.normal() * 0.1) as f64;
        }
        self.t = 0;
        self.observe()
    }

    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
        let (obs, rew, term, trunc) = self.step_ex(action);
        (obs, rew, term || trunc)
    }

    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let x_before = self.data.qpos()[0];
        let ctrl: Vec<f64> = action.iter().map(|a| a.clamp(-1.0, 1.0) as f64).collect();
        self.data.ctrl_mut().copy_from_slice(&ctrl);
        for _ in 0..self.frame_skip {
            self.data.step();
        }
        let x_after = self.data.qpos()[0];
        let dt = self.data.model().opt().timestep * self.frame_skip as f64;
        let fwd = (x_after - x_before) / dt;
        let ctrl_cost: f64 = ctrl.iter().map(|u| u * u).sum::<f64>() * 0.1;
        let reward = (fwd - ctrl_cost) as f32;
        self.t += 1;
        let truncated = self.t >= self.max_steps;
        (self.observe(), reward, false, truncated)
    }
}

/// Walker2d environment via mujoco-rs (17D obs, 6D action, frame skip 4).
pub struct Walker2d {
    data: MjData<Box<MjModel>>,
    t: u32,
    max_steps: u32,
    frame_skip: usize,
}

impl Walker2d {
    pub fn new(xml_path: &str) -> Result<Self, String> {
        let model =
            Box::new(MjModel::from_xml(xml_path).map_err(|e| format!("load {}: {}", xml_path, e))?);
        Ok(Self {
            data: MjData::new(model),
            t: 0,
            max_steps: 1000,
            frame_skip: 4,
        })
    }
    fn observe(&self) -> Vec<f32> {
        self.data.qpos()[1..]
            .iter()
            .chain(self.data.qvel().iter())
            .map(|&v| (v as f32).clamp(-10.0, 10.0))
            .collect()
    }
    fn healthy(&self) -> bool {
        let z = self.data.qpos()[1];
        let ang = self.data.qpos()[2].abs();
        z > 0.8 && z < 2.0 && ang < 1.0
    }
}

impl Env for Walker2d {
    fn obs_dim(&self) -> usize {
        17
    }
    fn act_dim(&self) -> usize {
        6
    }
    fn act_bound(&self) -> Vec<f32> {
        vec![1.0; 6]
    }
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.data.reset();
        let (q0, v0) = (self.data.qpos().to_vec(), self.data.qvel().to_vec());
        for (i, &q) in q0.iter().enumerate() {
            self.data.qpos_mut()[i] = q + rng.uniform(-0.005, 0.005) as f64;
        }
        for (i, &v) in v0.iter().enumerate() {
            self.data.qvel_mut()[i] = v + rng.uniform(-0.005, 0.005) as f64;
        }
        self.t = 0;
        self.observe()
    }
    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
        let (o, r, term, trunc) = self.step_ex(action);
        (o, r, term || trunc)
    }
    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let x0 = self.data.qpos()[0];
        let ctrl: Vec<f64> = action.iter().map(|a| a.clamp(-1.0, 1.0) as f64).collect();
        self.data.ctrl_mut().copy_from_slice(&ctrl);
        for _ in 0..self.frame_skip {
            self.data.step();
        }
        let dt = self.data.model().opt().timestep * self.frame_skip as f64;
        let fwd = (self.data.qpos()[0] - x0) / dt;
        let cost = ctrl.iter().map(|u| u * u).sum::<f64>() * 0.001;
        let healthy = self.healthy();
        self.t += 1;
        (
            self.observe(),
            (fwd + if healthy { 1.0 } else { 0.0 } - cost) as f32,
            !healthy,
            healthy && self.t >= self.max_steps,
        )
    }
}

/// Ant environment via mujoco-rs (27D obs, 8D action, frame skip 5).
pub struct Ant {
    data: MjData<Box<MjModel>>,
    t: u32,
    max_steps: u32,
    frame_skip: usize,
}

impl Ant {
    pub fn new(xml_path: &str) -> Result<Self, String> {
        let model =
            Box::new(MjModel::from_xml(xml_path).map_err(|e| format!("load {}: {}", xml_path, e))?);
        Ok(Self {
            data: MjData::new(model),
            t: 0,
            max_steps: 1000,
            frame_skip: 5,
        })
    }
    fn observe(&self) -> Vec<f32> {
        self.data.qpos()[2..]
            .iter()
            .chain(self.data.qvel().iter())
            .map(|&v| v as f32)
            .collect()
    }
    fn healthy(&self) -> bool {
        let z = self.data.qpos()[2];
        z > 0.2
            && z < 1.0
            && self
                .data
                .qpos()
                .iter()
                .chain(self.data.qvel().iter())
                .all(|v| v.is_finite())
    }
}

impl Env for Ant {
    fn obs_dim(&self) -> usize {
        27
    }
    fn act_dim(&self) -> usize {
        8
    }
    fn act_bound(&self) -> Vec<f32> {
        vec![1.0; 8]
    }
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.data.reset();
        let (q0, v0) = (self.data.qpos().to_vec(), self.data.qvel().to_vec());
        for (i, &q) in q0.iter().enumerate() {
            self.data.qpos_mut()[i] = q + rng.uniform(-0.1, 0.1) as f64;
        }
        for (i, &v) in v0.iter().enumerate() {
            self.data.qvel_mut()[i] = v + (rng.normal() * 0.1) as f64;
        }
        self.t = 0;
        self.observe()
    }
    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
        let (o, r, term, trunc) = self.step_ex(action);
        (o, r, term || trunc)
    }
    fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
        let x0 = self.data.qpos()[0];
        let ctrl: Vec<f64> = action.iter().map(|a| a.clamp(-1.0, 1.0) as f64).collect();
        self.data.ctrl_mut().copy_from_slice(&ctrl);
        for _ in 0..self.frame_skip {
            self.data.step();
        }
        let dt = self.data.model().opt().timestep * self.frame_skip as f64;
        let fwd = (self.data.qpos()[0] - x0) / dt;
        let cost = ctrl.iter().map(|u| u * u).sum::<f64>() * 0.5;
        let healthy = self.healthy();
        self.t += 1;
        (
            self.observe(),
            (fwd + if healthy { 1.0 } else { 0.0 } - cost) as f32,
            !healthy,
            healthy && self.t >= self.max_steps,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hopper_reset_and_step_shapes() {
        let mut rng = Rng::new(1);
        let xml = format!("{}/assets/hopper.xml", env!("CARGO_MANIFEST_DIR"));
        let mut env = Hopper::new(&xml).expect("load hopper");
        let obs = env.reset(&mut rng);
        assert!(obs.len() == 11);
        for v in obs.iter() {
            assert!(v.is_finite());
        }
        let (next, reward, _) = env.step(&[0.0, 0.0, 0.0]);
        assert!(next.len() == 11);
        assert!(reward.is_finite());
    }

    #[test]
    fn halfcheetah_reset_and_step_shapes() {
        let mut rng = Rng::new(1);
        let xml = format!("{}/assets/half_cheetah.xml", env!("CARGO_MANIFEST_DIR"));
        let mut env = HalfCheetah::new(&xml).expect("load halfcheetah");
        let obs = env.reset(&mut rng);
        assert_eq!(obs.len(), 17);
        let (next, reward, term, _trunc) = env.step_ex(&[0.0; 6]);
        assert_eq!(next.len(), 17);
        assert!(reward.is_finite());
        assert!(!term);
    }

    #[test]
    fn mujoco_1000_step_deterministic_replay_parity() {
        let xml = format!("{}/assets/hopper.xml", env!("CARGO_MANIFEST_DIR"));
        let mut a = Hopper::new(&xml).expect("hopper a");
        let mut b = Hopper::new(&xml).expect("hopper b");
        let mut ra = Rng::new(77);
        let mut rb = Rng::new(77);
        assert_eq!(a.reset(&mut ra), b.reset(&mut rb));
        let mut act_rng = Rng::new(99);
        for _ in 0..1000 {
            let act = [
                act_rng.uniform(-1.0, 1.0),
                act_rng.uniform(-1.0, 1.0),
                act_rng.uniform(-1.0, 1.0),
            ];
            let (oa, wa, ta, tra) = a.step_ex(&act);
            let (ob, wb, tb, trb) = b.step_ex(&act);
            assert_eq!(ta, tb);
            assert_eq!(tra, trb);
            assert!((wa - wb).abs() <= 1e-8);
            for (x, y) in oa.iter().zip(ob.iter()) {
                assert!((x - y).abs() <= 1e-8);
            }
            if ta || tra {
                assert_eq!(a.reset(&mut ra), b.reset(&mut rb));
            }
        }
    }

    #[test]
    fn walker2d_and_ant_shapes() {
        let mut rng = Rng::new(1);
        let mut w = Walker2d::new(&format!(
            "{}/assets/walker2d.xml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        assert_eq!(w.reset(&mut rng).len(), 17);
        let (wo, wr, _, _) = w.step_ex(&[0.0; 6]);
        assert_eq!(wo.len(), 17);
        assert!(wr.is_finite());

        let mut a = Ant::new(&format!("{}/assets/ant.xml", env!("CARGO_MANIFEST_DIR"))).unwrap();
        assert_eq!(a.reset(&mut rng).len(), 27);
        let (ao, ar, _, _) = a.step_ex(&[0.0; 8]);
        assert_eq!(ao.len(), 27);
        assert!(ar.is_finite());
    }
}
