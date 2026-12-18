//! MuJoCo locomotion environments. All four tasks use a 1000-step time limit.
use crate::env::{Env, Rng};
use mujoco_rs::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy)]
enum Task {
    Hopper,
    Walker2d,
    HalfCheetah,
    Ant,
}

struct Simulation {
    data: MjData<Arc<MjModel>>,
    task: Task,
    t: u32,
}

impl Simulation {
    fn observe_into(&self, out: &mut [f32]) {
        let skip = if matches!(self.task, Task::Ant) { 2 } else { 1 };
        let clip = matches!(self.task, Task::Hopper | Task::Walker2d);
        let qpos = &self.data.qpos()[skip..];
        let qvel = self.data.qvel();
        let n_pos = qpos.len();
        if clip {
            for (dst, &v) in out[..n_pos].iter_mut().zip(qpos) {
                *dst = (v as f32).clamp(-10., 10.);
            }
            for (dst, &v) in out[n_pos..].iter_mut().zip(qvel) {
                *dst = (v as f32).clamp(-10., 10.);
            }
        } else {
            for (dst, &v) in out[..n_pos].iter_mut().zip(qpos) {
                *dst = v as f32;
            }
            for (dst, &v) in out[n_pos..].iter_mut().zip(qvel) {
                *dst = v as f32;
            }
        }
    }
    fn healthy(&self) -> bool {
        let q = self.data.qpos();
        match self.task {
            Task::Hopper => q[1] > 0.7 && q[2].abs() < 0.2,
            Task::Walker2d => q[1] > 0.8 && q[1] < 2. && q[2].abs() < 1.,
            Task::HalfCheetah => true,
            Task::Ant => {
                q[2] > 0.2 && q[2] < 1. && q.iter().chain(self.data.qvel()).all(|v| v.is_finite())
            }
        }
    }
    fn reset_into(&mut self, rng: &mut Rng, out: &mut [f32]) {
        self.data.reset();
        let gaussian = matches!(self.task, Task::HalfCheetah | Task::Ant);
        let radius = if gaussian { 0.1 } else { 0.005 };
        for q in self.data.qpos_mut().iter_mut() {
            *q += rng.uniform(-radius, radius) as f64;
        }
        for v in self.data.qvel_mut().iter_mut() {
            *v += if gaussian {
                rng.normal() * 0.1
            } else {
                rng.uniform(-radius, radius)
            } as f64;
        }
        self.t = 0;
        self.observe_into(out);
    }
    fn advance_into(&mut self, actions: &[f32], out: &mut [f32]) -> (f32, bool, bool) {
        let (frames, penalty) = match self.task {
            Task::Hopper | Task::Walker2d => (4, 0.001),
            Task::HalfCheetah => (5, 0.1),
            Task::Ant => (5, 0.5),
        };
        let x0 = self.data.qpos()[0];
        let control = self.data.ctrl_mut();
        assert_eq!(control.len(), actions.len());
        for (u, a) in control.iter_mut().zip(actions) {
            *u = a.clamp(-1., 1.) as f64;
        }
        let cost = control.iter().map(|u| u * u).sum::<f64>() * penalty;
        for _ in 0..frames {
            self.data.step();
        }
        self.t += 1;
        let dt = self.data.model().opt().timestep * frames as f64;
        let speed = (self.data.qpos()[0] - x0) / dt;
        let healthy = self.healthy();
        let reward = match self.task {
            Task::HalfCheetah => speed - cost,
            _ => speed + if healthy { 1. } else { 0. } - cost,
        };
        self.observe_into(out);
        (reward as f32, !healthy, healthy && self.t >= 1000)
    }
}

/// Load a MuJoCo XML once into a shared read-only `Arc<MjModel>` for vectorized rollouts.
pub fn load_shared_model(xml_path: &str) -> Result<Arc<MjModel>, String> {
    MjModel::from_xml(xml_path)
        .map(Arc::new)
        .map_err(|e| format!("load {xml_path}: {e}"))
}

// Keep distinct public environment types and constructors for existing callers.
macro_rules! environment {
    ($name:ident, $obs:literal, $act:literal) => {
        pub struct $name {
            sim: Simulation,
        }
        impl $name {
            pub fn new(xml_path: &str) -> Result<Self, String> {
                Ok(Self::from_shared(load_shared_model(xml_path)?))
            }
            /// Construct an environment sharing a read-only `Arc<MjModel>` (one model in L2/L3 cache).
            pub fn from_shared(model: Arc<MjModel>) -> Self {
                Self {
                    sim: Simulation {
                        data: MjData::new(model),
                        task: Task::$name,
                        t: 0,
                    },
                }
            }
        }
        impl Env for $name {
            fn obs_dim(&self) -> usize {
                $obs
            }
            fn act_dim(&self) -> usize {
                $act
            }
            fn act_bound(&self) -> Vec<f32> {
                vec![1.; $act]
            }
            fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
                let mut out = vec![0.0f32; $obs];
                self.sim.reset_into(rng, &mut out);
                out
            }
            fn reset_into(&mut self, rng: &mut Rng, out: &mut [f32]) {
                self.sim.reset_into(rng, out);
            }
            fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
                let (obs, r, term, trunc) = self.step_ex(action);
                (obs, r, term || trunc)
            }
            fn step_ex(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
                let mut out = vec![0.0f32; $obs];
                let (r, term, trunc) = self.sim.advance_into(action, &mut out);
                (out, r, term, trunc)
            }
            fn step_ex_into(&mut self, action: &[f32], out: &mut [f32]) -> (f32, bool, bool) {
                self.sim.advance_into(action, out)
            }
        }
    };
}
environment!(Hopper, 11, 3);
environment!(Walker2d, 17, 6);
environment!(HalfCheetah, 17, 6);
environment!(Ant, 27, 8);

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
