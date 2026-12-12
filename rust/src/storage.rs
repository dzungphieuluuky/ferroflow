//! Typed shape and preallocated SoA trajectory storage contract (`PE-04`).
//! Fixed-capacity buffers with checked shapes and zero-allocation in-place GAE.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RolloutShape {
    pub steps: usize,
    pub envs: usize,
    pub obs_dim: usize,
    pub act_dim: usize,
}

impl RolloutShape {
    pub fn new(steps: usize, envs: usize, obs_dim: usize, act_dim: usize) -> Result<Self, String> {
        if steps == 0 || envs == 0 || obs_dim == 0 || act_dim == 0 {
            return Err("rollout dimensions must be non-zero".to_string());
        }
        let _ = steps
            .checked_mul(envs)
            .and_then(|n| n.checked_mul(obs_dim.max(act_dim)))
            .ok_or_else(|| "rollout capacity overflow".to_string())?;
        Ok(Self {
            steps,
            envs,
            obs_dim,
            act_dim,
        })
    }

    #[inline]
    pub fn transitions(&self) -> usize {
        self.steps * self.envs
    }
}

/// Structure-of-Arrays (SoA) rollout buffer: step-major `[T, N, dim]`.
/// Allocated once at construction; `write_step` and `compute_gae` perform 0 heap allocations.
pub struct TrajectoryStorage {
    pub shape: RolloutShape,
    pub obs: Vec<f32>,
    pub act: Vec<f32>,
    pub logp: Vec<f32>,
    pub rew: Vec<f32>,
    pub done: Vec<f32>,
    pub val: Vec<f32>,
    pub adv: Vec<f32>,
    pub ret: Vec<f32>,
}

impl TrajectoryStorage {
    pub fn new(shape: RolloutShape) -> Self {
        let n = shape.transitions();
        Self {
            shape,
            obs: vec![0.0; n * shape.obs_dim],
            act: vec![0.0; n * shape.act_dim],
            logp: vec![0.0; n],
            rew: vec![0.0; n],
            done: vec![0.0; n],
            val: vec![0.0; n],
            adv: vec![0.0; n],
            ret: vec![0.0; n],
        }
    }

    pub fn bytes_allocated(&self) -> usize {
        (self.obs.len()
            + self.act.len()
            + self.logp.len()
            + self.rew.len()
            + self.done.len()
            + self.val.len()
            + self.adv.len()
            + self.ret.len())
            * std::mem::size_of::<f32>()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_step(
        &mut self,
        step: usize,
        obs: &[f32],
        act: &[f32],
        logp: &[f32],
        rew: &[f32],
        done: &[f32],
        val: &[f32],
    ) -> Result<(), String> {
        let s = self.shape;
        if step >= s.steps {
            return Err(format!("step {step} out of bounds {}", s.steps));
        }
        if obs.len() != s.envs * s.obs_dim
            || act.len() != s.envs * s.act_dim
            || logp.len() != s.envs
            || rew.len() != s.envs
            || done.len() != s.envs
            || val.len() != s.envs
        {
            return Err("step slice length mismatch".to_string());
        }
        let base = step * s.envs;
        self.obs[base * s.obs_dim..(base + s.envs) * s.obs_dim].copy_from_slice(obs);
        self.act[base * s.act_dim..(base + s.envs) * s.act_dim].copy_from_slice(act);
        self.logp[base..base + s.envs].copy_from_slice(logp);
        self.rew[base..base + s.envs].copy_from_slice(rew);
        self.done[base..base + s.envs].copy_from_slice(done);
        self.val[base..base + s.envs].copy_from_slice(val);
        Ok(())
    }

    /// Zero-allocation in-place GAE + returns computation across all `envs` in parallel strides.
    pub fn compute_gae(
        &mut self,
        last_values: &[f32],
        gamma: f32,
        lambda: f32,
    ) -> Result<(), String> {
        let n = self.shape.envs;
        let t = self.shape.steps;
        if last_values.len() != n {
            return Err("last_values length mismatch".to_string());
        }
        for (e, &lv) in last_values.iter().enumerate() {
            let mut last = 0.0f32;
            for step in (0..t).rev() {
                let idx = step * n + e;
                let next_v = if step + 1 == t {
                    lv
                } else {
                    self.val[(step + 1) * n + e]
                };
                let nd = 1.0 - self.done[idx];
                let delta = self.rew[idx] + gamma * next_v * nd - self.val[idx];
                last = delta + gamma * lambda * nd * last;
                self.adv[idx] = last;
                self.ret[idx] = last + self.val[idx];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Rng;
    use crate::ppo::gae;

    #[test]
    fn malformed_shapes_rejected() {
        assert!(RolloutShape::new(0, 4, 2, 1).is_err());
        assert!(RolloutShape::new(4, 0, 2, 1).is_err());
        assert!(RolloutShape::new(4, 4, 0, 1).is_err());
        assert!(RolloutShape::new(4, 4, 2, 0).is_err());
        let mut st = TrajectoryStorage::new(RolloutShape::new(2, 2, 3, 1).unwrap());
        assert!(st
            .write_step(2, &[0.0; 6], &[0.0; 2], &[0.0; 2], &[0.0; 2], &[0.0; 2], &[0.0; 2])
            .is_err());
        assert!(st
            .write_step(0, &[0.0; 5], &[0.0; 2], &[0.0; 2], &[0.0; 2], &[0.0; 2], &[0.0; 2])
            .is_err());
        assert!(st.compute_gae(&[0.0], 0.99, 0.95).is_err());
    }

    #[test]
    fn property_120_shapes_match_reference_gae() {
        let mut rng = Rng::new(12345);
        for _ in 0..120 {
            let steps = 1 + (rng.next_u64() as usize) % 16;
            let envs = 1 + (rng.next_u64() as usize) % 8;
            let od = 1 + (rng.next_u64() as usize) % 7;
            let ad = 1 + (rng.next_u64() as usize) % 4;
            let shape = RolloutShape::new(steps, envs, od, ad).unwrap();
            let mut st = TrajectoryStorage::new(shape);
            for s in 0..steps {
                let obs: Vec<f32> = (0..envs * od).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let act: Vec<f32> = (0..envs * ad).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let lp: Vec<f32> = (0..envs).map(|_| rng.uniform(-2.0, 0.0)).collect();
                let r: Vec<f32> = (0..envs).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let d: Vec<f32> = (0..envs)
                    .map(|_| if rng.next_f32() < 0.2 { 1.0 } else { 0.0 })
                    .collect();
                let v: Vec<f32> = (0..envs).map(|_| rng.uniform(-1.0, 1.0)).collect();
                st.write_step(s, &obs, &act, &lp, &r, &d, &v).unwrap();
            }
            let lv: Vec<f32> = (0..envs).map(|_| rng.uniform(-1.0, 1.0)).collect();
            st.compute_gae(&lv, 0.99, 0.95).unwrap();
            for (e, &lve) in lv.iter().enumerate() {
                let r_e: Vec<f32> = (0..steps).map(|s| st.rew[s * envs + e]).collect();
                let v_e: Vec<f32> = (0..steps).map(|s| st.val[s * envs + e]).collect();
                let d_e: Vec<f32> = (0..steps).map(|s| st.done[s * envs + e]).collect();
                let (a_ref, ret_ref) = gae(&r_e, &v_e, &d_e, lve, 0.99, 0.95);
                for s in 0..steps {
                    assert!((st.adv[s * envs + e] - a_ref[s]).abs() < 1e-6);
                    assert!((st.ret[s * envs + e] - ret_ref[s]).abs() < 1e-6);
                }
            }
        }
    }
}
