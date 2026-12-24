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
pub struct RolloutCore {
    pub shape: RolloutShape,
    pub obs: Vec<f32>,
    pub act: Vec<f32>,
    pub critic_obs: Option<Vec<f32>>,
    pub rew: Vec<f32>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    pub final_val: Vec<f32>,
    pub val: Vec<f32>,
    pub adv: Vec<f32>,
    pub ret: Vec<f32>,
}

pub struct PpoRolloutExtra {
    pub logp: Vec<f32>,
}
pub struct FpoRolloutExtra {
    pub t: Vec<f32>,
    pub eps: Vec<f32>,
    pub cfm_old: Vec<f32>,
}

impl RolloutCore {
    pub fn new(shape: RolloutShape, critic_dim: Option<usize>) -> Self {
        let n = shape.transitions();
        Self {
            shape,
            obs: vec![0.0; n * shape.obs_dim],
            act: vec![0.0; n * shape.act_dim],
            critic_obs: critic_dim.map(|d| {
                assert!(d > 0);
                vec![0.; n.checked_mul(d).expect("critic rollout overflow")]
            }),
            rew: vec![0.0; n],
            terminated: vec![false; n],
            truncated: vec![false; n],
            final_val: vec![0.; n],
            val: vec![0.0; n],
            adv: vec![0.0; n],
            ret: vec![0.0; n],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_step(
        &mut self,
        step: usize,
        obs: crate::env::ObsBatch<'_>,
        act: &[f32],
        rew: &[f32],
        terminated: &[bool],
        truncated: &[bool],
        final_val: &[f32],
        val: &[f32],
    ) -> Result<(), String> {
        let s = self.shape;
        if step >= s.steps {
            return Err(format!("step {step} out of bounds {}", s.steps));
        }
        let critic_width = self.critic_obs.as_ref().map(|co| co.len() / s.steps);
        if obs.batch_size != s.envs
            || obs.actor.len() != s.envs * s.obs_dim
            || obs.critic.map(<[f32]>::len) != critic_width
            || act.len() != s.envs * s.act_dim
            || rew.len() != s.envs
            || terminated.len() != s.envs
            || truncated.len() != s.envs
            || final_val.len() != s.envs
            || val.len() != s.envs
        {
            return Err("step slice length mismatch".to_string());
        }
        let base = step * s.envs;
        self.obs[base * s.obs_dim..(base + s.envs) * s.obs_dim].copy_from_slice(obs.actor);
        if let (Some(dst), Some(co)) = (&mut self.critic_obs, obs.critic) {
            dst[step * co.len()..(step + 1) * co.len()].copy_from_slice(co);
        }
        self.act[base * s.act_dim..(base + s.envs) * s.act_dim].copy_from_slice(act);
        self.rew[base..base + s.envs].copy_from_slice(rew);
        self.terminated[base..base + s.envs].copy_from_slice(terminated);
        self.truncated[base..base + s.envs].copy_from_slice(truncated);
        self.final_val[base..base + s.envs].copy_from_slice(final_val);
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
                let next_v = if self.terminated[idx] {
                    0.
                } else if self.truncated[idx] {
                    self.final_val[idx]
                } else if step + 1 == t {
                    lv
                } else {
                    self.val[(step + 1) * n + e]
                };
                let ended = self.terminated[idx] || self.truncated[idx];
                let delta = self.rew[idx] + gamma * next_v - self.val[idx];
                last = if ended {
                    delta
                } else {
                    delta + gamma * lambda * last
                };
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
        let mut st = RolloutCore::new(RolloutShape::new(2, 2, 3, 1).unwrap(), None);
        for (step, len) in [(2, 6), (0, 5)] {
            let obs = crate::env::ObsBatch {
                actor: &[0.; 6][..len],
                critic: None,
                batch_size: 2,
            };
            assert!(st
                .write_step(
                    step,
                    obs,
                    &[0.; 2],
                    &[0.; 2],
                    &[false; 2],
                    &[false; 2],
                    &[0.; 2],
                    &[0.; 2]
                )
                .is_err());
        }
        assert!(st.compute_gae(&[0.0], 0.99, 0.95).is_err());
    }

    #[test]
    fn mixed_endings_match_reward_adjusted_reference() {
        let mut st = RolloutCore::new(RolloutShape::new(6, 1, 1, 1).unwrap(), Some(1));
        let rewards = [1., 2., 3., 4., 5., 6.];
        let mut reference = rewards;
        let mut done = [0.; 6];
        for i in 0..6 {
            let term = matches!(i, 1 | 4);
            let trunc = matches!(i, 3..=5);
            done[i] = f32::from(term || trunc);
            let v = i as f32 + 0.25;
            if trunc && !term {
                reference[i] += 0.99 * v;
            }
            st.write_step(
                i,
                crate::env::ObsBatch {
                    actor: &[1.],
                    critic: Some(&[2.]),
                    batch_size: 1,
                },
                &[0.],
                &rewards[i..=i],
                &[term],
                &[trunc],
                &[v],
                &[v * 0.5],
            )
            .unwrap();
        }
        let (adv, ret) = gae(&reference, &st.val, &done, 100., 0.99, 0.95);
        st.compute_gae(&[100.], 0.99, 0.95).unwrap();
        assert_eq!(st.rew, rewards);
        assert_eq!(st.critic_obs.unwrap(), [2.; 6]);
        for (x, y) in st.adv.iter().chain(&st.ret).zip(adv.iter().chain(&ret)) {
            assert!((x - y).abs() < 1e-6);
        }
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
            let mut st = RolloutCore::new(shape, None);
            for s in 0..steps {
                let obs: Vec<f32> = (0..envs * od).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let act: Vec<f32> = (0..envs * ad).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let final_val: Vec<f32> = (0..envs).map(|_| rng.uniform(-2.0, 0.0)).collect();
                let r: Vec<f32> = (0..envs).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let d: Vec<bool> = (0..envs).map(|_| rng.next_f32() < 0.2).collect();
                let v: Vec<f32> = (0..envs).map(|_| rng.uniform(-1.0, 1.0)).collect();
                st.write_step(
                    s,
                    crate::env::ObsBatch {
                        actor: &obs,
                        critic: None,
                        batch_size: envs,
                    },
                    &act,
                    &r,
                    &d,
                    &vec![false; envs],
                    &final_val,
                    &v,
                )
                .unwrap();
            }
            let lv: Vec<f32> = (0..envs).map(|_| rng.uniform(-1.0, 1.0)).collect();
            st.compute_gae(&lv, 0.99, 0.95).unwrap();
            for (e, &lve) in lv.iter().enumerate() {
                let r_e: Vec<f32> = (0..steps).map(|s| st.rew[s * envs + e]).collect();
                let v_e: Vec<f32> = (0..steps).map(|s| st.val[s * envs + e]).collect();
                let d_e: Vec<f32> = (0..steps)
                    .map(|s| f32::from(st.terminated[s * envs + e]))
                    .collect();
                let (a_ref, ret_ref) = gae(&r_e, &v_e, &d_e, lve, 0.99, 0.95);
                for s in 0..steps {
                    assert!((st.adv[s * envs + e] - a_ref[s]).abs() < 1e-6);
                    assert!((st.ret[s * envs + e] - ret_ref[s]).abs() < 1e-6);
                }
            }
        }
    }
}
