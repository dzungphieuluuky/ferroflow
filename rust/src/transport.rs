//! Bounded rollout transport (`PE-08`): fixed-capacity ring queue with
//! backpressure and strict on-policy version tracking (no stale samples).

use std::collections::VecDeque;

#[derive(Clone, Debug, PartialEq)]
pub struct RolloutRecord {
    pub env_id: usize,
    pub episode_id: u64,
    pub timestep: u64,
    pub policy_version: u64,
    pub rew: f32,
    pub done: bool,
}

pub struct BoundedRolloutQueue {
    cap: usize,
    buf: VecDeque<RolloutRecord>,
    active_version: u64,
}

impl BoundedRolloutQueue {
    pub fn new(cap: usize, policy_version: u64) -> Self {
        assert!(cap > 0, "queue capacity must be > 0");
        Self {
            cap,
            buf: VecDeque::with_capacity(cap),
            active_version: policy_version,
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn set_policy_version(&mut self, version: u64) {
        self.active_version = version;
        self.buf.clear();
    }

    pub fn try_push(&mut self, rec: RolloutRecord) -> Result<(), &'static str> {
        if rec.policy_version != self.active_version {
            return Err("stale policy_version rejected");
        }
        if self.buf.len() >= self.cap {
            return Err("queue full (backpressure)");
        }
        self.buf.push_back(rec);
        Ok(())
    }

    pub fn pop(&mut self) -> Option<RolloutRecord> {
        self.buf.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(env_id: usize, step: u64, ver: u64) -> RolloutRecord {
        RolloutRecord {
            env_id,
            episode_id: 0,
            timestep: step,
            policy_version: ver,
            rew: 1.0,
            done: false,
        }
    }

    #[test]
    fn backpressure_wraparound_and_version_check() {
        let mut q = BoundedRolloutQueue::new(2, 1);
        assert!(q.try_push(rec(0, 0, 1)).is_ok());
        assert!(q.try_push(rec(1, 0, 1)).is_ok());
        assert!(q.try_push(rec(0, 1, 1)).is_err()); // backpressure
        assert!(q.try_push(rec(0, 1, 0)).is_err()); // stale policy version
        assert_eq!(q.pop().unwrap().env_id, 0);
        assert!(q.try_push(rec(0, 1, 1)).is_ok()); // wraparound
        q.set_policy_version(2);
        assert!(q.is_empty());
        assert!(q.try_push(rec(0, 2, 1)).is_err());
        assert!(q.try_push(rec(0, 2, 2)).is_ok());
    }
}
