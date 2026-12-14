use ferroflow::env::Rng;
use gen_burn::{GoalEnv, GoalState, GoalStep};
/// A tiny deterministic one-dimensional point-reach task used ONLY to exercise
/// HER wiring. It is not a robotics benchmark or a replacement for MuJoCo.
pub struct ToyReach {
    location: f32,
    goal: f32,
    steps: usize,
}
impl ToyReach {
    pub fn new() -> Self {
        Self {
            location: 0.,
            goal: 0.,
            steps: 0,
        }
    }
    fn state(&self) -> GoalState {
        GoalState {
            observation: vec![self.location],
            achieved_goal: vec![self.location],
            desired_goal: vec![self.goal],
        }
    }
}
impl GoalEnv for ToyReach {
    fn observation_dim(&self) -> usize {
        1
    }
    fn goal_dim(&self) -> usize {
        1
    }
    fn action_bounds(&self) -> Vec<f32> {
        vec![1.]
    }
    fn reset_goal(&mut self, rng: &mut Rng) -> GoalState {
        self.location = rng.uniform(-1., 1.);
        self.goal = rng.uniform(-1., 1.);
        self.steps = 0;
        self.state()
    }
    fn step_goal(&mut self, action: &[f32]) -> GoalStep {
        assert_eq!(action.len(), 1);
        self.location = (self.location + action[0].clamp(-1., 1.) * 0.1).clamp(-2., 2.);
        self.steps += 1;
        let success = (self.location - self.goal).abs() < 0.075;
        GoalStep {
            state: self.state(),
            reward: if success { 0. } else { -1. },
            terminated: success,
            physical_terminated: false,
            truncated: self.steps >= 50,
        }
    }
    fn reward_for_goal(&self, achieved: &[f32], desired: &[f32]) -> f32 {
        if (achieved[0] - desired[0]).abs() < 0.075 {
            0.
        } else {
            -1.
        }
    }
    fn terminated_for_goal(&self, achieved: &[f32], desired: &[f32], physical: bool) -> bool {
        physical || (achieved[0] - desired[0]).abs() < 0.075
    }
}
