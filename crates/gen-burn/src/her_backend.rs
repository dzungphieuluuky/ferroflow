//! Hindsight Experience Replay with a Burn DDPG learner. HER is a replay
//! strategy, not a substitute for a goal-conditioned actor-critic.
//! Relabels remain within one completed episode; success-dependent terminal
//! semantics are recalculated by the environment, not guessed by the replay.
use crate::{her_future_relabel, BurnDdpg, GoalTransition};
use burn::prelude::*;
use ferroflow::{
    env::Rng,
    replay::{ReplayBatch, ReplayBuffer},
    td3,
};

/// One goal-conditioned environment state. Observations and goals are separate
/// so the actor input can be constructed consistently for both real and HER rows.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalState {
    pub observation: Vec<f32>,
    pub achieved_goal: Vec<f32>,
    pub desired_goal: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct GoalStep {
    pub state: GoalState,
    pub reward: f32,
    /// Terminated for the original desired goal.
    pub terminated: bool,
    /// Physical, goal-independent termination (must imply terminated).
    pub physical_terminated: bool,
    pub truncated: bool,
}

/// Environment supplies exact relabeling semantics for sparse/dense rewards.
/// Physical termination and goal-dependent success termination must both be
/// considered by `terminated_for_goal`.
pub trait GoalEnv {
    fn observation_dim(&self) -> usize;
    fn goal_dim(&self) -> usize;
    fn action_bounds(&self) -> Vec<f32>;
    fn reset_goal(&mut self, rng: &mut Rng) -> GoalState;
    fn step_goal(&mut self, action: &[f32]) -> GoalStep;
    fn reward_for_goal(&self, achieved: &[f32], desired: &[f32]) -> f32;
    fn terminated_for_goal(
        &self,
        achieved: &[f32],
        desired: &[f32],
        physical_termination: bool,
    ) -> bool;
}

#[derive(Clone)]
pub struct HerConfig {
    pub ddpg: td3::Config,
    pub future_goals_per_transition: usize,
}
impl Default for HerConfig {
    fn default() -> Self {
        Self {
            ddpg: td3::Config::default(),
            future_goals_per_transition: 4,
        }
    }
}

fn condition(observation: &[f32], goal: &[f32]) -> Vec<f32> {
    let mut row = Vec::with_capacity(observation.len() + goal.len());
    row.extend_from_slice(observation);
    row.extend_from_slice(goal);
    row
}

pub struct HerReplay {
    replay: ReplayBuffer,
    observation: usize,
    goal: usize,
    action: usize,
}
impl HerReplay {
    pub fn new(capacity: usize, observation: usize, goal: usize, action: usize) -> Self {
        assert!(capacity > 0 && observation > 0 && goal > 0 && action > 0);
        Self {
            replay: ReplayBuffer::new(capacity, observation + goal, action),
            observation,
            goal,
            action,
        }
    }
    pub fn len(&self) -> usize {
        self.replay.len()
    }
    pub fn is_empty(&self) -> bool {
        self.replay.is_empty()
    }
    pub fn sample(&self, batch: usize, rng: &mut Rng) -> ReplayBatch {
        self.replay.sample(batch, rng)
    }
    fn push(&mut self, row: &GoalTransition) {
        assert_eq!(row.observation.len(), self.observation);
        assert_eq!(row.next_observation.len(), self.observation);
        assert_eq!(row.achieved_goal.len(), self.goal);
        assert_eq!(row.next_achieved_goal.len(), self.goal);
        assert_eq!(row.desired_goal.len(), self.goal);
        assert_eq!(row.action.len(), self.action);
        assert!(row.reward.is_finite());
        let obs = condition(&row.observation, &row.desired_goal);
        let next = condition(&row.next_observation, &row.desired_goal);
        self.replay
            .push(&obs, &row.action, row.reward, &next, row.terminated);
    }

    /// Add the real episode plus K relabeled transitions per real transition.
    /// `terminated_for_goal` is responsible for recomputing success-related done;
    /// `truncated` retains bootstrap semantics through the underlying ReplayBuffer.
    pub fn append_episode(
        &mut self,
        episode: &[GoalTransition],
        k: usize,
        rng: &mut Rng,
        reward_for_goal: impl Fn(&[f32], &[f32]) -> f32,
        terminated_for_goal: impl Fn(&[f32], &[f32], bool) -> bool,
    ) -> Result<usize, &'static str> {
        if episode.is_empty() {
            return Err("HER episode must not be empty");
        }
        let count = episode
            .len()
            .checked_mul(k.checked_add(1).ok_or("HER replay count overflow")?)
            .ok_or("HER replay count overflow")?;
        for (idx, transition) in episode.iter().enumerate() {
            if transition.observation.len() != self.observation
                || transition.next_observation.len() != self.observation
                || transition.action.len() != self.action
                || transition.achieved_goal.len() != self.goal
                || transition.next_achieved_goal.len() != self.goal
                || transition.desired_goal.len() != self.goal
                || !transition.reward.is_finite()
                || (transition.physical_terminated && !transition.terminated)
                || (idx + 1 < episode.len() && (transition.terminated || transition.truncated))
            {
                return Err("HER inconsistent transition or premature episode boundary");
            }
        }
        // A reward callback can fail even after all source rows pass validation.
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(count - episode.len())
            .map_err(|_| "HER episode too large")?;
        for (i, real) in episode.iter().enumerate() {
            for _ in 0..k {
                let future = i + rng.next_u64() as usize % (episode.len() - i);
                let mut relabeled = her_future_relabel(episode, i, future, &reward_for_goal)?;
                // Preserve explicit time-limit truncation, but recompute
                // physical/goal-sensitive termination for the relabeled goal.
                relabeled.terminated = terminated_for_goal(
                    &relabeled.next_achieved_goal,
                    &relabeled.desired_goal,
                    real.physical_terminated,
                );
                staged.push(relabeled);
            }
        }
        let mut staged = staged.iter();
        for real in episode {
            self.push(real);
            for row in staged.by_ref().take(k) {
                self.push(row);
            }
        }
        Ok(count)
    }
}

/// Goal-conditioned DDPG + HER. A caller provides a GoalEnv with its actual
/// reward and termination rules. Training runs execute only on approved Colab.
pub fn run_burn_her_ddpg<E: GoalEnv>(cfg: &HerConfig, env: &mut E, device: &Device) -> f32 {
    run_burn_her_ddpg_observed(cfg, env, device, 0, |_, _, _, _| {})
}

/// Opt-in learning-health snapshots; must not consume the training RNG.
pub fn run_burn_her_ddpg_observed<E: GoalEnv>(
    cfg: &HerConfig,
    env: &mut E,
    device: &Device,
    eval_every: usize,
    mut observe: impl FnMut(&BurnDdpg, usize, usize, f32),
) -> f32 {
    crate::validate_replay(
        cfg.ddpg.total_steps,
        cfg.ddpg.learning_starts,
        cfg.ddpg.buffer_size,
        cfg.ddpg.batch_size,
        cfg.future_goals_per_transition.saturating_add(1),
    )
    .expect("invalid replay budget");
    assert!(cfg.future_goals_per_transition > 0);
    let (od, gd) = (env.observation_dim(), env.goal_dim());
    let bounds = env.action_bounds();
    let mut rng = Rng::new(cfg.ddpg.seed);
    let mut learner = BurnDdpg::new(&mut rng, od + gd, bounds.clone(), cfg.ddpg.hidden, device);
    let mut replay = HerReplay::new(cfg.ddpg.buffer_size, od, gd, bounds.len());
    let mut state = env.reset_goal(&mut rng);
    let mut update_count = 0usize;
    let mut last_loss = 0.0f32;
    observe(&learner, 0, update_count, last_loss);
    let mut episode = Vec::new();
    let mut completed_sum = 0.0_f64;
    let mut completed_count = 0usize;
    let mut total_return = 0.;
    for step in 0..cfg.ddpg.total_steps {
        let packed = condition(&state.observation, &state.desired_goal);
        let mut action = if step < cfg.ddpg.learning_starts {
            bounds
                .iter()
                .map(|&b| rng.uniform(-b, b))
                .collect::<Vec<_>>()
        } else {
            learner.actions(&packed)
        };
        if step >= cfg.ddpg.learning_starts {
            for (a, &b) in action.iter_mut().zip(&bounds) {
                *a = (*a + rng.normal() * cfg.ddpg.exploration_noise * b).clamp(-b, b);
            }
        }
        let transition = env.step_goal(&action);
        episode.push(GoalTransition {
            observation: state.observation.clone(),
            next_observation: transition.state.observation.clone(),
            action,
            achieved_goal: state.achieved_goal,
            next_achieved_goal: transition.state.achieved_goal.clone(),
            desired_goal: state.desired_goal,
            reward: transition.reward,
            terminated: transition.terminated,
            physical_terminated: transition.physical_terminated,
            truncated: transition.truncated,
        });
        total_return += transition.reward;
        if transition.terminated || transition.truncated || step + 1 == cfg.ddpg.total_steps {
            replay
                .append_episode(
                    &episode,
                    cfg.future_goals_per_transition,
                    &mut rng,
                    |a, g| env.reward_for_goal(a, g),
                    |a, g, physical| env.terminated_for_goal(a, g, physical),
                )
                .expect("HER episode relabeling");
            episode.clear();
            if transition.terminated || transition.truncated {
                completed_sum += f64::from(total_return);
                completed_count += 1;
                total_return = 0.;
                state = env.reset_goal(&mut rng);
            } else {
                state = transition.state;
            }
        } else {
            state = transition.state;
        }
        if step >= cfg.ddpg.learning_starts && replay.len() >= cfg.ddpg.batch_size {
            let health = learner.update(
                &replay.sample(cfg.ddpg.batch_size, &mut rng),
                cfg.ddpg.gamma,
                cfg.ddpg.tau,
                cfg.ddpg.lr,
            );
            assert!(health.actor_loss.is_finite() && health.critic_loss.is_finite());
            last_loss = health.actor_loss + health.critic_loss;
            update_count += 1;
        }
        if crate::should_observe_checkpoint(step + 1, cfg.ddpg.total_steps, eval_every) {
            observe(&learner, step + 1, update_count, last_loss);
        }
    }
    assert!(
        update_count > 0,
        "replay training completed without an update"
    );
    if completed_count == 0 {
        0.
    } else {
        (completed_sum / completed_count as f64) as f32
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;
    #[test]
    fn future_replay_conditions_on_relabelled_goals_and_preserves_timeout_bootstrap() {
        let mut rng = Rng::new(7);
        let mut replay = HerReplay::new(64, 1, 1, 1);
        let rows = (0..3)
            .map(|i| GoalTransition {
                observation: vec![i as f32],
                next_observation: vec![i as f32 + 1.],
                action: vec![i as f32],
                achieved_goal: vec![i as f32],
                next_achieved_goal: vec![i as f32 + 1.],
                desired_goal: vec![99.],
                reward: -1.,
                terminated: false,
                physical_terminated: false,
                truncated: i == 2,
            })
            .collect::<Vec<_>>();
        let fail = std::cell::Cell::new(0);
        let result = replay.append_episode(
            &rows,
            1,
            &mut rng,
            |_, _| {
                fail.set(fail.get() + 1);
                if fail.get() == 2 {
                    f32::NAN
                } else {
                    -1.
                }
            },
            |_, _, _| false,
        );
        assert!(result.is_err());
        assert!(replay.is_empty(), "a failed relabel left a partial episode");
        let count = replay
            .append_episode(
                &rows,
                2,
                &mut rng,
                |a, g| if a == g { 0. } else { -1. },
                |a, g, physical| physical || a == g,
            )
            .unwrap();
        assert_eq!(count, 9);
        assert_eq!(replay.len(), 9);
        // A single original row removes sampling ambiguity.
        let mut original = HerReplay::new(1, 1, 1, 1);
        original
            .append_episode(
                &rows[2..],
                0,
                &mut rng,
                |_, _| unreachable!(),
                |_, _, _| unreachable!(),
            )
            .unwrap();
        let timeout = original.sample(1, &mut rng);
        assert_eq!(timeout.next_obs, [3., 99.]);
        assert_eq!(timeout.done, [0.]);
        let mut goals = 0;
        let mut rewarded = 0;
        for i in 0..replay.replay.len() {
            let goal = replay.replay.sample(1, &mut Rng::new(i as u64));
            assert_eq!(goal.obs.len(), 2);
            if goal.obs[1] < 99. {
                goals += 1;
            }
            if goal.rew[0] == 0. {
                rewarded += 1;
            }
            assert!(goal.done[0] == 0. || goal.done[0] == 1.);
        }
        assert!(goals > 0 && rewarded > 0);
    }
    #[test]
    fn relabeling_goal_success_does_not_copy_original_done() {
        let mut rng = Rng::new(1);
        let mut replay = HerReplay::new(4, 1, 1, 1);
        let original_goal_success = GoalTransition {
            observation: vec![0.],
            next_observation: vec![1.],
            action: vec![0.],
            achieved_goal: vec![0.],
            next_achieved_goal: vec![1.],
            desired_goal: vec![1.],
            reward: 0.,
            terminated: true,
            physical_terminated: false,
            truncated: false,
        };
        replay
            .append_episode(
                &[original_goal_success],
                1,
                &mut rng,
                |_, _| -1.,
                |_, _, physical| physical,
            )
            .unwrap();
        let sample = replay.sample(128, &mut rng);
        assert!(
            sample.done.contains(&0.),
            "relabelled goal must not inherit original goal-success done"
        );
        assert!(
            sample.done.contains(&1.),
            "original successful transition must remain terminal"
        );
    }

    #[test]
    fn replay_rejects_cross_episode_future_indices() {
        let mut rng = Rng::new(7);
        let mut replay = HerReplay::new(8, 1, 1, 1);
        let row = GoalTransition {
            observation: vec![0.],
            next_observation: vec![1.],
            action: vec![1.],
            achieved_goal: vec![0.],
            next_achieved_goal: vec![1.],
            desired_goal: vec![1.],
            reward: 0.,
            terminated: true,
            physical_terminated: true,
            truncated: false,
        };
        assert!(replay
            .append_episode(&[row.clone(), row], 1, &mut rng, |_, _| 0., |_, _, _| false)
            .is_err());
    }
}
