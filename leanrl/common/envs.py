"""Shared environment factory for continuous-control scripts.

One factory with two behaviors, preserving upstream semantics:
- normalize=True: PPO/FPO pipeline (flatten, clip action, normalize obs/reward).
- normalize=False: SAC/TD3 pipeline (record episode stats, seed action space).
"""

import gymnasium as gym
import numpy as np


def make_env(env_id, idx, capture_video=False, run_name="run", gamma=0.99, seed=None, normalize=False):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        if normalize:
            env = gym.wrappers.FlattenObservation(env)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            env = gym.wrappers.ClipAction(env)
            env = gym.wrappers.NormalizeObservation(env)
            obs_space = gym.spaces.Box(-10, 10, shape=env.observation_space.shape, dtype=env.observation_space.dtype)
            env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10), obs_space)
            env = gym.wrappers.NormalizeReward(env, gamma=gamma)
            env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        else:
            env = gym.wrappers.RecordEpisodeStatistics(env)
            if seed is not None:
                env.action_space.seed(seed)
        return env

    return thunk
