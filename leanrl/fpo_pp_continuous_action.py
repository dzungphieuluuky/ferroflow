# FPO++ for continuous control. Per-draw CFM ratios, stored draws, STE log-ratio clamp.
# Port of the loss in Yi et al., "Flow Policy Gradients for Robot Control", arXiv:2602.02481.
# Source: https://github.com/amazon-far/fpo-control (BSD-3-Clause header in adapted files).
# Reimplemented in LeanRL single-file style on the PPO template (MIT, meta-pytorch/LeanRL).
# Use --group-size -1 to average all draws per ratio (vanilla FPO behavior).
import os
import random
import time
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm
import tyro

try:
    import wandb
except ImportError:
    wandb = None

try:
    from leanrl.common.envs import make_env
    from leanrl.common.flow import VelocityNet, cfm_loss_per_draw, clamp_ste, euler_sample, sample_t_beta
    from leanrl.common.nets import layer_init
except ImportError:
    from common.envs import make_env
    from common.flow import VelocityNet, cfm_loss_per_draw, clamp_ste, euler_sample, sample_t_beta
    from common.nets import layer_init


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    track: bool = False
    """if toggled, experiment tracking with wandb is enabled"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    num_steps: int = 2048
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """unused for FPO (no tractable entropy); kept for template parity"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL proxy divergence threshold (on the CFM log-ratio)"""

    # FPO++ specific arguments (upstream defaults except clip_coef)
    surrogate: str = "aspo"
    """trust-region surrogate: ppo, spo or aspo, applied per draw"""
    integration_steps: int = 10
    """Euler steps of the flow sampler"""
    num_mc: int = 16
    """draws per action (n_samples_per_action upstream)"""
    group_size: int = 1
    """draws averaged per ratio; 1 is FPO++ per-draw ratios, -1 averages all draws (vanilla FPO)"""
    t_beta: float = 1.0
    """Beta(1, t_beta) flow-time sampling; 1.0 is uniform"""
    hidden_dim: int = 256
    """hidden width of the velocity network"""
    cfm_clamp: float = 20.0
    """max clamp on old and current per-draw CFM losses"""
    neg_adv_clamp: float = 20.0
    """max clamp on current CFM loss where raw advantage is negative"""
    cfm_diff_clamp: float = 10.0
    """upper straight-through clamp on the per-draw log ratio"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    measure_burnin: int = 3






class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        act_dim = int(np.prod(envs.single_action_space.shape))
        self.args = args
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.velocity = VelocityNet(obs_dim, act_dim, args.hidden_dim)
        low = torch.tensor(envs.single_action_space.low, dtype=torch.float32)
        high = torch.tensor(envs.single_action_space.high, dtype=torch.float32)
        self.register_buffer("act_low", low)
        self.register_buffer("act_high", high)

    def get_value(self, x):
        return self.critic(x)

    def to_env_action(self, flow_action):
        x = flow_action.clamp(-1.0, 1.0)
        return self.act_low + (x + 1.0) * 0.5 * (self.act_high - self.act_low)

    def sample_flow_action(self, obs):
        return euler_sample(self.velocity, obs, self.act_low.shape[0], self.args.integration_steps)

    def get_action_and_value(self, x, action=None):
        if action is None:
            action = self.sample_flow_action(x)
        return self.to_env_action(action), action, self.critic(x)


def surrogate_objective(ratio, advantage, args):
    """Per-draw surrogate objective. ratio is [B, G], advantage is [B, 1]."""
    ratio_adv = ratio * advantage
    ppo = torch.min(ratio_adv, ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef) * advantage)
    if args.surrogate == "ppo":
        return ppo
    spo = ratio_adv - (advantage.abs() / (2.0 * args.clip_coef)) * (ratio - 1.0).square()
    if args.surrogate == "spo":
        return spo
    return torch.where(advantage > 0, ppo, spo)


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.surrogate not in ("ppo", "spo", "aspo"):
        raise ValueError(f"unknown surrogate: {args.surrogate}")
    if args.group_size != -1 and args.num_mc % args.group_size != 0:
        raise ValueError("group_size must divide num_mc, or be -1 for vanilla FPO averaging")
    group = args.num_mc if args.group_size == -1 else args.group_size
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}"
    if args.track and wandb is not None:
        wandb.init(project="fpo_pp_continuous_action", name=run_name, config=vars(args), save_code=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma, normalize=True) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"
    agent = Agent(envs, args).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    obs_buf = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    act_buf = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    cfm_old_buf = torch.zeros((args.num_steps, args.num_envs, args.num_mc)).to(device)
    t_buf = torch.zeros((args.num_steps, args.num_envs, args.num_mc)).to(device)
    eps_buf = torch.zeros((args.num_steps, args.num_envs, args.num_mc) + envs.single_action_space.shape).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    avg_returns = deque(maxlen=20)
    global_step = 0
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    max_ep_ret = -float("inf")
    pbar = tqdm.tqdm(range(1, args.num_iterations + 1))
    global_step_burnin = None
    start_time = None
    desc = ""

    for iteration in pbar:
        if iteration == args.measure_burnin:
            global_step_burnin = global_step
            start_time = time.time()
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            dones[step] = next_done
            with torch.no_grad():
                env_action, flow_action, value = agent.get_action_and_value(next_obs)
            values[step] = value.flatten()
            act_buf[step] = flow_action
            t_draw = sample_t_beta((args.num_envs, args.num_mc), args.t_beta, device)
            eps_draw = torch.randn(args.num_envs, args.num_mc, flow_action.shape[-1], device=device)
            with torch.no_grad():
                old_loss = cfm_loss_per_draw(agent.velocity, flow_action, next_obs, t_draw, eps_draw, reduction="sqrt")
            cfm_old_buf[step] = old_loss
            t_buf[step] = t_draw
            eps_buf[step] = eps_draw
            next_obs_np, reward, terminations, truncations, infos = envs.step(env_action.cpu().numpy())
            next_done_np = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs = torch.Tensor(next_obs_np).to(device)
            next_done = torch.Tensor(next_done_np).to(device)
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info is not None and "episode" in info:
                        r = float(info["episode"]["r"].reshape(()))
                        max_ep_ret = max(max_ep_ret, r)
                        avg_returns.append(r)
                desc = f"global_step={global_step}, episodic_return={torch.tensor(avg_returns).mean(): 4.2f} (max={max_ep_ret: 4.2f})"
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        b_obs = obs_buf.reshape((-1,) + envs.single_observation_space.shape)
        b_actions = act_buf.reshape((-1,) + envs.single_action_space.shape)
        b_cfm_old = cfm_old_buf.reshape(-1, args.num_mc)
        b_t = t_buf.reshape(-1, args.num_mc)
        b_eps = eps_buf.reshape((-1, args.num_mc) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        approx_kl = torch.tensor(0.0)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]
                mb_obs = b_obs[mb_inds]
                mb_act = b_actions[mb_inds]
                raw_adv = b_advantages[mb_inds]
                mb_advantages = raw_adv
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                adv_col = mb_advantages.unsqueeze(1)
                loss_new_pd = cfm_loss_per_draw(agent.velocity, mb_act, mb_obs, b_t[mb_inds], b_eps[mb_inds], reduction="sqrt")
                loss_old_g = b_cfm_old[mb_inds].reshape(mb_obs.shape[0], -1, group).mean(dim=-1)
                loss_new_g = loss_new_pd.reshape(mb_obs.shape[0], -1, group).mean(dim=-1)
                loss_old_g = loss_old_g.clamp(max=args.cfm_clamp)
                loss_new_g = loss_new_g.clamp(max=args.cfm_clamp)
                loss_new_g = torch.where(raw_adv.unsqueeze(1) > 0, loss_new_g, loss_new_g.clamp(max=args.neg_adv_clamp))
                log_ratio = clamp_ste(loss_old_g - loss_new_g, hi=args.cfm_diff_clamp)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio.detach()).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]
                pg_loss = -surrogate_objective(ratio, adv_col, args).mean()
                newvalue = agent.get_value(mb_obs).view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - b_returns[mb_inds]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                loss = pg_loss + args.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
            if args.target_kl is not None and approx_kl > args.target_kl:
                break
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        if global_step_burnin is not None and iteration % 10 == 0:
            speed = (global_step - global_step_burnin) / (time.time() - start_time)
            pbar.set_description(f"speed: {speed: 4.1f} sps, " + desc)
            if args.track and wandb is not None:
                wandb.log(
                    {
                        "speed": speed,
                        "episode_return": np.array(avg_returns).mean() if avg_returns else np.nan,
                        "approx_kl": float(approx_kl),
                        "clipfrac": np.mean(clipfracs) if clipfracs else 0.0,
                        "explained_var": explained_var,
                        "gn": float(gn),
                    },
                    step=global_step,
                )

    envs.close()