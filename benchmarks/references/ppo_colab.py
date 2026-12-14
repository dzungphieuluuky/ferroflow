"""Colab-only driver for external Python reference policies. Rust scores the exports."""
import os
os.environ.update(WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", TQDM_DISABLE="1", TF_CPP_MIN_LOG_LEVEL="3")
import hashlib
import math
from pathlib import Path
import sys
import time
import gymnasium as gym
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HASH = {
    "leanrl": "05959dff3490356aca30b3fbc5b5a4a5940da092cf1e4bd4f73bc936702eaa1b",
    "cleanrl": "326dd8678bf9cc51abec833eb551ef2409a3804d604b689e1f0a084eca41f655",
    "sb3": "623622a6edaaf64e07be8eb51ee7512577be06051ce8563e0862568322e767bb",
}

class Stats:
    def __init__(self):
        self.n, self.mean, self.var = 1e-4, 0., 1.
        self.steps = 0

    def normalize(self, discounted, reward):
        self.steps += 1
        self.n += 1
        delta = discounted - self.mean
        self.mean += delta / self.n
        self.var = max(1e-8, (self.var * (self.n - 1) + delta * (discounted - self.mean)) / self.n)
        return max(-10., min(10., reward / (math.sqrt(self.var) + 1e-8)))

class Pendulum(gym.Env):
    observation_space = gym.spaces.Box(-1., 1., (3,), dtype=np.float32)
    action_space = gym.spaces.Box(-2., 2., (1,), dtype=np.float32)

    def __init__(self, stats, seed):
        self.stats, self.rng = stats, np.random.default_rng(seed)

    def observe(self):
        return np.array([math.cos(self.theta), math.sin(self.theta), self.omega / 8], np.float32)

    def reset(self, *, seed=None, options=None):
        self.theta = self.rng.uniform(-math.pi, math.pi)
        self.omega = self.rng.uniform(-1., 1.)
        self.t, self.ret = 0, 0.
        return self.observe(), {}

    def step(self, action):
        u = float(action[0])
        assert math.isfinite(u)
        u = min(2., max(-2., u))
        self.omega = min(8., max(-8., self.omega + (15.*math.sin(self.theta) + 3.*u)*.05))
        self.theta = (self.theta + self.omega*.05 + math.pi) % (2*math.pi) - math.pi
        self.t += 1
        r = -.1*(self.theta**2 + .1*self.omega**2 + .001*u*u)
        self.ret = .99*self.ret + r
        return self.observe(), self.stats.normalize(self.ret, r), False, self.t == 200, {}

def upstream(name, seed, stats, steps):
    # Replace only environment construction and CLI argument parsing in the two scripts.
    path = Path("lean.py" if name == "leanrl" else "clean.py")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH[name]
    source = path.read_text()
    if name == "leanrl":
        # TensorDict 0.15 re-enables gradients on inference parameters.
        source = source.replace("agent_inference_p.to_module(agent_inference)",
            "agent_inference_p.to_module(agent_inference)\n"
            "    assert all(a.data_ptr() == b.data_ptr() for a,b in zip(agent.parameters(), agent_inference.parameters()))\n"
            "    agent_inference.requires_grad_(False)\n"
            "    assert all(a.requires_grad for a in agent.parameters())")
    start = source.index("    envs = gym.vector.SyncVectorEnv(")
    end = source.index("\n    )", start) + len("\n    )")
    source = source[:start] + "    envs = reference_env" + source[end:]
    envs = gym.vector.SyncVectorEnv(
        [lambda i=i: Pendulum(stats, seed+i) for i in range(8)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    def args(cls):
        return cls(seed=seed, cuda=False, env_id="FerroFlowPendulum", total_timesteps=steps,
                   learning_rate=.0005, num_envs=8, num_steps=128, num_minibatches=16,
                   update_epochs=10, clip_vloss=False, target_kl=.02)
    source = source.replace("args = tyro.cli(Args)", "args = reference_args(Args)")
    ns = dict(__name__="__main__", __file__=str(path), reference_args=args, reference_env=envs)
    exec(compile(source, str(path), "exec"), ns)
    agent = ns["agent"]
    assert ns["global_step"] == steps
    return agent.actor_mean, agent.actor_logstd, ns["optimizer"]

def sb3(seed, stats, steps):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import inspect
    assert hashlib.sha256(Path(inspect.getfile(PPO)).read_bytes()).hexdigest() == HASH["sb3"]
    env = DummyVecEnv([lambda i=i: Pendulum(stats, seed+i) for i in range(8)])
    # SB3 schedules run after collection. Offset by one rollout to align the first and last LR.
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=128, batch_size=64,
                learning_rate=lambda progress: .0005*min(1., progress+1024/steps),
                n_epochs=10, gamma=.99, gae_lambda=.95, target_kl=.02, vf_coef=.5)
    model.learn(steps)
    assert model.num_timesteps == steps
    policy = model.policy
    env.close()
    return torch.nn.Sequential(policy.mlp_extractor.policy_net, policy.action_net), policy.log_std, policy.optimizer

def train(name, seed, steps):
    dest = Path(f"out/{name}-{seed}-{steps}.bin")
    if dest.exists():
        assert dest.stat().st_size == 4482*4
        return
    start = time.monotonic()
    stats = Stats()
    net, logstd, opt = sb3(seed, stats, steps) if name == "sb3" else upstream(name, seed, stats, steps)
    assert stats.steps == steps
    tensors = list(net.parameters()) + [logstd]
    assert [x.numel() for x in tensors] == [192,64,4096,64,64,1,1]
    weights = torch.cat([p.detach().flatten() for p in tensors])
    assert torch.isfinite(weights).all()
    updates = int(next(iter(opt.state.values()))["step"])
    assert steps//64 <= updates <= (steps//64)*10
    tmp = dest.with_suffix(".tmp")
    weights.numpy().astype("<f4").tofile(tmp)
    tmp.replace(dest)
    print("DONE", name, seed, steps, updates, round(time.monotonic()-start, 2),flush=True)

if __name__ == "__main__":
    for job in sys.argv[1:]:
        name,seed,steps = job.split(":")
        train(name,int(seed),int(steps))
