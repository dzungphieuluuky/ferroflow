"""Train a conditional velocity MLP on short synthetic action sequences."""

import argparse
from pathlib import Path

import ferroflow as ff
import torch
from torch import nn

HORIZON = 4
DIM = 2
BATCH = 128
STEPS = 6


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HORIZON * DIM + 3, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, HORIZON * DIM),
        )

    def forward(self, x, t, condition):
        features = torch.cat((x.flatten(1), t[:, None], condition), 1)
        return self.net(features).reshape_as(x)


def goal(obs):
    """Two-axis position targets at four ticks. Demonstrations reach 60% of the goal."""
    times = torch.linspace(0.5, 1.0, HORIZON, device=obs.device)
    return obs[:, None, :] * times[None, :, None]


@torch.no_grad()
def score(policy, scale):
    device = next(policy.parameters()).device
    rng = torch.Generator(device=device).manual_seed(123456)
    obs = torch.randn(512, 2, generator=rng, device=device)
    target = scale * goal(obs)
    z = ff.sample_noise(target, generator=rng)
    y = ff.solve_ode(policy, z, obs, steps=STEPS).actions
    return -(y - target).square().mean().item()


def train(seed, device, updates=500):
    torch.manual_seed(seed)
    model = Policy().to(device)
    initial = score(model, 0.6)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(updates):
        obs = torch.randn(BATCH, 2, device=device)
        clean = 0.6 * goal(obs)
        z = ff.sample_noise(clean)
        t = ff.sample_timesteps(BATCH, device=device)
        x = ff.interpolate_path(z, clean, t)
        velocity = ff.compute_target_velocity(z, clean, t)
        loss = ff.flow_matching_loss(model(x, t, obs), velocity)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    final = score(model, 0.6)
    print(f"BC seed={seed} before={initial:.7f} after={final:.7f}")
    if not final > initial:
        raise RuntimeError("BC learning gate failed")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/runs/torch-bc/policy.pt")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = train(args.seed, args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(policy.state_dict(), args.output)
