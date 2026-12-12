"""Fine-tune the BC checkpoint using a matched-loss flow surrogate."""

import argparse
from pathlib import Path

import ferroflow as ff
import torch
from flow_bc import BATCH, STEPS, Policy, goal, score


def finetune(model, seed, updates=150, draws=8):
    torch.manual_seed(seed + 1000)
    device = next(model.parameters()).device
    initial = score(model, 1.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.0003)
    for _ in range(updates):
        with torch.no_grad():
            # Compare four stochastic actions under each observation. Global
            # normalization confounds action quality with target magnitude.
            obs = torch.randn(BATCH // 4, 2, device=device).repeat_interleave(4, 0)
            target = goal(obs)
            action = ff.solve_ode(
                model, ff.sample_noise(target), obs, steps=STEPS
            ).actions
            reward = -(action - target).square().mean((1, 2))
            group = reward.reshape(-1, 4)
            advantage = (group - group.mean(1, keepdim=True)).reshape(-1)
            advantage = advantage / (advantage.std() + 1e-6)
            clean = action.repeat_interleave(draws, 0)
            cond = obs.repeat_interleave(draws, 0)
            z = ff.sample_noise(clean)
            t = ff.sample_timesteps(BATCH * draws, device=device)
            x = ff.interpolate_path(z, clean, t)
            v = ff.compute_target_velocity(z, clean, t)

        def per_action(x=x, t=t, cond=cond, v=v):
            losses = ff.flow_matching_loss(model(x, t, cond), v, reduction="batch")
            return losses.view(BATCH, draws).mean(1)

        # Both epochs reuse the rollout policy's detached loss and identical draws.
        with torch.no_grad():
            old = per_action()
        for _ in range(2):
            ratio = ff.compute_flow_surrogate_ratio(per_action(), old)
            loss = ff.ppo_clip_loss(ratio, advantage)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    final = score(model, 1.0)
    print(f"FPO seed={seed} before={initial:.7f} after={final:.7f}")
    if not final > initial:
        raise RuntimeError("FPO learning gate failed")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/runs/torch-bc/policy.pt")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/runs/torch-fpo/policy.pt")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Policy().to(args.device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    )
    finetune(model, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
