"""Replay a PyTorch velocity MLP on the optional Rust CPU runtime."""

import math

import ferroflow as ff
import torch
from torch import nn


class VelocityMLP(nn.Module):
    """Three affine layers and sinusoidal time features in the FlowPolicy layout."""

    def __init__(self, obs_dim, chunk_dim, width):
        super().__init__()
        self.obs_dim = obs_dim
        self.chunk_dim = chunk_dim
        self.width = width
        self.layers = nn.Sequential(
            nn.Linear(chunk_dim + 8 + obs_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, chunk_dim),
        )
        self.register_buffer(
            "freq", torch.exp(-math.log(10000.0) * torch.arange(4) / 4)
        )

    def forward(self, x, t, condition):
        phase = t[:, None] * self.freq * (2 * math.pi)
        features = torch.cat(
            [x.flatten(1), phase.sin(), phase.cos(), condition], dim=-1
        )
        return self.layers(features).reshape_as(x)

    def rust_snapshot(self, batch):
        import ferroflow_lab

        runtime = ferroflow_lab.FlowRuntime(
            self.obs_dim, self.chunk_dim, self.width, batch, 0
        )
        for i, layer in enumerate(self.layers[::2]):
            runtime.set_layer(
                i, layer.weight.detach().numpy(), layer.bias.detach().numpy()
            )
        return runtime


@torch.no_grad()
def main():
    import ferroflow_lab

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = VelocityMLP(64, 256, 64).eval()
    runtime = model.rust_snapshot(8)
    obs = torch.randn(8, 64)
    z = torch.randn(8, 16, 16)
    for solver in ("euler", "heun"):
        result = ff.solve_ode(model, z, obs, solver=solver, return_trace=True)
        actions, info = ferroflow_lab.sample_from_noise(
            runtime, obs, z, method=solver, trace=True
        )
        # The native wheel is time-major. The tensor frontend is batch-major.
        trace = torch.from_numpy(info["states"]).transpose(0, 1)
        torch.testing.assert_close(trace, result.trace, rtol=0, atol=1e-5)
        torch.testing.assert_close(
            torch.from_numpy(actions), result.actions, rtol=0, atol=1e-5
        )
        if result.diagnostics.nfe != info["nfe"]:
            raise AssertionError("NFE mismatch")
        print(
            solver,
            "NFE",
            info["nfe"],
            "max abs error",
            (trace - result.trace).abs().max().item(),
        )


if __name__ == "__main__":
    main()
