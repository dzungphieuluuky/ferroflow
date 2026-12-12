"""Differentiable robotics primitives. Install with pip install '.[torch]'."""

from .distributions import sample_noise, sample_timesteps
from .objectives import (
    consistency_loss,
    diffusion_loss,
    flow_matching_loss,
    masked_reduce,
)
from .paths import (
    add_noise,
    compute_snr,
    compute_target_velocity,
    convert_prediction,
    interpolate_path,
    predict_x0,
)
from .rl import (
    compute_flow_surrogate_ratio,
    path_log_prob,
    ppo_clip_loss,
    transition_log_prob,
)
from .samplers import ddim_step, ddpm_step, euler_step, heun_step, solve_ode

__all__ = [
    "add_noise",
    "compute_flow_surrogate_ratio",
    "compute_snr",
    "compute_target_velocity",
    "consistency_loss",
    "convert_prediction",
    "ddim_step",
    "ddpm_step",
    "diffusion_loss",
    "euler_step",
    "flow_matching_loss",
    "heun_step",
    "interpolate_path",
    "masked_reduce",
    "path_log_prob",
    "ppo_clip_loss",
    "predict_x0",
    "sample_noise",
    "sample_timesteps",
    "solve_ode",
    "transition_log_prob",
]
