"""Noise-to-data flow paths and cumulative-alpha diffusion schedules."""

import torch

from ._tensor import actions, floating, promote, scalar, valid_value


def _linear(t):
    return t, 1 - t, torch.ones_like(t), -torch.ones_like(t)


def interpolate_path(noise, clean, t, *, path=_linear):
    """A custom schedule returns a,b,da/dt,db/dt on broadcastable times."""
    actions(noise, clean)
    z = promote(noise)
    time = scalar(t, z)
    if path is _linear:
        return torch.lerp(z, promote(clean), time).to(clean.dtype)
    a, b, _, _ = path(time)
    return (a * promote(clean) + b * z).to(clean.dtype)


def compute_target_velocity(noise, clean, t, *, path=_linear):
    actions(noise, clean)
    if path is _linear:
        scalar(t, noise)
        return clean - noise
    z = promote(noise)
    _, _, da, db = path(scalar(t, z))
    return (da * promote(clean) + db * z).to(clean.dtype)


def _alpha(alpha_bar, x):
    a = scalar(alpha_bar, x)
    return valid_value(a, (a >= 0) & (a <= 1), "alpha_bar must lie in [0,1]")


def add_noise(clean, noise, alpha_bar):
    actions(clean, noise)
    x = promote(clean)
    a = _alpha(alpha_bar, x)
    return (a.sqrt() * x + (1 - a).sqrt() * promote(noise)).to(clean.dtype)


def compute_snr(alpha_bar):
    floating(alpha_bar)
    a = promote(alpha_bar)
    a = valid_value(a, (a >= 0) & (a <= 1), "alpha_bar must lie in [0,1]")
    return a / (1 - a)


def _coeff(kind, a, b):
    if kind == "clean":
        return 1.0, 0.0
    if kind == "noise":
        return 0.0, 1.0
    if kind == "score":
        return 0.0, -1 / valid_value(b, b > 0, "score undefined at zero noise")
    if kind == "v":
        return -b, a
    raise ValueError("expected clean, noise, score or v")


def convert_prediction(x, prediction, alpha_bar, source, target):
    """Convert a variance-preserving diffusion prediction. v = a*noise - b*clean."""
    actions(x, prediction)
    state = promote(x)
    ab = _alpha(alpha_bar, state)
    a, b = ab.sqrt(), (1 - ab).sqrt()
    c, d = _coeff(source, a, b)
    e, f = _coeff(target, a, b)
    if source == target:
        return (
            prediction
            if source != "score"
            else valid_value(prediction, b > 0, "score undefined")
        )
    if source in ("noise", "score") and target in ("noise", "score"):
        return (promote(prediction) * (f / d)).to(x.dtype)
    det = a * d - b * c
    det = valid_value(det, det != 0, "singular prediction conversion")
    y = ((e * d - f * c) * state + (a * f - b * e) * promote(prediction)) / det
    return y.to(x.dtype)


def predict_x0(x, prediction, alpha_bar, source="noise"):
    return convert_prediction(x, prediction, alpha_bar, source, "clean")
