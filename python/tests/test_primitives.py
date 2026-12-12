import json
import subprocess
import unittest
from pathlib import Path

import ferroflow as ff
import torch

ROOT = Path(__file__).resolve().parents[2]


def field(x, t, condition):
    return x + t[:, None, None]


def fixture(device="cpu", dtype=torch.float32):
    def tensor(data):
        return torch.tensor(data, device=device, dtype=dtype)

    clean = tensor([[[1.0, -0.5], [2.0, 0.25]]])
    noise = tensor([[[-0.25, 1.0], [0.5, -1.0]]])
    pred = tensor([[[0.25, 0.5], [-1.5, 1.0]]]).requires_grad_()
    mask = torch.tensor([[True, False]], device=device)
    alpha = tensor([0.36])
    x = ff.add_noise(clean, noise, alpha)
    loss = ff.flow_matching_loss(pred, clean, mask, weight=1.5)
    step = ff.transition_log_prob(clean, pred, 0.8)
    ratio = ff.compute_flow_surrogate_ratio(tensor([0.25]), tensor([0.35]))
    return {
        "add_noise": x,
        "compute_snr": ff.compute_snr(alpha),
        "predict_x0": ff.predict_x0(x, noise, alpha),
        "score": ff.convert_prediction(x, noise, alpha, "noise", "score"),
        "v": ff.convert_prediction(x, noise, alpha, "noise", "v"),
        "interpolate_path": ff.interpolate_path(noise, clean, 0.3),
        "compute_target_velocity": ff.compute_target_velocity(noise, clean, 0.3),
        "mse": loss,
        "gradient": torch.autograd.grad(loss, pred)[0],
        "masked_reduce": ff.masked_reduce(clean, mask),
        "euler_step": ff.euler_step(clean, pred, 0.25),
        "heun_step": ff.heun_step(field, clean, 0.25, 0.25),
        "ddim_step": ff.ddim_step(clean, pred, alpha, 0.75),
        "ddpm_step": ff.ddpm_step(clean, pred, alpha, 0.75, noise),
        "transition_log_prob": step,
        "path_log_prob": ff.path_log_prob(tensor([-0.5]), torch.stack((step, step), 1)),
        "compute_flow_surrogate_ratio": ratio,
        "ppo_clip_loss": ff.ppo_clip_loss(ratio, tensor([2.0])),
    }


class Primitives(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_rust(self):
        raw = subprocess.check_output(
            [
                "cargo",
                "run",
                "--quiet",
                "--locked",
                "-p",
                "gen-reference",
                "--example",
                "torch_parity",
            ],
            cwd=ROOT,
            text=True,
        )
        rust = {
            name: torch.tensor(json.loads(value)).flatten()
            for name, value in (line.split(" ", 1) for line in raw.splitlines())
        }
        actual = fixture()
        self.assertEqual(actual.keys(), rust.keys())
        errors = {
            k: (v.detach().flatten() - rust[k]).abs().max().item()
            for k, v in actual.items()
        }
        print("FP32 parity", errors)
        for k, value in errors.items():
            self.assertLessEqual(value, 1e-5, k)

    def test_precision(self):
        reference = fixture()
        for dtype, tol in [(torch.float16, 0.004), (torch.bfloat16, 0.025)]:
            for name, y in fixture(dtype=dtype).items():
                self.assertIn(y.dtype, (dtype, torch.float32))
                torch.testing.assert_close(
                    y.float(), reference[name], atol=tol, rtol=tol
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            reference = fixture(dtype=dtype)
            for key, y in fixture("cuda", dtype).items():
                self.assertTrue(y.is_cuda)
                torch.testing.assert_close(y.cpu(), reference[key])
        self.assertTrue(ff.sample_timesteps(8, device="cuda").is_cuda)
        self.assertTrue(ff.sample_noise(torch.empty(8, device="cuda")).is_cuda)

    def test_distributions(self):
        for dist, expected, params in [
            ("uniform", 0.5, {}),
            ("beta", 0.4, {"alpha": 2.0, "beta": 3.0}),
            ("logit_normal", 0.5, {}),
            ("importance", 0.5, {"masses": torch.tensor([1.0, 4.0])}),
        ]:

            def draw(dist=dist, params=params):
                return ff.sample_timesteps(
                    20000,
                    dist,
                    generator=torch.Generator().manual_seed(7),
                    return_weights=True,
                    **params,
                )

            t, w = draw()
            self.assertTrue(torch.equal(t, draw()[0]))
            self.assertLess(abs((t * w).mean().item() - expected), 0.015)
        a = ff.sample_noise(
            torch.empty(20000), generator=torch.Generator().manual_seed(4)
        )
        self.assertTrue(
            torch.equal(
                a, ff.sample_noise(a, generator=torch.Generator().manual_seed(4))
            )
        )
        self.assertLess(abs(a.std().item() - 1), 0.02)

    def test_custom_path_and_noise(self):
        def quadratic(t):
            return t.square(), 1 - t.square(), 2 * t, -2 * t

        clean = torch.ones(2, 2, 1)
        z = ff.sample_noise(
            clean, distribution=lambda x, generator: torch.zeros_like(x)
        )
        t = torch.tensor([0.25, 0.5])
        out = ff.interpolate_path(z, clean, t, path=quadratic)
        target = ff.compute_target_velocity(z, clean, t, path=quadratic)
        torch.testing.assert_close(out[:, 0, 0], t.square())
        torch.testing.assert_close(target[:, 0, 0], 2 * t)
        self.assertEqual(ff.masked_reduce(out, reduction="none").shape, clean.shape)
        self.assertEqual(ff.masked_reduce(out, reduction="sum"), out.sum())

    def test_compile_random(self):
        def draws(x):
            return ff.sample_noise(x), ff.sample_timesteps(x.shape[0], device=x.device)

        noise, t = torch.compile(draws, fullgraph=True)(torch.ones(16, 2, 3))
        self.assertEqual(noise.shape, (16, 2, 3))
        self.assertTrue(((t >= 0) & (t <= 1)).all())

    def test_gradients(self):
        def variable(shape):
            return torch.rand(shape, dtype=torch.float64, requires_grad=True)

        x, z = variable((2, 2, 2)), variable((2, 2, 2))
        t = torch.tensor([0.2, 0.5], dtype=torch.float64, requires_grad=True)

        def check(fn, *args):
            self.assertTrue(torch.autograd.gradcheck(fn, args, fast_mode=True))

        check(ff.add_noise, x, z, t)
        check(ff.compute_snr, t)
        check(ff.predict_x0, x, z, t)
        check(lambda a, b, c: ff.convert_prediction(a, b, c, "v", "score"), x, z, t)
        check(ff.interpolate_path, z, x, t)
        check(lambda a, b: ff.compute_target_velocity(a, b, t), z, x)
        mask = torch.tensor([[True, False], [True, True]])
        check(lambda p: ff.masked_reduce(p, mask), x)
        for fn in (ff.diffusion_loss, ff.consistency_loss, ff.flow_matching_loss):
            check(lambda p, fn=fn: fn(p, z, mask, weight=t), x)
        check(ff.euler_step, x, z, t)
        check(lambda a, b: ff.heun_step(field, a, b, 0.1), x, t)
        check(lambda a, b, c: ff.ddim_step(a, b, c, 0.9), x, z, t)
        check(
            lambda a, b, c, d: ff.ddpm_step(a, b, c, 0.9, d), x, z, t, variable(x.shape)
        )
        check(ff.transition_log_prob, x, z, t)
        check(ff.path_log_prob, t, variable((2, 3)))
        old = t.detach().clone()
        check(lambda l: ff.compute_flow_surrogate_ratio(l, old), t)
        check(lambda a: ff.ppo_clip_loss(a, t), (t.detach() + 0.65).requires_grad_())

    def test_mask_and_detachment(self):
        p = torch.tensor([[[2.0], [float("nan")]], [[1.0], [3.0]]], requires_grad=True)
        y = torch.zeros_like(p, requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        loss = ff.consistency_loss(p, y, mask, reduction="batch")
        torch.testing.assert_close(loss, torch.tensor([4.0, 5.0]))
        loss.sum().backward()
        self.assertIsNone(y.grad)
        self.assertEqual(p.grad[0, 1].item(), 0.0)
        self.assertTrue(p.grad.isfinite().all())
        old = torch.tensor([0.3], requires_grad=True)
        new = torch.tensor([0.2], requires_grad=True)
        ff.compute_flow_surrogate_ratio(new, old).sum().backward()
        self.assertIsNone(old.grad)
        self.assertLess(new.grad.item(), 0.0)
        clipped = ff.ppo_clip_loss(
            torch.tensor([2.0, 0.5]), torch.tensor([1.0, -1.0]), reduction="none"
        )
        torch.testing.assert_close(clipped, torch.tensor([-1.2, 0.8]))

    def test_domains(self):
        x = torch.ones(2, 2, 2)
        for fn in [
            lambda: ff.add_noise(x, x, 1.1),
            lambda: ff.predict_x0(x, x, 0.0),
            lambda: ff.convert_prediction(x, x, 1.0, "noise", "score"),
            lambda: ff.interpolate_path(x, x, torch.ones(3)),
            lambda: ff.masked_reduce(x, torch.zeros(2, 2, dtype=torch.bool)),
            lambda: ff.transition_log_prob(x, x, 0.0),
            lambda: ff.ddim_step(x, x, 0.8, 0.5),
            lambda: ff.ddim_step(x, x, 0.2, 0.5, eta=1.0),
            lambda: ff.ppo_clip_loss(torch.ones(2), torch.ones(2, 1)),
            lambda: ff.sample_timesteps(
                1, "importance", masses=torch.tensor([0.0, 1.0]), return_weights=True
            ),
        ]:
            with self.assertRaises(ValueError):
                fn()

    def test_paired_prediction_conversions(self):
        a = torch.tensor([0.16, 0.81])
        clean = torch.randn(2, 3, 4)
        noise = torch.randn_like(clean)
        x = ff.add_noise(clean, noise, a)
        b = (1 - a[:, None, None]).sqrt()
        pairs = {
            "noise": noise,
            "clean": clean,
            "score": -noise / b,
            "v": a[:, None, None].sqrt() * noise - b * clean,
        }
        for source, values in pairs.items():
            for target, expected in pairs.items():
                torch.testing.assert_close(
                    ff.convert_prediction(x, values, a, source, target), expected
                )

    def test_trace(self):
        x = torch.randn(3, 4, 2, requires_grad=True)
        for solver, nfe in [("euler", 4), ("heun", 8)]:
            r = ff.solve_ode(field, x, steps=4, solver=solver, return_trace=True)
            self.assertEqual(r.diagnostics.nfe, nfe)
            self.assertEqual(r.trace.shape, (3, 5, 4, 2))
            self.assertTrue(torch.equal(r.trace[:, 0], x))
            self.assertTrue(torch.equal(r.trace[:, -1], r.actions))
            self.assertTrue(
                torch.equal(
                    ff.solve_ode(field, x, steps=4, solver=solver).actions, r.actions
                )
            )
            self.assertTrue(torch.autograd.grad(r.actions.sum(), x)[0].isfinite().all())

    def test_compile(self):
        def pipeline(z, y, t, mask):
            x = ff.interpolate_path(z, y, t)
            target = ff.compute_target_velocity(z, y, t)
            state = ff.add_noise(y, z, t)
            v = ff.convert_prediction(state, z, t, "noise", "v")
            clean = ff.predict_x0(state, v, t, "v")
            q = ff.ddpm_step(x, z, t, 0.9, y)
            r = ff.ddim_step(q, z, t, 0.9)
            sampled = ff.solve_ode(field, r, steps=2, solver="heun").actions
            cost = ff.flow_matching_loss(sampled, target, mask, reduction="batch")
            ratio = ff.compute_flow_surrogate_ratio(cost, cost.detach())
            logp = ff.transition_log_prob(x, y, 1.0, mask)
            path = ff.path_log_prob(logp, logp[:, None])
            return (
                ff.ppo_clip_loss(ratio, t)
                + path.mean()
                + ff.compute_snr(t).mean()
                + ff.masked_reduce(clean, mask)
                + ff.diffusion_loss(q, y)
                + ff.consistency_loss(x, z)
            )

        z = torch.randn(2, 4, 3, requires_grad=True)
        args = (
            z,
            torch.randn_like(z),
            torch.tensor([0.4, 0.6]),
            torch.tensor([[True, False, True, True]] * 2),
        )
        eager = pipeline(*args)
        compiled = torch.compile(pipeline, fullgraph=True)(*args)
        torch.testing.assert_close(compiled, eager)
        torch.testing.assert_close(
            torch.autograd.grad(compiled, z)[0], torch.autograd.grad(eager, z)[0]
        )


if __name__ == "__main__":
    unittest.main()
