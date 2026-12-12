"""Run after installing the wheel and datasets extra."""
import gc
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import ferroflow_lab as ff


class Borrow:
    def __init__(self, a):
        self.a = a

    def __dlpack_device__(self):
        return self.a.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        return self.a.__dlpack__(**kwargs)


def test_runtime():
    r = ff.FlowRuntime(3, 8, 16, 8, 42)
    z = np.random.default_rng(1).standard_normal((8, 4, 2), dtype=np.float32)
    obs = np.ones((8, 3), dtype=np.float32)
    view = ff.cpu_tensor(Borrow(z))
    assert np.shares_memory(z, view)
    del z
    gc.collect()
    y, info = ff.sample_from_noise(r, obs, view, trace=True)
    np.testing.assert_array_equal(info["states"][0], view)
    np.testing.assert_array_equal(info["states"][-1], y)
    for method, nfe in [("euler", 8), ("heun", 16), ("rk4", 32), ("adaptive", None)]:
        out = np.empty_like(view)
        d = r.sample_into(obs, view, out, method=method)
        assert np.isfinite(out).all()
        if nfe:
            assert d["nfe"] == nfe
        else:
            assert d["error"] is not None
        if method == "euler":
            np.testing.assert_array_equal(out, y)
    g = np.empty_like(y)
    r.noise_vjp(obs, view, 8, np.ones_like(y), g)
    h = np.zeros_like(y)
    h[0, 0, 0] = 0.001
    a = ff.sample_from_noise(r, obs, view + h)[0]
    b = ff.sample_from_noise(r, obs, view - h)[0]
    np.testing.assert_allclose(g[0, 0, 0], (a-b).sum()/0.002, atol=0.002)
    mask = np.ones(y.shape[:2], dtype=bool)
    mask[:, -1] = False
    grad = np.empty_like(y)
    value = ff.flow_matching_loss_into(y, view, mask, grad)
    error = np.where(mask[..., None], y - view, 0.)
    count = mask.sum() * y.shape[-1]
    np.testing.assert_allclose(value, (error**2).sum() / count, rtol=1e-6)
    np.testing.assert_allclose(grad, 2 * error / count, rtol=1e-6)
    assert ff.compute_mmd(y[0], y[0], 1.) == 0
    assert ff.compute_action_jerk(obs, 0.02) == 0
    assert ff.ppo_clip_loss(1., 2., 0.2) == (-2., -2.)
    try:
        r.sample_into(obs, view, y, method="rk4", max_nfe=1)
    except ValueError:
        pass
    else:
        raise AssertionError("NFE budget ignored")


def test_data():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        for i, (ids, ts) in enumerate([([0, 0], [0, 1]), ([0, 1], [2, 0])]):
            pq.write_table(pa.table({"episode_index": ids, "timestamp": ts,
                                    "observation.state": [[1], [2]], "action": [[2], [3]]}),
                           root / "data" / f"{i}.parquet")
        assert [len(x["actions"]) for x in ff.lerobot(root)] == [3, 1]
        with h5py.File(root / "d.h5", "w") as h:
            h["data/demo_0/obs/state"] = [[1], [2]]
            h["data/demo_0/actions"] = [[3], [4]]
        demo = next(ff.robomimic(root / "d.h5", ["state"], 20))
        assert demo["timestamp_s"][1] == 0.05
        demo.update(terminals=[False, True], timeouts=[True, False])
        assert len(list(ff.offline_episodes(demo, 20))) == 2


if __name__ == "__main__":
    test_runtime()
    test_data()
