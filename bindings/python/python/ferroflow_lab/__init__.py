"""CPU inference and low-dimensional robotics data interfaces."""
from ._native import flow_matching_loss_into, FlowRuntime, compute_action_jerk, compute_mmd, ppo_clip_loss
import numpy as np


def cpu_tensor(value):
    """Borrow contiguous FP32 CPU memory. Keep the producer alive via NumPy's capsule."""
    if not isinstance(value, np.ndarray):
        if value.__dlpack_device__()[0] != 1:
            raise ValueError("CPU DLPack only. Transfer and synchronize on the producer first.")
        value = np.from_dlpack(value)
    if value.dtype != np.float32 or not value.flags.c_contiguous:
        raise ValueError("expected contiguous float32")
    return value


def sample_from_noise(runtime, observation, noise, **config):
    obs, z = cpu_tensor(observation), cpu_tensor(noise)
    actions = np.empty_like(z)
    info = runtime.sample_into(obs, z, actions, **config)
    if "states" in info:
        info["states"] = np.asarray(info["states"], dtype=np.float32).reshape(-1, *z.shape)
    return actions, info


def openpi_sample(policy, observation, noise):
    """Pass through native arrays and preserve the producer's device semantics."""
    result = policy.infer(observation, noise=noise)
    return result["actions"]


def _episode(obs, action, seconds):
    obs = np.ascontiguousarray(obs, dtype=np.float32)
    action = np.ascontiguousarray(action, dtype=np.float32)
    seconds = np.asarray(seconds, dtype=np.float64)
    if (obs.ndim != 2 or action.ndim != 2 or len(obs) != len(action)
            or not len(obs) or seconds.shape != (len(obs),)
            or not np.all(np.isfinite(seconds)) or not np.all(np.diff(seconds) > 0)):
        raise ValueError("invalid episode dimensions or time order")
    return {"observations": obs, "actions": action, "timestamp_s": seconds}


def lerobot(root, state="observation.state", action="action"):
    """Iterate episode-sorted LeRobot Parquet shards, including split episodes."""
    from pathlib import Path
    import pyarrow.parquet as pq

    keys = ["episode_index", "timestamp", state, action]
    current, obs, acts, times = None, [], [], []
    paths = sorted((Path(root) / "data").rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError("missing LeRobot data shards")
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=keys):
            data = batch.to_pydict()
            for idx, t, x, u in zip(*(data[k] for k in keys)):
                if current is not None and idx != current:
                    if idx < current:
                        raise ValueError("expected ordered episode indices")
                    yield _episode(obs, acts, times)
                    obs, acts, times = [], [], []
                current = idx
                obs.append(x)
                acts.append(u)
                times.append(t)
    if times:
        yield _episode(obs, acts, times)


def robomimic(path, observation_keys, hz):
    import h5py

    with h5py.File(path, "r") as src:
        for name in sorted(src["data"], key=lambda s: int(s.split("_")[-1])):
            demo = src["data"][name]
            obs = np.concatenate([demo["obs"][k][:] for k in observation_keys], axis=1)
            yield _episode(obs, demo["actions"][:], np.arange(len(obs)) / hz)


def offline_episodes(dataset, hz):
    """D4RL-style aligned transitions, split on terminals and timeouts."""
    obs, acts = dataset["observations"], dataset["actions"]
    done = np.asarray(dataset["terminals"], dtype=bool).reshape(-1)
    timeout = np.asarray(dataset.get("timeouts", np.zeros_like(done)), dtype=bool).reshape(-1)
    if not (len(obs) == len(acts) == len(done) == len(timeout)) or hz <= 0:
        raise ValueError("misaligned offline dataset or invalid rate")
    start = 0
    for end in np.flatnonzero(done | timeout) + 1:
        yield _episode(obs[start:end], acts[start:end], np.arange(end-start) / hz)
        start = end
    if start < len(obs):
        yield _episode(obs[start:], acts[start:], np.arange(len(obs)-start) / hz)
