"""Colab-only fixed observations for the pinned external PPO actors."""
from reference import Pendulum, Stats, gym, np, torch, Path
import clean
import lean
from stable_baselines3 import PPO

env = gym.vector.SyncVectorEnv([lambda: Pendulum(Stats(), 1)])
model = PPO("MlpPolicy", Pendulum(Stats(), 1), device="cpu")
actors = {
    "leanrl": lean.Agent(3, 1).actor_mean,
    "cleanrl": clean.Agent(env).actor_mean,
    "sb3": torch.nn.Sequential(model.policy.mlp_extractor.policy_net, model.policy.action_net),
}
obs = torch.tensor([[1., 0., 0.], [0., 1., -.5], [-1., 0., 1.], [0., -1., .25]])
with torch.no_grad():
    for name, actor in actors.items():
        for seed in range(201, 211):
            path = Path(f"out/{name}-{seed}-102400.bin")
            params = torch.from_numpy(np.fromfile(path, dtype="<f4"))
            torch.nn.utils.vector_to_parameters(params[:-1], actor.parameters())
            output = actor(obs).flatten()
            assert torch.isfinite(output).all()
            path.with_suffix(".probe").write_text(" ".join(map(str, output.tolist())))
