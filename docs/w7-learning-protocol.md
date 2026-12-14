# PE-35: Preregistered W7 learning screen

Frozen before inspecting full learning results. Compare the default native CPU implementation and optional single-threaded matrixmultiply GEMM at identical PPO settings, using the same executable source and locked dependencies. Both use native release flags. Run sequentially, alternate AB/BA order by seed, and record all results including failed runs. Do not select seeds after observing returns.

## Training

- MuJoCo HalfCheetah with repository half_cheetah.xml; hash XML and actual shared library.
- Training seeds: 1, 2, 3, 4, 5.
- Exactly 1,000,000 environment transitions per arm and seed; 64 environments, rollout 128, minibatch 256, maximum 4 epochs, parallel simulator stepping.
- Gaussian PPO with existing defaults: lr=3e-4, gamma=.99, GAE lambda=.95, clip=.2, value coefficient=.5, entropy coefficient=0, gradient norm=.5, reward normalization enabled, target KL=.02, value clipping disabled, linear learning-rate decay.
- Partial final rollout: nine steps per environment after 122 full rollouts. No extra training transitions.
- Record actual optimizer update count because the existing KL early-stop rule may produce different counts across arms.

## Evaluation

- Separate environment and RNG, reset individually with seeds 100001 through 100030 at each evaluation point.
- Deterministic raw Gaussian policy mean, clipped to environment action bounds. Unnormalized episodic return. Stop at environment termination/truncation or 1000 steps; report flags and actual episode length.
- Evaluate initialization, first completed update at or after each 100000-transition milestone, and the final update. No checkpoint selection or evaluation-based training changes.
- Record all 30 episode returns, checkpoint hashes, actual transition count, optimizer updates, training elapsed time, evaluation time and checkpoint serialization time.
- Training timing excludes observer work, environment construction and initialization. Report process wall time separately. Observer checks finite weights and optimizer state after each rollout update.

## Analysis

- Primary metric: mean final return over 30 episodes per training seed. Pair by training seed. Preregister a 50-point non-inferiority margin on a fixed 1000-return-point reference scale; neither number is an established benchmark standard.
- Paired seed-level bootstrap 95% CI of mean candidate-minus-baseline final return. Require lower bound >= -50 for screening non-inferiority. Also report raw seed differences, median and IQR. Five seeds are insufficient for release claims; report sensitivity to individual seed pairs.
- Require positive median final-minus-initial evaluation return separately for each arm to establish learning progress. Non-inferiority alone does not establish useful learning.
- Secondary: trapezoidal return AUC normalized by the exact interaction budget; training transitions per second; actual optimizer update count; first evaluation reaching return 1000, otherwise censored. Time-to-target is observed only at registered evaluation checkpoints.
- No speedup claim unless uncertainty and workload differences are disclosed. Formal PE-34 regression and ten-seed release learning gates remain open.

## Smoke

Before the full screen, run both arms with seed 1, 8320 training transitions and two evaluation episodes per checkpoint. Smoke verifies environment linking, finite outputs, exact partial rollout, output schema and checkpoint writing only; it is not learning evidence.
