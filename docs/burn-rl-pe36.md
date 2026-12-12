# PE-36: environment-driven generative RL

The native crate owns environment resets, rollout storage, terminal/timeout semantics, GAE, external random draws, cached FPO++ old CFM losses, minibatch order, advantage normalization and learning-rate schedule. The backend owns actor/critic forward passes, frozen old-policy inference where required, gradient calculation, joint clipping and Adam.

Preserve legacy native entry-point budget behavior. New external-backend entry points require a positive exact number of full rollouts; reject invalid budgets before collecting transitions. Start with FPO++ (including grouped MC, ASPO/PPO/SPO, squared-error/sqrt(action_dim) reduction and asymmetric clamps). Keep raw flow actions in the objective, clipping and scaling only at the environment boundary. Critic uses the native activation and half-squared value objective. Native Adam epsilon is 1e-5, with shared update counter and combined actor/critic norm clipping. No hidden parameter initialization or RNG changes.

Stage A: same-source native driver extraction, compare fixed native probe traces against Bprev. Stage B: optional Burn adapter, fixed input/gradient/optimizer fixtures and environment smoke on CPU. Stage C: WGPU hardware parity and matched learning/throughput screen. Full independent learning and formal sustained performance gates remain separate.

## Shared driver screen

Twelve fixed native Pendulum probes (seeds 1 and 4; FPO and FPO++; PPO, SPO and ASPO; grouped Monte Carlo targets; partial minibatches; episode timeouts) reproduced all 288 minibatch and model/optimizer state trace hashes and 12 final return bit patterns. The temporary gradient-access instrumentation was removed before production testing. Artifacts: `/run/media/dung-pham/DATA/personal/ferroflow-pe36/artifacts/runs/pe36-shared-driver-1797083534`. Native preservation only; Burn integration and learning acceptance remain open.

## Device-resident FPO++ objective

The opt-in gen-burn rl feature provides grouped FPO++ loss with explicit native clamp and tie derivatives. CPU scalar-oracle tests cover 27 grouped MC configurations and three boundary cases, all three surrogates, MC groups 1/2/4, action dimensions 1/3/6, detached targets and asymmetric clamps. Absolute FP32 tolerance 1e-5. The test-only iterator lint was fixed without changing arithmetic. Optional CPU tests and default workspace checks pass. Artifacts: `/run/media/dung-pham/DATA/personal/ferroflow-pe36/artifacts/runs/pe36-burn-objective-1797084222`. Full network gradient, optimizer, WGPU and environment learning checks remain open.

## Full CPU actor-critic adapter

BurnFpoBackend imports the native actor/critic initialization, runs external-noise Euler integration, caches matching FPO++ CFM losses through the shared collector, and performs device-resident autodiff, joint actor/critic norm clipping and persistent Adam. The critic reproduces native Pade forward and explicit backward semantics. CPU tests compare 18 consecutive updates across all surrogates and clipped/unclipped modes, including every actor and critic gradient and updated parameter, at FP32 absolute tolerance 1e-5. A real vectorized Pendulum smoke executes 256 transitions and 12 updates, including timeouts and partial minibatches. Artifacts: `/run/media/dung-pham/DATA/personal/ferroflow-pe36/artifacts/runs/pe36-burn-backend-1797084568`. FPO without ++ is explicitly unsupported; host rollout transfers remain. WGPU and long-run learning acceptance pending.

## WGPU hardware smoke

The opt-in WGPU backend passed the same 18 fixed-batch actor/critic gradient and Adam parameter parity checks at the preregistered 1e-4 tolerance and completed 256 actual vectorized Pendulum transitions with 12 updates. See `/run/media/dung-pham/DATA/personal/ferroflow-pe36/artifacts/runs/pe36-burn-wgpu-1797084671` for hardware fingerprint, exact command, input hashes, raw comparisons and numerical summary. This is hardware correctness evidence, not a throughput or long-run learning claim.

## Phase diagnosis protocol (preregistered)

Compare native, Burn Flex and integrated WGPU with the same shared FPO++ driver, seed 42, Pendulum horizon 200, 16/64 parallel lanes, 64 steps per rollout, minibatch 256, two epochs, MC 8/group 2, width 64, Euler K=10 and learning rate 0.002. Run four complete rollouts in each independent process; report the first separately as startup and the remaining three as a diagnostic window. Time sampling, critic predictions, old CFM loss evaluation, completed updates (fenced mode), explicit boundary synchronization and residual driver work. WGPU 64-lane unfenced control preserves ordinary update execution; its individual phase times may attribute earlier queued GPU work to a later readback/fence, so only total completed wall time is comparable to fenced execution. No learning acceptance or formal speedup claim: one seed and one process per case, short warmup, no confidence intervals. All models and algorithm semantics are unchanged.

## Phase diagnosis results (EXP-030)

| Backend | Envs | Per-update fence | Transitions/s | vs native |
|---|---:|---|---:|---:|
| native | 16 | fenced | 9995.54 | 1.0000x |
| flex | 16 | fenced | 13677.25 | 1.3683x |
| wgpu | 16 | fenced | 2472.30 | 0.2473x |
| native | 64 | fenced | 9792.94 | 1.0000x |
| flex | 64 | fenced | 14712.20 | 1.5023x |
| wgpu | 64 | fenced | 5995.43 | 0.6122x |
| wgpu | 64 | unfenced | 6567.97 | 0.6707x |

Flex updates dominate 65.87% of 64-lane training time. WGPU fenced updates take 52.32%, and sampling plus critic predictions take 39.17%. Removing per-update fencing yields a 9.55% throughput increase for the single 64-lane WGPU diagnostic. Flex is the leading experimental CPU candidate, not a new default. No formal speedup, non-inferiority or release claim: one process and one seed per case, sub-three-second measurement windows, short warmup, no confidence intervals.

Artifacts: `artifacts/runs/pe36-phase-profile-1797084927`.

## Matched learning screen (preregistered)

Use the 64-lane diagnostic configuration unchanged: analytic Pendulum horizon 200, ASPO FPO++, width 64, K=10, MC=8/group=2, rollout 64, minibatch 256, two epochs, lr=0.002. Five independent training seeds 1-5, balanced backend order as recorded in scripts/pe36_learning.py. Each run collects exactly 204800 transitions and 1600 updates. Evaluate at zero and every 20480 transitions using 30 held-out reset seeds 100001-100030 and independent noise seeds 200001-200030. All snapshots are imported into the same native VelocityNet evaluator; stochastic Euler noise, bounds, raw rewards and episode horizon are identical. Initial actor snapshots and per-episode returns must match exactly across backends for each training seed. Save all snapshots, per-episode returns, timing and exact commands. Check finite parameters at each evaluation; native optimizer state also checked, Burn optimizer moments not independently inspected. Primary learning gate: paired mean final return difference 95% seed-bootstrap lower bound >= negative 5% of the analytic worst-case episode return magnitude (approximately 16.27 points), and positive median learning gains for both reference and candidate. AUC, target -40 first attained and censoring, and completed training throughput are secondary diagnostics. The return scale and target are experimental choices fixed before running. A short two-episode/8192-transition smoke verifies the harness only. This is not the full MuJoCo W7 or a formal sustained performance acceptance test; no promotion or release claim.

## Independent learning results (EXP-031)

All 15 runs completed: 3,072,000 transitions, 24,000 optimizer updates, 165 actor snapshots and 4,950 held-out episodes. Reparsed all raw logs and snapshots; initial actor and episode results match across backends per seed.

| Backend | Median speedup | Speedup 95% CI | Mean return difference | Return difference 95% CI | Learning screen |
|---|---:|---|---:|---|---|
| flex | 1.4096x | [1.347720234533666, 1.6047972349007544] | -2.2409 | [-4.205132118600005, -1.0734809937999956] | PASS_SCREEN |
| wgpu | 0.5934x | [0.5312408812054669, 0.6744620299566503] | -2.4408 | [-4.580582711, -0.385084464199997] | PASS_SCREEN |

Both candidates pass the fixed 16.2736-point non-inferiority screen and show positive median gains, but their mean final returns are below native. No run reached the -40 target. Analytic Pendulum only; MuJoCo W7, optimizer-state parity, sustained performance and release gates remain outstanding. Flex is the leading experimental CPU candidate. WGPU is the target of PE-37 optimization.

Artifacts: `artifacts/runs/pe36-learning-1797085622`.
