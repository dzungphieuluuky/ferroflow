# Changelog

## [0.0.1] - Unreleased

### Added

- Native Rust trainers for DQN, PPO, TD3, SAC, FPO and FPO++, with optional MuJoCo support.
- Burn training on CPU and GPU for PPO, TQC and FPO++.
- Continuous batching for inference and FFIF checkpoint import and export.
- KL-adaptive PPO learning rates (`--desired-kl`) and support for privileged critic observations.

### Changed

- Made LayerNorm and ELU the default for native MLPs.
- Added asynchronous rollouts, parallel critic updates and runtime AVX-512 or AVX2 dispatch.
- Moved Burn TQC sorting and gradient clipping onto the device.

### Fixed

- Corrected PPO rollout accounting and tightened checkpoint validation.
- Preserved completed benchmark trials and added checks for mismatched comparison inputs.

### Removed

- Removed native QF3 and VRPI, prototype Burn trainers and nine unused research crates. DDIM remains available through the runtime’s `diffusion` feature.
