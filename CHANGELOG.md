# Changelog

All notable changes to FerroFlow are documented in this file.

## [0.0.1] - Unreleased

### Added
- Native pure-Rust CPU trainers (`ferroflow`): DQN, PPO, TD3, SAC, FPO, FPO++, QF3, and VRPI, with vectorized environments and optional MuJoCo (`--features mujoco`) and GEMM (`--features gemm`) support.
- Backend-agnostic Burn 0.22 training and rollout adapters (`gen-burn`) supporting Flex CPU, WGPU, Vulkan, ROCm, CUDA, and Metal, including FPO++, PPO, PPG, Recurrent PPO, DDPG, HER, C51, QDagger, RND, and TQC.
- Generative robotics math and reference crates (`gen-core`, `gen-data`, `gen-objectives`, `gen-samplers`, `gen-guidance`, `gen-distill`, `gen-control`, `gen-eval`, `gen-reference`).
- Low-latency continuous-batching inference runtime (`ferroflow-runtime`) and portable kernels (`ferroflow-kernels`) with FFIF checkpoint export/import.
- Developer benchmark and verification CLI (`xtask`) and GitHub Actions CI workflows.
