//! FerroFlow: high-performance training and inference for reinforcement learning agents.
//!
//! Status: under active development. Version 0.0.1 reserves the crate namespace.
//! Current contents: analytic Pendulum env, hand-written MLP with manual backprop,
//! and a PPO trainer (see the `ppo` module). GPU backends arrive in later phases.

pub mod backend;
pub mod checkpoint;
pub mod dqn;
pub mod env;
pub mod fpo;
pub mod gen_policy;
#[cfg(feature = "gpu")]
pub mod gpu_backend;
#[cfg(feature = "mujoco")]
pub mod hopper;
pub mod mlp;
pub mod ppo;
pub mod qf3;
pub mod replay;
pub mod sac;
pub mod storage;
pub mod td3;
pub mod telemetry;
pub mod transport;
pub mod vec_env;
pub mod vrpi;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
