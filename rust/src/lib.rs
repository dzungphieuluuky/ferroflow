//! FerroFlow: high-performance training and inference for reinforcement learning agents.
//!
//! Status: under active development. Version 0.0.1 reserves the crate namespace.
//! Current contents: analytic Pendulum env, hand-written MLP with manual backprop,
//! and a PPO trainer (see the `ppo` module). GPU backends arrive in later phases.

pub mod checkpoint;
pub mod env;
#[cfg(feature = "mujoco")]
pub mod hopper;
pub mod mlp;
pub mod ppo;
pub mod vec_env;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
