//! FerroFlow: high-performance training and inference for reinforcement learning agents.
//!
//! Status: under active development. Version 0.0.1 reserves the crate namespace.
//! CPU trainers use analytic environments and manual backpropagation.
//! Optional MuJoCo simulation is enabled via the `mujoco` feature;
//! backend-agnostic CPU/GPU training lives in `gen-burn`.

pub mod backend;
pub mod checkpoint;
mod collector;
mod critics;
pub mod dqn;
pub mod env;
pub mod evaluation;
pub mod fpo;
pub mod gen_policy;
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
