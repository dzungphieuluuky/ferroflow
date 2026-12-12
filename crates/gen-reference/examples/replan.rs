//! Simulated 2-tick delay, with a prefix already committed to a controller.
//! Random network weights. Never connect the example directly to hardware.
use ferroflow::{env, gen_policy::FlowPolicy};
use gen_control::{
    async_replan, compute_overlap_mask, slice_execution_horizon, warm_start_chunk, Chunk,
};
use gen_core::{sample_noise, Inference, Result, Rng, Shape};
use gen_guidance::inpaint_actions;
use gen_reference::flow::{Flow, Workspace};
use gen_samplers::{Method, SamplingConfig};
fn main() -> Result<()> {
    let model = FlowPolicy::new(&mut env::Rng::new(42), 3, 8, 32);
    let cfg = SamplingConfig::unit(Method::Heun, 4);
    let mut workspace = Workspace::for_method(&model, 1, cfg.method);
    let mut planner = async_replan(move |(start, obs, z): (u64, [f32; 3], [f32; 8])| {
        let mut y = [0.; 8];
        Flow(&model)
            .sample_into(&obs, Shape(1, 4, 2), &z, &cfg, &mut y, &mut workspace)
            .map(|d| (start, y, d))
    });
    let old = Chunk {
        start: 10,
        actions: &[1., 1., 2., 2., 3., 3., 4., 4.],
        valid: &[true; 4],
    };
    let mut z = [0.; 8];
    sample_noise(&mut Rng::new(7), &mut z, Rng::normal);
    planner.request((12, [0.2, 0., 0.1], z)).unwrap();
    // In a controller, poll once per tick, keep executing buffered commands,
    // and discard stale replies. Here time advances independently of wall time.
    println!(
        "already executed {:?}",
        slice_execution_horizon(old.actions, old.valid, 2)?
    );
    let (start, mut y, diag) = loop {
        match planner.poll() {
            Ok(reply) => break reply?,
            Err(std::sync::mpsc::TryRecvError::Empty) => std::thread::yield_now(),
            Err(e) => panic!("worker failed {e}"),
        }
    };
    let mut prefix = [0.; 8];
    let mut valid = [false; 4];
    let mut locked = [false; 4];
    warm_start_chunk(old, start, &mut prefix, &mut valid)?;
    compute_overlap_mask(start, 13, &valid, &mut locked)?;
    inpaint_actions(&mut y, &prefix, &locked)?;
    assert_eq!(y[..2], [3., 3.]);
    println!(
        "next two ticks {:?}, {diag:?}",
        slice_execution_horizon(&y, &[true; 4], 2)?
    );
    Ok(())
}
