//! Standalone zero-trainer inference CLI (`ferroflow-serve`, `PE-20`–`PE-24`).

use ferroflow_runtime::{DeadlineConfig, FlowInferencePolicy, SamplerScratch};
use std::path::Path;
use std::time::Instant;

fn arg_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let od: usize = arg_val(&args, "--obs-dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let cd: usize = arg_val(&args, "--chunk-dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let width: usize = arg_val(&args, "--width")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let k: usize = arg_val(&args, "--k-steps")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let batch: usize = arg_val(&args, "--batch")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let reqs: usize = arg_val(&args, "--requests")
        .and_then(|v| v.parse().ok())
        .unwrap_or(10_000);
    let deadline_us: u64 = arg_val(&args, "--deadline-us")
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    let seed: u64 = arg_val(&args, "--seed")
        .and_then(|v| v.parse().ok())
        .unwrap_or(42);

    assert!(
        od > 0 && cd > 0 && width > 0 && batch > 0 && k > 0 && reqs > 0,
        "dimensions, batch, sampling steps and request count must be positive"
    );
    let t_cold = Instant::now();
    let pol = if let Some(p) = arg_val(&args, "--load") {
        FlowInferencePolicy::load_checkpoint(Path::new(&p)).expect("load FFIF checkpoint")
    } else {
        FlowInferencePolicy::new_seeded(od, cd, width, seed)
    };
    ferroflow_runtime::validate_model(&pol, batch)
        .expect("invalid serving model or batch dimensions");
    if let Some(p) = arg_val(&args, "--save") {
        pol.save_checkpoint(Path::new(&p))
            .expect("save FFIF checkpoint");
        println!("saved checkpoint: {p}");
    }
    let mut sc = SamplerScratch::new(&pol, batch);
    let obs = vec![0.25f32; batch * pol.obs_dim];
    let noise = vec![0.1f32; batch * pol.chunk_dim];
    let mut out = vec![0.0f32; batch * pol.chunk_dim];
    pol.sample_batch_in_place(&obs, &noise, batch, k, &mut out, &mut sc);
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..50 {
        pol.sample_batch_in_place(&obs, &noise, batch, k, &mut out, &mut sc);
    }

    if batch == 1 {
        let mut lats = Vec::with_capacity(reqs);
        let mut misses = 0usize;
        let dcfg = DeadlineConfig {
            min_k: k.min(2),
            max_k: k,
            budget_us: deadline_us,
            step_estimate_us: 10,
        };
        dcfg.validate().expect("invalid deadline configuration");
        for _ in 0..reqs {
            let dec = pol
                .sample_deadline_aware(&obs, &noise, dcfg, &mut out, &mut sc)
                .expect("validated deadline configuration");
            if dec.deadline_missed {
                misses += 1;
            }
            lats.push(dec.elapsed_us as f64 / 1000.0);
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        println!(
            "ferroflow-serve B=1 K={k} N={reqs} cold={cold_ms:.3}ms p50={:.3}ms p99={:.3}ms worst={:.3}ms misses={misses} ({:.4}%)",
            lats[reqs / 2],
            lats[(reqs * 99) / 100],
            lats[reqs - 1],
            misses as f64 / reqs as f64 * 100.0
        );
    } else {
        let t0 = Instant::now();
        for _ in 0..reqs {
            pol.sample_batch_in_place(&obs, &noise, batch, k, &mut out, &mut sc);
        }
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "ferroflow-serve B={batch} K={k} iters={reqs} cold={cold_ms:.3}ms chunks/s={:.0} ms/batch={:.3}",
            (batch * reqs) as f64 / secs,
            secs / reqs as f64 * 1000.0
        );
    }
}
