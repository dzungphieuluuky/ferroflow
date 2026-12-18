//! Standalone zero-trainer inference CLI (`ferroflow-serve`, `PE-20`–`PE-24`).

use ferroflow_runtime::{DeadlineConfig, FlowInferencePolicy, SamplerScratch};
use std::path::Path;
use std::time::Instant;

fn arg_val(args: &[String], name: &str) -> Option<String> {
    for (i, arg) in args.iter().enumerate() {
        if arg == name {
            return Some(
                args.get(i + 1)
                    .unwrap_or_else(|| panic!("missing value for {name}"))
                    .clone(),
            );
        }
        if let Some(value) = arg.strip_prefix(name).and_then(|s| s.strip_prefix('=')) {
            return Some(value.to_owned());
        }
    }
    None
}

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    arg_val(args, name).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|_| panic!("invalid value for {name}"))
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let od = number(&args, "--obs-dim", 64);
    let cd = number(&args, "--chunk-dim", 256);
    let width = number(&args, "--width", 64);
    let k = number(&args, "--k-steps", 8);
    let batch = number(&args, "--batch", 1);
    let reqs = number(&args, "--requests", 10_000usize);
    let deadline_us = number(&args, "--deadline-us", 20_000u64);
    let seed = number(&args, "--seed", 42);
    let adaptive = args.iter().any(|a| a == "--adaptive");

    assert!(
        od > 0 && cd > 0 && width > 0 && batch > 0 && k > 0 && reqs > 0,
        "dimensions, batch, sampling steps and request count must be positive"
    );
    let deadline = DeadlineConfig {
        min_k: k.min(2),
        max_k: k,
        budget_us: deadline_us,
        step_estimate_us: 10,
    };
    let (k, mode) = if adaptive {
        assert_eq!(batch, 1, "--adaptive requires --batch 1");
        (
            deadline.chosen_k().expect("invalid deadline configuration"),
            format!(" (adaptive, max_k={k})"),
        )
    } else {
        (k, String::new())
    };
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
    let mut sample = || pol.sample_batch_in_place(&obs, &noise, batch, k, &mut out, &mut sc);
    sample();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    for _ in 0..50 {
        sample();
    }

    if batch == 1 {
        let mut lats = Vec::with_capacity(reqs);
        let mut misses = 0usize;
        for _ in 0..reqs {
            let t0 = Instant::now();
            sample();
            let elapsed = t0.elapsed();
            misses += usize::from(deadline.missed(elapsed));
            lats.push(elapsed.as_secs_f64() * 1000.);
        }
        lats.sort_by(f64::total_cmp);
        println!(
            "ferroflow-serve B=1 K={k}{mode} N={reqs} cold={cold_ms:.3}ms p50={:.6}ms p99={:.6}ms worst={:.6}ms misses={misses} ({:.4}%)",
            lats[reqs / 2], lats[reqs * 99 / 100], lats[reqs - 1],
            misses as f64 / reqs as f64 * 100.
        );
    } else {
        let t0 = Instant::now();
        for _ in 0..reqs {
            sample();
        }
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "ferroflow-serve B={batch} K={k} iters={reqs} cold={cold_ms:.3}ms chunks/s={:.0} ms/batch={:.3}",
            (batch * reqs) as f64 / secs,
            secs / reqs as f64 * 1000.0
        );
    }
}
