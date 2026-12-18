//! FerroFlow developer CLI (`cargo xtask ...`): minimal, fast, std-only
//! workload runner (W0/W4) and paired bootstrap comparator (ROADMAP.md §2.3).

mod learning;
use ferroflow::backend::{PolicyBackend, PpoBatch, PpoUpdateParams, StdBackend};
use ferroflow::env::{Env, Pendulum, Rng};
use ferroflow::fpo::VelocityNet;
use ferroflow::gen_policy::{FlowPolicy, FlowTrainScratch};
use ferroflow::storage::{RolloutShape, TrajectoryStorage};
use ferroflow::telemetry::proc_rss_kb;
use ferroflow::vec_env::VecEnv;
use ferroflow_runtime::{FlowInferencePolicy, SamplerScratch};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn usage() {
    eprintln!(
        "Usage:
  cargo xtask bench run --workload <W0..W7> [--config <path>] [--seed <u64>] [--reps <N>]
  cargo xtask bench compare --baseline <run_id> --candidate <run_id>
  cargo xtask soak [--seconds <u64>]
  cargo xtask score-ppo --actors <directory> --burn-results <directory> --runs <directory>
  cargo xtask validate --suite <numerical|learning> [--runs <directory>]
  cargo xtask profile --workload <W0..W7> --tool <perf|nsys|ncu|flamegraph>
  cargo xtask check"
    );
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.iter().enumerate().find_map(|(i, arg)| {
        if arg == name {
            Some(
                args.get(i + 1)
                    .unwrap_or_else(|| panic!("missing value for {name}"))
                    .clone(),
            )
        } else {
            arg.strip_prefix(name)?.strip_prefix('=').map(str::to_owned)
        }
    })
}

fn cmd_out(prog: &str, args: &[&str]) -> String {
    Command::new(prog)
        .args(args)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn parse_flat_toml(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().trim_matches('"').to_string());
        }
    }
    map
}

fn hw_fingerprint() -> String {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let gpu = if Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        "nvidia"
    } else if Path::new("/dev/dri/renderD128").exists() {
        "vulkan"
    } else {
        "cpu"
    };
    format!(
        "{}-{}-{}t-{}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        cpus,
        gpu
    )
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn median(vals: &[f64]) -> f64 {
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn cv_pct(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    if mean.abs() < 1e-12 {
        return 0.0;
    }
    let var = vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (vals.len() - 1) as f64;
    var.sqrt() / mean.abs() * 100.0
}

/// Paired bootstrap 95% CI on relative effect `(cand - base) / base * 100` (percent).
fn paired_effect_ci(base: &[f64], cand: &[f64]) -> (f64, f64, f64) {
    let n = base.len().min(cand.len());
    assert!(n > 0, "empty sample slice");
    let diffs: Vec<f64> = (0..n)
        .map(|i| (cand[i] - base[i]) / base[i].max(1e-12) * 100.0)
        .collect();
    let point = median(&diffs);
    let mut rng = Rng::new(0x5EED_B007);
    let mut boots = Vec::with_capacity(2000);
    let mut pick = vec![0.0f64; n];
    for _ in 0..2000 {
        for p in pick.iter_mut() {
            *p = diffs[(rng.next_u64() as usize) % n];
        }
        boots.push(median(&pick));
    }
    boots.sort_by(|a, b| a.total_cmp(b));
    (point, boots[50], boots[1950])
}

/// Gate hierarchy (ROADMAP.md §1):
/// - higher_is_better: reject if CI demonstrates loss >3% (hi < -3.0); pass if lo >= -3.0; else INCONCLUSIVE.
/// - lower_is_better: reject if CI demonstrates increase >5% (lo > 5.0); pass if hi <= 5.0; else INCONCLUSIVE.
fn classify_verdict(lo: f64, hi: f64, higher_is_better: bool) -> &'static str {
    if higher_is_better {
        if hi < -3.0 {
            "FAIL"
        } else if lo >= -3.0 {
            "PASS"
        } else {
            "INCONCLUSIVE"
        }
    } else if lo > 5.0 {
        "FAIL"
    } else if hi <= 5.0 {
        "PASS"
    } else {
        "INCONCLUSIVE"
    }
}

/// W0: CPU rollout storage, batching, advantage normalization, and GAE (zero-alloc SoA).
fn bench_w0(cfg: &BTreeMap<String, String>, seed: u64, reps: usize) -> (f64, Vec<f64>) {
    let t: usize = cfg
        .get("rollout_t")
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let n: usize = cfg.get("n_envs").and_then(|v| v.parse().ok()).unwrap_or(32);
    let od: usize = cfg
        .get("obs_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let ad: usize = cfg
        .get("act_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let gamma: f32 = cfg
        .get("gamma")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.99);
    let lam: f32 = cfg
        .get("gae_lambda")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.95);
    let mut rng = Rng::new(seed);
    let mut st = TrajectoryStorage::new(RolloutShape::new(t, n, od, ad).unwrap());
    for v in st.rew.iter_mut() {
        *v = rng.uniform(-1.0, 1.0);
    }
    for v in st.val.iter_mut() {
        *v = rng.uniform(-1.0, 1.0);
    }
    for (i, d) in st.done.iter_mut().enumerate() {
        *d = if i % 64 == 63 { 1.0 } else { 0.0 };
    }
    let last_vals = vec![0.0f32; n];

    let mut run_once = || {
        st.compute_gae(&last_vals, gamma, lam).unwrap();
        let len = st.adv.len() as f32;
        let mean: f32 = st.adv.iter().sum::<f32>() / len;
        let var: f32 = st.adv.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / len;
        let inv = 1.0 / (var.sqrt() + 1e-8);
        for a in st.adv.iter_mut() {
            *a = (*a - mean) * inv;
        }
        std::hint::black_box(st.adv[0]);
    };

    let t_cold = Instant::now();
    run_once();
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    for _ in 0..5 {
        run_once();
    }

    let inner = 200usize;
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner {
            run_once();
        }
        let s = t0.elapsed().as_secs_f64();
        samples.push((n * t * inner) as f64 / s);
    }
    (cold_ms, samples)
}

/// W1: Parallel simulator-only stepping (`VecEnvPool`, env_steps/s).
fn bench_w1(cfg: &BTreeMap<String, String>, seed: u64, reps: usize) -> (f64, Vec<f64>) {
    let n: usize = cfg.get("n_envs").and_then(|v| v.parse().ok()).unwrap_or(8);
    let steps: usize = cfg.get("steps").and_then(|v| v.parse().ok()).unwrap_or(500);
    let t_cold = Instant::now();
    let envs: Vec<Box<dyn Env>> = (0..n)
        .map(|_| Box::new(Pendulum::new(200)) as Box<dyn Env>)
        .collect();
    let mut ve = VecEnv::new(envs);
    let mut rng = Rng::new(seed);
    let _ = ve.reset_all(&mut rng);
    let zero = vec![0.0f32; n * ve.act_dim()];
    let _ = ve.step_batch_par(&zero, &mut rng);
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..steps {
            let _ = std::hint::black_box(ve.step_batch_par(&zero, &mut rng));
        }
        samples.push((n * steps) as f64 / t0.elapsed().as_secs_f64());
    }
    (cold_ms, samples)
}

// Optional sustained windows for independent process-level comparisons.
// Legacy microbenchmark behavior remains unchanged when the variable is absent.
fn bench_long_window(
    items: usize,
    inner: usize,
    reps: usize,
    mut step: impl FnMut(),
) -> Option<Vec<f64>> {
    let seconds: f64 = std::env::var("FERROFLOW_BENCH_WINDOW_SECS")
        .ok()?
        .parse()
        .expect("benchmark window seconds");
    let warmup: f64 = std::env::var("FERROFLOW_BENCH_WARMUP_SECS")
        .unwrap_or_else(|_| "10".into())
        .parse()
        .expect("benchmark warmup seconds");
    assert!(seconds.is_finite() && seconds > 0.0);
    assert!(warmup.is_finite() && warmup >= 0.0);
    let start = Instant::now();
    let mut calls = 0usize;
    while calls < 100 || start.elapsed().as_secs_f64() < warmup {
        for _ in 0..inner {
            step();
        }
        calls += inner;
    }
    eprintln!(
        "LONG_WARMUP calls={calls} seconds={:.6}",
        start.elapsed().as_secs_f64()
    );
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        let mut calls = 0usize;
        loop {
            for _ in 0..inner {
                step();
            }
            calls += inner;
            if start.elapsed().as_secs_f64() >= seconds {
                break;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!("LONG_WINDOW calls={calls} seconds={elapsed:.6}");
        samples.push(calls as f64 * items as f64 / elapsed);
    }
    Some(samples)
}

/// W2: Gaussian PPO update throughput (`StdBackend::ppo_update`, transitions/s).
fn bench_w2(cfg: &BTreeMap<String, String>, seed: u64, reps: usize) -> (f64, Vec<f64>) {
    let mb: usize = cfg
        .get("minibatch")
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let mut rng = Rng::new(seed);
    let mut be = StdBackend::new(&mut rng, 17, 6, vec![1.0; 6]);
    let obs: Vec<f32> = (0..mb * 17).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let (act, lp, val) = be.act_batch(&mut rng, &obs, mb);
    let adv: Vec<f32> = (0..mb).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let ret: Vec<f32> = (0..mb).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let batch = PpoBatch {
        batch_size: mb,
        obs: &obs,
        act: &act,
        old_logp: &lp,
        old_val: &val,
        adv: &adv,
        ret: &ret,
    };
    let params = PpoUpdateParams {
        a2c: false,
        lr: 3e-4,
        clip: 0.2,
        vf_coef: 0.5,
        ent_coef: 0.0,
        max_grad_norm: 0.5,
        clip_vloss: false,
    };

    let t_cold = Instant::now();
    let _ = be.ppo_update(&batch, &params);
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    for _ in 0..3 {
        let _ = be.ppo_update(&batch, &params);
    }

    let inner = 10usize;
    if let Some(samples) = bench_long_window(mb, inner, reps, || {
        let _ = std::hint::black_box(be.ppo_update(&batch, &params));
    }) {
        return (cold_ms, samples);
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner {
            let _ = std::hint::black_box(be.ppo_update(&batch, &params));
        }
        samples.push((mb * inner) as f64 / t0.elapsed().as_secs_f64());
    }
    (cold_ms, samples)
}

/// W3: Generative BC velocity update (`FlowPolicy::train_step`, chunks/s).
fn bench_w3(cfg: &BTreeMap<String, String>, seed: u64, reps: usize) -> (f64, Vec<f64>) {
    let od: usize = cfg
        .get("obs_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let ad: usize = cfg
        .get("act_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let h: usize = cfg
        .get("horizon")
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let width: usize = cfg.get("width").and_then(|v| v.parse().ok()).unwrap_or(64);
    let batch: usize = cfg.get("batch").and_then(|v| v.parse().ok()).unwrap_or(32);
    let cd = ad * h;
    let mut rng = Rng::new(seed);
    let mut fp = FlowPolicy::new(&mut rng, od, cd, width);
    let mut sc = FlowTrainScratch::new(&fp, batch);
    let obs: Vec<f32> = (0..batch * od).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let chk: Vec<f32> = (0..batch * cd).map(|_| rng.uniform(-1.0, 1.0)).collect();

    let t_cold = Instant::now();
    let _ = fp.train_step_with_scratch(&obs, &chk, batch, 3e-4, &mut rng, &mut sc);
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let inner = 4usize;
    if let Some(samples) = bench_long_window(batch, inner, reps, || {
        let loss = std::hint::black_box(
            fp.train_step_with_scratch(&obs, &chk, batch, 3e-4, &mut rng, &mut sc),
        );
        assert!(loss.is_finite(), "nonfinite W3 loss");
    }) {
        return (cold_ms, samples);
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner {
            let _ = std::hint::black_box(
                fp.train_step_with_scratch(&obs, &chk, batch, 3e-4, &mut rng, &mut sc),
            );
        }
        samples.push((batch * inner) as f64 / t0.elapsed().as_secs_f64());
    }
    (cold_ms, samples)
}

/// W4: Flow velocity ODE sampling (chunks/s, fixed NFE = k_steps).
fn bench_w4(cfg: &BTreeMap<String, String>, seed: u64, reps: usize) -> (f64, Vec<f64>) {
    let od: usize = cfg
        .get("obs_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let ad: usize = cfg
        .get("act_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let width: usize = cfg.get("width").and_then(|v| v.parse().ok()).unwrap_or(64);
    let batch: usize = cfg.get("batch").and_then(|v| v.parse().ok()).unwrap_or(8);
    let k: usize = cfg.get("k_steps").and_then(|v| v.parse().ok()).unwrap_or(8);

    let t_cold = Instant::now();
    let mut rng = Rng::new(seed);
    let vel = VelocityNet::new(&mut rng, od, ad, width);
    let obs: Vec<f32> = (0..batch * od).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let _ = std::hint::black_box(vel.euler_sample_batch(&obs, batch, k, &mut rng));
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..3 {
        let _ = std::hint::black_box(vel.euler_sample_batch(&obs, batch, k, &mut rng));
    }
    let inner = 4usize;
    if let Some(samples) = bench_long_window(batch, inner, reps, || {
        let _ = std::hint::black_box(vel.euler_sample_batch(&obs, batch, k, &mut rng));
    }) {
        return (cold_ms, samples);
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner {
            let _ = std::hint::black_box(vel.euler_sample_batch(&obs, batch, k, &mut rng));
        }
        let s = t0.elapsed().as_secs_f64();
        samples.push((batch * inner) as f64 / s);
    }
    (cold_ms, samples)
}

/// W6: End-to-end B=1 inference service (p99_ms over `requests`, 20 ms budget, zero-alloc fast path).
fn bench_w6(cfg: &BTreeMap<String, String>, seed: u64, reps: usize) -> (f64, Vec<f64>) {
    let od: usize = cfg
        .get("obs_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let ad: usize = cfg
        .get("act_dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let h: usize = cfg
        .get("horizon")
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let k: usize = cfg.get("k_steps").and_then(|v| v.parse().ok()).unwrap_or(8);
    let reqs: usize = cfg
        .get("requests")
        .and_then(|v| v.parse().ok())
        .unwrap_or(10_000);
    let cd = ad * h;

    let t_cold = Instant::now();
    let pol = FlowInferencePolicy::new_seeded(od, cd, 64, seed);
    let mut sc = SamplerScratch::new(&pol, 1);
    let obs = vec![0.25f32; od];
    let noise = vec![0.1f32; cd];
    let mut out = vec![0.0f32; cd];
    pol.sample_batch_in_place(&obs, &noise, 1, k, &mut out, &mut sc);
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..100 {
        pol.sample_batch_in_place(&obs, &noise, 1, k, &mut out, &mut sc);
    }

    let mut samples = Vec::with_capacity(reps);
    let mut lats = vec![0.0f64; reqs];
    for _ in 0..reps {
        let mut misses = 0usize;
        for lat in lats.iter_mut() {
            let t0 = Instant::now();
            pol.sample_batch_in_place(&obs, &noise, 1, k, &mut out, &mut sc);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            *lat = ms;
            if ms > 20.0 {
                misses += 1;
            }
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        let p50 = lats[reqs / 2];
        let p99 = lats[(reqs * 99) / 100];
        let worst = lats[reqs - 1];
        eprintln!(
            "W6 rep (N={reqs}): p50={p50:.3}ms p99={p99:.3}ms worst={worst:.3}ms misses={misses} ({:.4}%)",
            misses as f64 / reqs as f64 * 100.0
        );
        samples.push(p99);
    }
    (cold_ms, samples)
}

fn json_str_field(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\": \"");
    let rest = json.split(&pat).nth(1)?;
    Some(rest.split('"').next()?.to_string())
}

fn json_bool_field(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\": ");
    let rest = json.split(&pat).nth(1)?;
    Some(rest.starts_with("true"))
}

fn json_f64_array(json: &str, key: &str) -> Option<Vec<f64>> {
    let pat = format!("\"{key}\": [");
    let rest = json.split(&pat).nth(1)?;
    let inner = rest.split(']').next()?;
    inner
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok())
        .collect()
}

fn cmd_bench(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        Some("run") => {
            let wl = flag_val(&args[1..], "--workload").unwrap_or_else(|| "W0".to_string());
            let cfg_path = flag_val(&args[1..], "--config")
                .unwrap_or_else(|| format!("benchmarks/workloads/{}.toml", wl.to_lowercase()));
            let seed: u64 = flag_val(&args[1..], "--seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(42);
            let reps: usize = flag_val(&args[1..], "--reps")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5);
            let cfg_raw = match fs::read_to_string(&cfg_path) {
                Ok(raw) => raw,
                Err(e) => {
                    eprintln!("cannot read --config {cfg_path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let cfg = parse_flat_toml(&cfg_raw);
            let cfg_hash = fnv1a_hex(cfg_raw.as_bytes());
            let metric = cfg
                .get("metric")
                .cloned()
                .unwrap_or_else(|| "ops_per_s".to_string());
            let hib = cfg
                .get("higher_is_better")
                .map(|v| v != "false")
                .unwrap_or(true);
            let run_id = format!("{}-{}-s{}", wl.to_lowercase(), now_unix(), seed);

            let (status, cold_ms, samples) = match wl.as_str() {
                "W0" => {
                    let (c, s) = bench_w0(&cfg, seed, reps);
                    ("OK", c, s)
                }
                "W1" => {
                    if cfg.get("env").map(String::as_str).unwrap_or("pendulum") != "pendulum" {
                        ("BLOCKED", 0.0, vec![])
                    } else {
                        let (c, s) = bench_w1(&cfg, seed, reps);
                        ("OK", c, s)
                    }
                }
                "W2" => {
                    let (c, s) = bench_w2(&cfg, seed, reps);
                    ("OK", c, s)
                }
                "W3" => {
                    let (c, s) = bench_w3(&cfg, seed, reps);
                    ("OK", c, s)
                }
                "W4" => {
                    let (c, s) = bench_w4(&cfg, seed, reps);
                    ("OK", c, s)
                }
                "W6" => {
                    let (c, s) = bench_w6(&cfg, seed, reps);
                    ("OK", c, s)
                }
                _ => ("BLOCKED", 0.0, vec![]),
            };
            let med = median(&samples);
            let cv = cv_pct(&samples);
            let (rss_kb, peak_rss_kb) = proc_rss_kb();
            let samp_str: Vec<String> = samples.iter().map(|v| format!("{v:.3}")).collect();
            let dir = PathBuf::from("artifacts/runs").join(&run_id);
            fs::create_dir_all(&dir).expect("mkdir artifacts");
            let mp = dir.join("manifest.json");
            let body = format!(
                "{{\n  \"schema_version\": 1,\n  \"run_id\": \"{}\",\n  \"timestamp_unix\": {},\n  \"git_sha\": \"{}\",\n  \"hardware_fingerprint\": \"{}\",\n  \"rustc\": \"{}\",\n  \"workload_id\": \"{}\",\n  \"config_path\": \"{}\",\n  \"config_hash\": \"{}\",\n  \"seed\": {},\n  \"metric\": \"{}\",\n  \"higher_is_better\": {},\n  \"status\": \"{}\",\n  \"cold_ms\": {:.4},\n  \"median\": {:.3},\n  \"cv_pct\": {:.3},\n  \"rss_kb\": {},\n  \"peak_rss_kb\": {},\n  \"steady_samples\": [{}]\n}}\n",
                esc(&run_id), now_unix(), esc(&cmd_out("git", &["rev-parse", "--short", "HEAD"])),
                esc(&hw_fingerprint()), esc(&cmd_out("rustc", &["--version"])),
                esc(&wl), esc(&cfg_path), cfg_hash, seed, esc(&metric), hib, status, cold_ms, med, cv, rss_kb, peak_rss_kb, samp_str.join(", ")
            );
            fs::write(&mp, body).expect("write manifest");
            println!("run_id={run_id} workload={wl} status={status} cold_ms={cold_ms:.3} median={med:.1} {metric} cv={cv:.2}% peak_rss_kb={peak_rss_kb} manifest={}", mp.display());
            if status == "OK" {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Some("compare") => {
            let (Some(b), Some(c)) = (
                flag_val(&args[1..], "--baseline"),
                flag_val(&args[1..], "--candidate"),
            ) else {
                eprintln!("require --baseline <run_id> --candidate <run_id>");
                return ExitCode::FAILURE;
            };
            let bj = fs::read_to_string(
                PathBuf::from("artifacts/runs")
                    .join(&b)
                    .join("manifest.json"),
            )
            .expect("read baseline");
            let cj = fs::read_to_string(
                PathBuf::from("artifacts/runs")
                    .join(&c)
                    .join("manifest.json"),
            )
            .expect("read candidate");
            for field in ["workload_id", "hardware_fingerprint", "config_hash"] {
                if json_str_field(&bj, field) != json_str_field(&cj, field) {
                    eprintln!("ERROR: incompatible {field} between {b} and {c}");
                    return ExitCode::FAILURE;
                }
            }
            if json_str_field(&bj, "status").as_deref() != Some("OK")
                || json_str_field(&cj, "status").as_deref() != Some("OK")
            {
                eprintln!("ERROR: cannot compare non-OK/BLOCKED manifests ({b}, {c})");
                return ExitCode::FAILURE;
            }
            let bs = json_f64_array(&bj, "steady_samples").unwrap_or_default();
            let cs = json_f64_array(&cj, "steady_samples").unwrap_or_default();
            if bs.is_empty() || cs.is_empty() {
                eprintln!("ERROR: empty steady_samples in manifest ({b}, {c})");
                return ExitCode::FAILURE;
            }
            let hib = json_bool_field(&bj, "higher_is_better").unwrap_or(true);
            let (eff, lo, hi) = paired_effect_ci(&bs, &cs);
            let verdict = classify_verdict(lo, hi, hib);
            println!("{{\"baseline\":\"{b}\",\"candidate\":\"{c}\",\"effect_pct\":{eff:.2},\"ci95\":[{lo:.2},{hi:.2}],\"verdict\":\"{verdict}\"}}");
            println!("compare {b} vs {c}: effect={eff:+.2}% ci95=[{lo:+.2}%, {hi:+.2}%] verdict={verdict}");
            if verdict == "FAIL" {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        _ => {
            usage();
            ExitCode::FAILURE
        }
    }
}

fn run_cmd(prog: &str, args: &[&str]) -> bool {
    println!("+ {} {}", prog, args.join(" "));
    Command::new(prog)
        .args(args)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn cmd_soak(args: &[String]) -> ExitCode {
    let secs: u64 = flag_val(args, "--seconds")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let pol = FlowInferencePolicy::new_seeded(64, 256, 64, 42);
    let mut sc = SamplerScratch::new(&pol, 1);
    let obs = vec![0.25f32; 64];
    let noise = vec![0.1f32; 256];
    let mut out = vec![0.0f32; 256];
    for _ in 0..200 {
        pol.sample_batch_in_place(&obs, &noise, 1, 8, &mut out, &mut sc);
    }
    let (rss_start, _) = proc_rss_kb();
    let t0 = Instant::now();
    let mut decisions = 0u64;
    while t0.elapsed().as_secs() < secs {
        pol.sample_batch_in_place(&obs, &noise, 1, 8, &mut out, &mut sc);
        if !out.iter().all(|v| v.is_finite()) {
            eprintln!("SOAK FAIL: NaN/Inf detected at decision {decisions}");
            return ExitCode::FAILURE;
        }
        decisions += 1;
    }
    let (rss_end, peak_rss) = proc_rss_kb();
    let growth_kb = rss_end.saturating_sub(rss_start);
    let growth_pct = if peak_rss > 0 {
        growth_kb as f64 / peak_rss as f64 * 100.0
    } else {
        0.0
    };
    let label = if growth_pct > 5.0 { "FAIL" } else { "PASS" };
    println!(
        "soak {label}: duration={secs}s decisions={decisions} rate={:.0}/s rss_start={rss_start}KB rss_end={rss_end}KB peak={peak_rss}KB growth={growth_pct:.2}%",
        decisions as f64 / t0.elapsed().as_secs_f64()
    );
    if growth_pct > 5.0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => cmd_bench(&args[1..]),
        Some("soak") => cmd_soak(&args[1..]),
        Some("score-ppo") => learning::score(&args),
        Some("validate") => match flag_val(&args[1..], "--suite")
            .as_deref()
            .unwrap_or("numerical")
        {
            "numerical" => {
                if run_cmd("cargo", &["test", "--workspace", "--release"]) {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            "learning" => learning::check(flag_val(&args, "--runs").as_deref()),
            s => {
                eprintln!("unknown suite: {s}");
                ExitCode::FAILURE
            }
        },
        Some("profile") => {
            let tool = flag_val(&args[1..], "--tool").unwrap_or_else(|| "perf".to_string());
            let ok = Command::new("which")
                .arg(&tool)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            println!("{}: profiler '{}'", if ok { "OK" } else { "BLOCKED" }, tool);
            ExitCode::SUCCESS
        }
        Some("check") => {
            let ok = run_cmd("cargo", &["fmt", "--all", "--", "--check"])
                && run_cmd(
                    "cargo",
                    &[
                        "clippy",
                        "--workspace",
                        "--all-targets",
                        "--",
                        "-D",
                        "warnings",
                    ],
                )
                && run_cmd("cargo", &["test", "--workspace"]);
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        _ => {
            usage();
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparator_classifies_pass_fail_inconclusive() {
        let base = [100.0, 100.0, 100.0, 100.0, 100.0];
        let good = [110.0, 111.0, 109.0, 112.0, 110.0];
        let (_, lo, hi) = paired_effect_ci(&base, &good);
        assert_eq!(classify_verdict(lo, hi, true), "PASS");

        let bad = [90.0, 91.0, 89.0, 92.0, 90.0];
        let (_, lo, hi) = paired_effect_ci(&base, &bad);
        assert_eq!(classify_verdict(lo, hi, true), "FAIL");

        let noisy = [90.0, 102.0, 91.0, 101.0, 92.0];
        let (_, lo, hi) = paired_effect_ci(&base, &noisy);
        assert_eq!(classify_verdict(lo, hi, true), "INCONCLUSIVE");
    }

    #[test]
    fn w0_and_w4_smoke_separate_cold_and_steady() {
        let cfg = BTreeMap::new();
        let (c0, s0) = bench_w0(&cfg, 42, 3);
        assert!(c0 >= 0.0 && s0.len() == 3 && s0.iter().all(|&x| x > 0.0));
        let (c4, s4) = bench_w4(&cfg, 42, 3);
        assert!(c4 >= 0.0 && s4.len() == 3 && s4.iter().all(|&x| x > 0.0));
    }
}
