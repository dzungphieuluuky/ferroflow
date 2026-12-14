//! EXP-043 compares final policy returns, never wall-clock throughput or training logs.
use ferroflow::{
    env::Rng,
    evaluation::{evaluate, EPISODES},
};
use std::{fs, path::Path, process::ExitCode};

const PROTOCOL: &str = include_str!("../../benchmarks/fixtures/pe40/protocol.toml");
const SEEDS: usize = 10;

// Only the shared preamble is flat. Framework sections override some fields.
struct Settings {
    seeds: [usize; SEEDS],
    steps: usize,
    reset: usize,
    lr: String,
    minibatch: usize,
    margin: f64,
    draws: usize,
    bootstrap_seed: u64,
}
static SETTINGS: std::sync::LazyLock<Settings> = std::sync::LazyLock::new(|| {
    let shared = PROTOCOL.split_once("[burn]").unwrap().0;
    let fields = super::parse_flat_toml(shared);
    let number = |key: &str| fields[key].parse::<usize>().unwrap();
    assert_eq!(number("eval_episodes"), EPISODES);
    let reset = number("reset_seed_start");
    assert_eq!(number("action_noise_seed"), reset + 100_000);
    let seeds = fields["training_seeds"]
        .trim_matches(['[', ']'])
        .split(',')
        .map(|s| s.trim().parse::<usize>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    Settings {
        seeds,
        steps: number("total_steps"),
        reset,
        lr: fields["learning_rate"].clone(),
        minibatch: number("minibatch"),
        margin: fields["margin_return_points"].parse().unwrap(),
        draws: number("bootstrap_draws"),
        bootstrap_seed: number("bootstrap_seed") as u64,
    }
});

fn publish_csv(dest: &Path, csv: &str) -> std::io::Result<()> {
    use std::io::Write;
    let temp = dest.with_extension(format!("csv.{}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&temp)?;
    // An atomic hard link preserves the scorer's no-overwrite contract even
    // if another collector publishes the same destination concurrently.
    let result = file
        .write_all(csv.as_bytes())
        .and_then(|_| file.sync_all())
        .and_then(|_| fs::hard_link(&temp, dest));
    let cleanup = fs::remove_file(temp);
    result.and(cleanup)
}
const HEADER: &str = "framework,seed,steps,reset_seed,return";

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

// PyTorch Linear exports [out, in] row-major weights followed by one bias per output.
fn actor(w: &[f32], x: &[f32]) -> f32 {
    let hidden = |x: &[f32], weights: &[f32], bias: &[f32]| -> [f32; 64] {
        std::array::from_fn(|i| {
            let row = &weights[i * x.len()..(i + 1) * x.len()];
            (bias[i] + row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).tanh()
        })
    };
    let h = hidden(x, &w[..192], &w[192..256]);
    let h = hidden(&h, &w[256..4352], &w[4352..4416]);
    w[4480]
        + h.iter()
            .zip(&w[4416..4480])
            .map(|(a, b)| a * b)
            .sum::<f32>()
}

fn evaluate_export(bytes: &[u8], probes: &str) -> Result<(Vec<f64>, f32), String> {
    if bytes.len() != 4482 * 4 {
        return Err("invalid actor size".into());
    }
    let w: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let std = w[4481].exp();
    if !w.iter().all(|v| v.is_finite()) || !std.is_finite() || std == 0. {
        return Err("invalid actor weights".into());
    }
    let mut expected = probes.split_whitespace();
    let mut max_error = 0f32;
    for obs in [[1., 0., 0.], [0., 1., -0.5], [-1., 0., 1.], [0., -1., 0.25]] {
        let y = expected
            .next()
            .and_then(|v| v.parse::<f32>().ok())
            .ok_or("invalid probe")?;
        let error = (actor(&w, &obs) - y).abs();
        if !error.is_finite() || error > 1e-5 {
            return Err(format!("actor probe mismatch: {error}"));
        }
        max_error = max_error.max(error);
    }
    if expected.next().is_some() {
        return Err("unexpected probe count".into());
    }
    Ok((
        evaluate(SETTINGS.reset as u64, |obs, rng| {
            obs.as_chunks::<3>()
                .0
                .iter()
                .map(|x| actor(&w, x) + std * rng.normal())
                .collect()
        }),
        max_error,
    ))
}

fn final_episodes(csv: &str) -> Result<Vec<f64>, String> {
    let mut rows = csv.lines();
    if rows.next() != Some("steps,episode,return") {
        return Err("invalid Burn header".into());
    }
    let mut scores = Vec::new();
    let prefix = format!("{},", SETTINGS.steps);
    for row in rows.filter_map(|r| r.strip_prefix(&prefix)) {
        let (ep, value) = row.split_once(',').ok_or("invalid Burn row")?;
        if ep != scores.len().to_string() {
            return Err("invalid Burn episode order".into());
        }
        scores.push(value.parse().map_err(|_| "invalid Burn return")?);
    }
    if scores.len() != EPISODES {
        return Err("incomplete Burn evaluation".into());
    }
    Ok(scores)
}

fn collect(actors: &Path, burn: &Path, dir: &Path) -> Result<(), String> {
    let protocol = read(&dir.join("protocol.toml"))?;
    let mut summary = vec![];
    let mut outputs = vec![];
    let mut max_error = 0f32;
    for name in ["burn", "leanrl", "cleanrl", "sb3"] {
        let dest = dir.join(format!("{name}.csv"));
        if dest.exists() {
            return Err(format!("{} already exists", dest.display()));
        }
        let mut csv = format!("{HEADER}\n");
        let Settings {
            steps,
            reset,
            lr,
            minibatch,
            ..
        } = &*SETTINGS;
        for seed in SETTINGS.seeds {
            let scores = if name == "burn" {
                let path = burn.join(format!(
                    "ppo-{lr}-{minibatch}-{steps}-{seed}-{reset}/episodes.csv"
                ));
                final_episodes(&read(&path)?)?
            } else {
                let path = actors.join(format!("{name}-{seed}-{steps}.bin"));
                let (returns, error) = evaluate_export(
                    &fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?,
                    &read(&path.with_extension("probe"))?,
                )
                .map_err(|e| format!("{name} {seed}: {e}"))?;
                max_error = max_error.max(error);
                returns
            };
            for (i, v) in scores.iter().enumerate() {
                csv.push_str(&format!("{name},{seed},{steps},{},{v}\n", reset + i));
            }
        }
        let means = returns(name, &protocol, &csv)?;
        summary.push(means);
        outputs.push((dest, csv));
    }
    for (dest, csv) in outputs {
        publish_csv(&dest, &csv).map_err(|e| e.to_string())?;
    }
    eprintln!("max_actor_probe_error={max_error:e}");
    println!("seed,burn,leanrl,cleanrl,sb3");
    for i in 0..SEEDS {
        println!(
            "{},{:.5},{:.5},{:.5},{:.5}",
            SETTINGS.seeds[i], summary[0][i], summary[1][i], summary[2][i], summary[3][i]
        );
    }
    for (name, values) in ["burn", "leanrl", "cleanrl", "sb3"].iter().zip(summary) {
        eprintln!(
            "{name} mean={:.5}",
            values.iter().sum::<f64>() / SEEDS as f64
        );
    }
    Ok(())
}

pub(super) fn score(args: &[String]) -> ExitCode {
    let path = |k| super::flag_val(args, k).map(std::path::PathBuf::from);
    match (path("--actors"), path("--burn-results"), path("--runs")) {
        (Some(a), Some(b), Some(d)) => match collect(&a, &b, &d) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(e) => eprintln!("BLOCKED: {e}"),
        },
        _ => super::usage(),
    }
    ExitCode::FAILURE
}

fn returns(name: &str, protocol: &str, csv: &str) -> Result<[f64; SEEDS], String> {
    if protocol.trim() != PROTOCOL.trim() {
        return Err(format!("{name}: protocol mismatch"));
    }
    let mut rows = csv.lines();
    if rows.next() != Some(HEADER) {
        return Err(format!("{name}: invalid header"));
    }
    let mut episodes = [[None; EPISODES]; SEEDS];
    for (i, row) in rows.enumerate() {
        let invalid = || {
            format!(
                "{name}: invalid or duplicate final episode on line {}",
                i + 2
            )
        };
        let fields: Vec<_> = row.split(',').collect();
        if fields.len() != 5
            || fields[0] != name
            || fields[2].parse::<usize>() != Ok(SETTINGS.steps)
        {
            return Err(invalid());
        }
        let index = |v: &str, base: usize| {
            v.parse::<usize>()
                .ok()
                .and_then(|x| x.checked_sub(base))
                .ok_or_else(invalid)
        };
        let id = fields[1].parse::<usize>().map_err(|_| invalid())?;
        let seed = SETTINGS
            .seeds
            .iter()
            .position(|&s| s == id)
            .ok_or_else(invalid)?;
        let ep = index(fields[3], SETTINGS.reset)?;
        let score = fields[4].parse::<f64>().map_err(|_| invalid())?;
        let slot = episodes
            .get_mut(seed)
            .and_then(|e| e.get_mut(ep))
            .ok_or_else(invalid)?;
        // Wrapped angle, bounded angular speed and torque put 200-step returns in [-326,0].
        if !(-326.0..=0.).contains(&score) || slot.replace(score).is_some() {
            return Err(invalid());
        }
    }
    let mut means = [0.; SEEDS];
    for (i, eps) in episodes.iter().enumerate() {
        means[i] = eps
            .iter()
            .copied()
            .sum::<Option<f64>>()
            .ok_or_else(|| format!("{name}: missing episode for seed {}", SETTINGS.seeds[i]))?
            / EPISODES as f64;
    }
    Ok(means)
}

fn load(dir: &Path, name: &str) -> Result<[f64; SEEDS], String> {
    returns(
        name,
        &read(&dir.join("protocol.toml"))?,
        &read(&dir.join(format!("{name}.csv")))?,
    )
}

// Resample whole paired training seeds. Episodes from one policy are correlated.
fn interval(burn: &[f64; SEEDS], reference: &[f64; SEEDS]) -> (f64, f64, f64) {
    let delta: [f64; SEEDS] = std::array::from_fn(|i| burn[i] - reference[i]);
    let mut rng = Rng::new(SETTINGS.bootstrap_seed);
    let mut samples = Vec::with_capacity(SETTINGS.draws);
    for _ in 0..SETTINGS.draws {
        let sum: f64 = (0..SEEDS)
            .map(|_| delta[(rng.next_u64() % SEEDS as u64) as usize])
            .sum();
        samples.push(sum / SEEDS as f64);
    }
    samples.sort_unstable_by(f64::total_cmp);
    (
        delta.iter().sum::<f64>() / SEEDS as f64,
        samples[SETTINGS.draws / 40 - 1],
        samples[SETTINGS.draws - SETTINGS.draws / 40],
    )
}

pub(super) fn check(dir: Option<&str>) -> ExitCode {
    let Some(dir) = dir else {
        eprintln!("BLOCKED: pass --runs <directory> with matched PPO results");
        return ExitCode::FAILURE;
    };
    let dir = Path::new(dir);
    let burn = match load(dir, "burn") {
        Ok(values) => values,
        Err(e) => {
            eprintln!("BLOCKED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut pass = true;
    for name in ["leanrl", "cleanrl", "sb3"] {
        match load(dir, name) {
            Err(e) => {
                eprintln!("BLOCKED: {e}");
                pass = false;
            }
            Ok(reference) => {
                let (mean, lo, hi) = interval(&burn, &reference);
                let equivalent = lo > -SETTINGS.margin && hi < SETTINGS.margin;
                println!("{name} burn_minus_reference={mean:.4} ci95=[{lo:.4},{hi:.4}] return_equivalent={equivalent}");
                pass &= equivalent;
            }
        }
    }
    if pass {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_publication_never_replaces_existing_results() {
        let dir = std::env::temp_dir().join(format!("pe41-csv-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let dest = dir.join("scores.csv");
        publish_csv(&dest, "first").unwrap();
        assert!(publish_csv(&dest, "second").is_err());
        assert_eq!(fs::read_to_string(&dest).unwrap(), "first");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_file(dest).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn actor_respects_pytorch_weight_order_and_rejects_bad_exports() {
        let mut w = vec![0f32; 4482];
        w[3 * 5 + 2] = 2.;
        w[192 + 5] = 0.25;
        w[256 + 7 * 64 + 5] = -0.5;
        w[4352 + 7] = 1.;
        w[4416 + 7] = 3.;
        w[4480] = -1.;
        let expected = 3. * (1. - 0.5 * 1.25f32.tanh()).tanh() - 1.;
        assert_eq!(actor(&w, &[0., 0., 0.5]), expected);
        assert!(evaluate_export(&[], "").is_err());
        let bytes: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        for bad in ["", "NaN", "100 0 0 0"] {
            assert!(evaluate_export(&bytes, bad).is_err());
        }
        w[4481] = f32::NAN;
        let bytes: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(evaluate_export(&bytes, "0 0 0 0").is_err());
    }

    #[test]
    fn burn_requires_all_final_episodes_in_reset_order() {
        let mut s = String::from("steps,episode,return\n92160,0,-1\n");
        for i in 0..16 {
            s.push_str(&format!("102400,{i},-12\n"));
        }
        assert_eq!(final_episodes(&s).unwrap(), vec![-12.; 16]);
        assert!(final_episodes(&s.replace("102400,14,", "102400,15,")).is_err());
        assert!(final_episodes(&s.replace("102400,15,", "92160,15,")).is_err());
    }
    fn fixture() -> String {
        let mut s = format!("{HEADER}\n");
        for seed in (201..=210).rev() {
            for ep in 1300001..=1300016 {
                s.push_str(&format!("burn,{seed},102400,{ep},-{}\n", seed - 200));
            }
        }
        s
    }
    #[test]
    fn pair_by_seed_and_block_incomplete_or_incompatible_results() {
        let csv = fixture();
        let parse = |s: &str| returns("burn", PROTOCOL, s);
        assert_eq!(
            parse(&csv).unwrap(),
            [-1., -2., -3., -4., -5., -6., -7., -8., -9., -10.]
        );
        assert!(returns("burn", "different reward", &csv).is_err());
        assert!(returns("sb3", PROTOCOL, &csv).is_err());
        for bad in ["NaN", "inf", "-999", "1"] {
            assert!(parse(&csv.replacen("-10", bad, 1)).is_err());
        }
        assert!(parse(&csv.replacen("102400", "102399", 1)).is_err());
        assert!(parse(&csv.replacen("1300001", "1300002", 1)).is_err());
        assert!(parse(&csv.lines().take(160).collect::<Vec<_>>().join("\n")).is_err());
    }
    #[test]
    fn uncertainty_and_the_margin_are_in_return_points() {
        let a = [-20.; SEEDS];
        assert_eq!(interval(&a, &[-25.; SEEDS]), (5., 5., 5.));
        let b = std::array::from_fn(|i| if i % 2 == 0 { -40. } else { 0. });
        let (mean, lo, hi) = interval(&a, &b);
        assert_eq!(mean, 0.);
        assert!(lo < -SETTINGS.margin && hi > SETTINGS.margin);
        assert_eq!(check(None), ExitCode::FAILURE);
    }
}
