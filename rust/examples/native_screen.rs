//! Run the existing native CLIs unchanged. Keep their stdout for the audit.
use std::{fs, path::PathBuf, process::Command, time::Instant};

const CASES: [(&str, usize); 6] = [
    ("dqn", 51200),
    ("td3", 20480),
    ("sac", 20480),
    ("fpo", 102400),
    ("qf3", 20480),
    ("vrpi", 24000),
];
fn main() {
    let root = PathBuf::from(std::env::args_os().nth(1).expect("output directory"));
    fs::create_dir_all(&root).unwrap();
    let exe = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("ferroflow");
    std::thread::scope(|scope| {
        for seed in 11..=15 {
            let (root, exe) = (&root, &exe);
            scope.spawn(move || {
                for (algo, steps) in CASES {
                    let path = root.join(format!("{algo}-{seed}.log"));
                    if fs::read_to_string(&path).is_ok_and(|s| {
                        s.contains("wall_s=")
                            && (s.contains("final avg episodic return:")
                                || s.contains(" heldout before "))
                    }) {
                        continue;
                    }
                    let mut cmd = Command::new(exe);
                    cmd.args([
                        "--algo",
                        algo,
                        "--steps",
                        &steps.to_string(),
                        "--seed",
                        &seed.to_string(),
                    ]);
                    if algo == "fpo" {
                        cmd.args(["--vec-train", "--envs", "8", "--rollout", "128"]);
                    }
                    let start = Instant::now();
                    let result = cmd.output().unwrap();
                    let log = String::from_utf8(result.stdout).unwrap();
                    let temp = path.with_extension("tmp");
                    fs::write(
                        &temp,
                        format!(
                            "{cmd:?}\n{log}\nwall_s={}\n{}",
                            start.elapsed().as_secs_f64(),
                            String::from_utf8_lossy(&result.stderr)
                        ),
                    )
                    .unwrap();
                    assert!(
                        result.status.success()
                            && !log
                                .split_whitespace()
                                .any(|s| s.parse::<f64>().is_ok_and(|x| !x.is_finite()))
                    );
                    fs::rename(temp, path).unwrap();
                }
            });
        }
    });

    let mut summary = String::from("algo,seed,budget,metric,early,final,wall_s\n");
    for (algo, steps) in CASES {
        for seed in 11..=15 {
            let log = fs::read_to_string(root.join(format!("{algo}-{seed}.log"))).unwrap();
            let number = |key: &str| {
                let v = log
                    .split_once(key)
                    .unwrap()
                    .1
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                assert!(v.is_finite());
                v
            };
            let (metric, early, last) = if algo == "vrpi" {
                ("heldout", number(" heldout before "), number(" after "))
            } else {
                (
                    "training",
                    number(" ep_return "),
                    number("final avg episodic return: "),
                )
            };
            summary.push_str(&format!(
                "{algo},{seed},{steps},{metric},{early},{last},{}\n",
                number("wall_s=")
            ));
        }
    }
    fs::write(root.join("native.csv"), summary).unwrap();
}
