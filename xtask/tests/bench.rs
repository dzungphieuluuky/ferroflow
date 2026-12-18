#[test]
fn blocked_workload_and_missing_config_fail() {
    let dir = std::env::temp_dir().join(format!("ff-bench-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let config = dir.join("config.toml");
    for exists in [false, true] {
        if exists {
            std::fs::write(&config, "").unwrap();
        }
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_xtask"))
            .current_dir(&dir)
            .args(["bench", "run", "--workload", "W7", "--config"])
            .arg(&config)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(dir.join("artifacts").exists(), exists);
        if exists {
            assert!(String::from_utf8_lossy(&out.stdout).contains("status=BLOCKED"));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn invalid_inputs_create_no_runs_and_successive_runs_survive() {
    let dir = std::env::temp_dir().join(format!("ff-runs-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let config = dir.join("w6.toml");
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_xtask"))
            .current_dir(&dir)
            .args(["bench", "run", "--workload", "W6", "--config"])
            .arg(&config)
            .args(args)
            .output()
            .unwrap()
    };
    let write = |requests: &str| {
        std::fs::write(
            &config,
            format!("requests = {requests}\nobs_dim = 1\nact_dim = 1\nhorizon = 1\nk_steps = 1"),
        )
        .unwrap()
    };
    write("1");
    for args in [["--seed", "bad"], ["--reps", "bad"], ["--reps", "0"]] {
        assert!(!run(&args).status.success(), "{args:?}");
    }
    for n in ["0", "oops"] {
        write(n);
        assert!(!run(&[]).status.success());
    }
    assert!(!dir.join("artifacts").exists());
    write("1");
    for _ in 0..3 {
        assert!(run(&["--seed", "0", "--reps", "1"]).status.success());
    }
    assert_eq!(
        std::fs::read_dir(dir.join("artifacts/runs"))
            .unwrap()
            .count(),
        3
    );
    std::fs::remove_dir_all(dir).unwrap();
}
