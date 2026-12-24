#[test]
fn invalid_training_options_fail() {
    for (flag, value) in [
        ("--env", "halfcheta"),
        ("--algo", "td3x"),
        ("--vec-bench", "abc"),
        ("--vec-bench-par", "abc"),
        ("--bench", "abc"),
    ] {
        for args in [
            vec![flag.to_owned(), value.to_owned()],
            vec![format!("{flag}={value}")],
        ] {
            let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
                .args(args)
                .args(["--bench", "1"])
                .output()
                .unwrap();
            assert!(
                !out.status.success() && String::from_utf8_lossy(&out.stderr).contains(flag),
                "{flag}"
            );
        }
    }
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
        .args(["--alg", "td3", "--bench", "1"])
        .output()
        .unwrap();
    assert!(
        !out.status.success() && String::from_utf8_lossy(&out.stderr).contains("--alg"),
        "unknown flag should fail"
    );
}

#[test]
fn dqn_routes_default_and_explicit_cartpole() {
    for args in [&[][..], &["--env", "cartpole"][..]] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
            .args(["--algo", "dqn", "--steps", "4"])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("dqn step 4/4"));
    }
}

#[test]
fn valid_flags_and_short_runs_succeed() {
    for args in [
        concat!(
            "--algo ppo --vec-train --envs 2 --par --rollout 32 ",
            "--minibatch 32 --epochs 1 --steps 64 --desired-kl 0.01"
        ),
        "--algo td3 --steps 128",
        "--algo a2c --steps 5 --rollout 2",
        "--algo fpo++ --rollout 32 --minibatch 32 --epochs 1 --steps 64",
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
            .args(["--env", "pendulum", "--seed", "1"])
            .args(args.split_whitespace())
            .output()
            .unwrap();
        let log = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.status.success()
                && !log
                    .split(|c: char| !c.is_ascii_alphabetic())
                    .any(|s| s.parse::<f32>().is_ok_and(|x| !x.is_finite())),
            "{args}: {log}"
        );
    }
}

#[test]
fn invalid_desired_kl_and_numeric_flags_fail() {
    for flag in ["--desired-kl", "--lr"] {
        for value in ["0", "-1", "NaN", "abc"] {
            let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
                .args([flag, value, "--bench", "1"])
                .output()
                .unwrap();
            assert!(
                !out.status.success() && String::from_utf8_lossy(&out.stderr).contains(flag),
                "{flag} {value}"
            );
        }
    }
}

#[test]
fn fpo_pp_rejects_zero_update_budgets() {
    for flag in ["--epochs", "--minibatch"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
            .args([
                "--algo",
                "fpo++",
                "--env",
                "pendulum",
                "--steps",
                "8",
                "--rollout",
                "8",
                flag,
                "0",
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{flag} ignored");
    }
}

#[test]
fn mismatched_options_fail_before_collection() {
    for (algo, flag) in [
        ("dqn", "--epochs"),
        ("dqn", "--clip-eps"),
        ("sac", "--clip-eps"),
        ("td3", "--target-kl"),
        ("fpo", "--utd"),
        ("fpo++", "--activation"),
        ("a2c", "--minibatch"),
        ("ppo", "--utd"),
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
            .args(["--algo", algo, "--steps", "1", flag, "2"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains(flag) && err.contains(algo),
            "{algo} {flag} {err}"
        );
    }
}
