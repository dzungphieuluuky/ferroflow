#[test]
fn invalid_serving_numbers_fail() {
    for flag in [
        "--batch",
        "--obs-dim",
        "--chunk-dim",
        "--width",
        "--k-steps",
        "--deadline-us",
        "--seed",
        "--requests",
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow-serve"))
            .args([flag, "nope", "--requests", "1"])
            .output()
            .unwrap();
        assert!(
            !out.status.success() && String::from_utf8_lossy(&out.stderr).contains(flag),
            "{flag}"
        );
    }
}

#[test]
fn batch_one_default_is_fixed_k_and_adaptive_reports_actual_k() {
    let fixed = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow-serve"))
        .args([
            "--batch",
            "1",
            "--k-steps",
            "8",
            "--deadline-us",
            "40",
            "--requests",
            "5",
        ])
        .output()
        .unwrap();
    assert!(fixed.status.success());
    let fixed_stdout = String::from_utf8_lossy(&fixed.stdout);
    assert!(fixed_stdout.contains("B=1 K=8 N=5"), "{fixed_stdout}");
    assert!(!fixed_stdout.contains("adaptive"), "{fixed_stdout}");

    let adaptive = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow-serve"))
        .args([
            "--batch",
            "1",
            "--k-steps",
            "8",
            "--deadline-us",
            "40",
            "--requests",
            "5",
            "--adaptive",
        ])
        .output()
        .unwrap();
    assert!(adaptive.status.success());
    let adaptive_stdout = String::from_utf8_lossy(&adaptive.stdout);
    assert!(
        adaptive_stdout.contains("B=1 K=4 (adaptive, max_k=8) N=5"),
        "{adaptive_stdout}"
    );
}

#[test]
fn adaptive_rejects_multiple_lanes() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow-serve"))
        .args(["--adaptive", "--batch", "2", "--requests", "1"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--adaptive"));
}

#[test]
fn adaptive_validates_before_cold_start() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow-serve"))
        .args([
            "--adaptive",
            "--k-steps",
            "16777217",
            "--load",
            "missing.ffif",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid deadline configuration"));
}
