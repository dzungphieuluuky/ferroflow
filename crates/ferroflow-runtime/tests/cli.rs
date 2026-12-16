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
