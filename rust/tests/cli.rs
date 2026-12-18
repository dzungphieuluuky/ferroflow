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
