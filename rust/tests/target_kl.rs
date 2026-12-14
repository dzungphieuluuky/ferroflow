#[test]
fn target_kl_requires_a_finite_positive_value() {
    for value in [
        None,
        Some("abc"),
        Some("0"),
        Some("-1"),
        Some("NaN"),
        Some("inf"),
        Some("0.02"),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_ferroflow"))
            .args(["--bench", "1", "--target-kl"])
            .args(value)
            .output()
            .unwrap();
        assert_eq!(output.status.success(), value == Some("0.02"), "{value:?}");
    }
}
