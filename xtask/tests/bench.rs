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
