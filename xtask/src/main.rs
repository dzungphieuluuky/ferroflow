//! FerroFlow developer CLI (`cargo xtask ...`), implementing the interface
//! contract in `ROADMAP.md` §2.3. Std-only so it builds fast on any host.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

fn usage() {
    eprintln!(
        "Usage:
  cargo xtask bench run --workload <W0..W7> [--config <path>] [--seed <u64>]
  cargo xtask bench compare --baseline <run_id> --candidate <run_id>
  cargo xtask validate --suite <numerical|learning>
  cargo xtask profile --workload <W0..W7> --tool <perf|nsys|ncu|flamegraph>
  cargo xtask check"
    );
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn git_dirty() -> bool {
    Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false)
}

fn rustc_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn has_nvidia_gpu() -> bool {
    Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn has_vulkan_gpu() -> bool {
    Path::new("/dev/dri/renderD128").exists()
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn write_manifest(
    run_id: &str,
    workload: &str,
    config_path: &str,
    seed: u64,
    status: &str,
    note: &str,
) -> std::io::Result<PathBuf> {
    let dir = PathBuf::from("artifacts").join("runs").join(run_id);
    fs::create_dir_all(&dir)?;
    let manifest_path = dir.join("manifest.json");
    let body = format!(
        "{{\n  \"schema_version\": 1,\n  \"run_id\": \"{}\",\n  \"timestamp_unix\": {},\n  \"git_sha\": \"{}\",\n  \"git_dirty\": {},\n  \"rustc\": \"{}\",\n  \"os\": \"{}\",\n  \"arch\": \"{}\",\n  \"cpu_threads\": {},\n  \"nvidia_gpu\": {},\n  \"vulkan_render_node\": {},\n  \"workload_id\": \"{}\",\n  \"config_path\": \"{}\",\n  \"seed\": {},\n  \"status\": \"{}\",\n  \"note\": \"{}\"\n}}\n",
        json_escape(run_id),
        now_unix(),
        json_escape(&git_sha()),
        git_dirty(),
        json_escape(&rustc_version()),
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        has_nvidia_gpu(),
        has_vulkan_gpu(),
        json_escape(workload),
        json_escape(config_path),
        seed,
        json_escape(status),
        json_escape(note),
    );
    fs::write(&manifest_path, body)?;
    Ok(manifest_path)
}

fn run_cmd(prog: &str, args: &[&str]) -> bool {
    println!("+ {} {}", prog, args.join(" "));
    Command::new(prog)
        .args(args)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn cmd_bench(args: &[String]) -> ExitCode {
    if args.is_empty() {
        usage();
        return ExitCode::FAILURE;
    }
    match args[0].as_str() {
        "run" => {
            let workload = flag_val(&args[1..], "--workload").unwrap_or_else(|| "W0".to_string());
            let config = flag_val(&args[1..], "--config").unwrap_or_else(|| "none".to_string());
            let seed: u64 = flag_val(&args[1..], "--seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(42);
            let run_id = format!("{}-{}-s{}", workload.to_lowercase(), now_unix(), seed);
            let gpu_required = matches!(workload.as_str(), "W3" | "W4" | "W5" | "W6");
            if gpu_required && !has_nvidia_gpu() && !has_vulkan_gpu() {
                let p = write_manifest(
                    &run_id,
                    &workload,
                    &config,
                    seed,
                    "BLOCKED",
                    "no GPU detected on host",
                )
                .expect("write manifest");
                println!(
                    "BLOCKED: no GPU detected for {} (manifest: {})",
                    workload,
                    p.display()
                );
                return ExitCode::SUCCESS;
            }
            let p = write_manifest(
                &run_id,
                &workload,
                &config,
                seed,
                "SCAFFOLD_OK",
                "PE-00 scaffold manifest; full workload runner lands in PE-01",
            )
            .expect("write manifest");
            println!("wrote manifest: {}", p.display());
            ExitCode::SUCCESS
        }
        "compare" => {
            let base = match flag_val(&args[1..], "--baseline") {
                Some(v) => v,
                None => {
                    eprintln!("missing --baseline <run_id>");
                    return ExitCode::FAILURE;
                }
            };
            let cand = match flag_val(&args[1..], "--candidate") {
                Some(v) => v,
                None => {
                    eprintln!("missing --candidate <run_id>");
                    return ExitCode::FAILURE;
                }
            };
            let bp = PathBuf::from("artifacts/runs")
                .join(&base)
                .join("manifest.json");
            let cp = PathBuf::from("artifacts/runs")
                .join(&cand)
                .join("manifest.json");
            if !bp.exists() || !cp.exists() {
                eprintln!("missing manifest(s): {} or {}", bp.display(), cp.display());
                return ExitCode::FAILURE;
            }
            println!(
                "{{\"baseline\":\"{}\",\"candidate\":\"{}\",\"verdict\":\"INCONCLUSIVE\",\"reason\":\"PE-01 paired statistical comparator pending\"}}",
                base, cand
            );
            ExitCode::SUCCESS
        }
        _ => {
            usage();
            ExitCode::FAILURE
        }
    }
}

fn cmd_validate(args: &[String]) -> ExitCode {
    let suite = flag_val(args, "--suite").unwrap_or_else(|| "numerical".to_string());
    match suite.as_str() {
        "numerical" => {
            if run_cmd("cargo", &["test", "--workspace", "--release"]) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        "learning" => {
            println!("BLOCKED: learning validation suite lands in PE-09/PE-13");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown validate suite: {}", other);
            ExitCode::FAILURE
        }
    }
}

fn cmd_profile(args: &[String]) -> ExitCode {
    let workload = flag_val(args, "--workload").unwrap_or_else(|| "W0".to_string());
    let tool = flag_val(args, "--tool").unwrap_or_else(|| "perf".to_string());
    let available = Command::new("which")
        .arg(&tool)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !available {
        println!(
            "BLOCKED: profiler tool '{}' not found on PATH for {}",
            tool, workload
        );
    } else {
        println!(
            "profiler '{}' available for {} (full harness lands in PE-03)",
            tool, workload
        );
    }
    ExitCode::SUCCESS
}

fn cmd_check() -> ExitCode {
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        return ExitCode::FAILURE;
    }
    match args[0].as_str() {
        "bench" => cmd_bench(&args[1..]),
        "validate" => cmd_validate(&args[1..]),
        "profile" => cmd_profile(&args[1..]),
        "check" => cmd_check(),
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
    fn json_escape_handles_quotes_and_slashes() {
        assert_eq!(json_escape(r#"a"b\c"#), r#"a\"b\\c"#);
    }
}
