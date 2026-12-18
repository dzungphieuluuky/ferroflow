//! Minimal std-only profiling & telemetry (`PE-03`): Linux `/proc/self/status`
//! RSS/HWM sampling and opt-in per-phase wall-clock spans (<1% overhead when off).

use std::time::Instant;

/// Returns `(current_rss_kb, peak_hwm_kb)` from `/proc/self/status` on Linux.
pub fn proc_rss_kb() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (0, 0);
    };
    let mut rss = 0u64;
    let mut hwm = 0u64;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("VmRSS:") {
            rss = parse_kb(v);
        } else if let Some(v) = line.strip_prefix("VmHWM:") {
            hwm = parse_kb(v);
        }
    }
    (rss, hwm)
}

fn parse_kb(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rss_works() {
        let (rss, hwm) = proc_rss_kb();
        #[cfg(target_os = "linux")]
        assert!(rss > 0 && hwm >= rss);
    }
}

/// Bounded, opt-in timings for single-environment off-policy training.
#[derive(Default)]
pub(crate) struct UpdateProfile {
    start: Option<Instant>,
    critic: std::time::Duration,
    actor: std::time::Duration,
    updates: usize,
    policies: usize,
}

impl UpdateProfile {
    pub fn new() -> Self {
        Self {
            start: std::env::var_os("FERROFLOW_PROFILE").map(|_| Instant::now()),
            ..Self::default()
        }
    }
    pub fn now(&self) -> Option<Instant> {
        self.start.map(|_| Instant::now())
    }
    pub fn critic(&mut self, time: Option<Instant>) {
        if let Some(t) = time {
            self.critic += t.elapsed();
            self.updates += 1;
        }
    }
    pub fn actor(&mut self, time: Option<Instant>) {
        if let Some(t) = time {
            self.actor += t.elapsed();
            self.policies += 1;
        }
    }
    pub fn report(&self) {
        if let Some(t) = self.start {
            eprintln!("profile total_s={:.6} replay_critic_s={:.6} actor_s={:.6} critic_updates={} actor_updates={}", t.elapsed().as_secs_f64(),self.critic.as_secs_f64(),self.actor.as_secs_f64(),self.updates,self.policies);
        }
    }
}
