//! Host compute-readiness & resource health checks for `baandi mcp` and `baandi hi`.
//!
//! Prevents launching memory- or CPU-heavy DFT jobs on an already overloaded or low-RAM
//! workstation/server (e.g., preventing macOS swap thrashing or Linux OOM freezes).
//! Uses pure safe Rust with zero `unsafe` and zero new external crate dependencies.

use crate::config::Config;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, process::Command};

pub const HEALTH_BYPASS_ENV: &str = "BAANDI_HEALTH_BYPASS";
pub const MIN_FREE_RAM_ENV: &str = "BAANDI_MIN_FREE_RAM_MIB";
pub const MAX_LOAD_FACTOR_ENV: &str = "BAANDI_MAX_LOAD_FACTOR";
pub const WORKSPACE_HEALTH_POLICY_FILE: &str = "health-policy.json";

const DEFAULT_MIN_FREE_RAM_MIB: u64 = 512;
const DEFAULT_WARN_FREE_RAM_MIB: u64 = 2048;
const DEFAULT_MIN_FREE_DISK_MIB: u64 = 256;
const DEFAULT_WARN_FREE_DISK_MIB: u64 = 2048;
const DEFAULT_MAX_LOAD_FACTOR: f64 = 4.0;
const DEFAULT_WARN_LOAD_FACTOR: f64 = 1.25;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostMetrics {
    pub cpu_cores: usize,
    pub load_avg_1m: Option<f64>,
    pub load_avg_5m: Option<f64>,
    pub load_avg_15m: Option<f64>,
    pub mem_total_mib: Option<u64>,
    pub mem_available_mib: Option<u64>,
    pub swap_used_mib: Option<u64>,
    pub disk_free_mib: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HealthThresholds {
    pub min_free_ram_mib: u64,
    pub warn_free_ram_mib: u64,
    pub min_free_disk_mib: u64,
    pub warn_free_disk_mib: u64,
    pub max_load_factor: f64,
    pub warn_load_factor: f64,
}

impl HealthThresholds {
    pub fn from_env() -> Self {
        let min_free_ram_mib = std::env::var(MIN_FREE_RAM_ENV)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_MIN_FREE_RAM_MIB);
        let max_load_factor = std::env::var(MAX_LOAD_FACTOR_ENV)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_MAX_LOAD_FACTOR);
        Self {
            min_free_ram_mib,
            warn_free_ram_mib: DEFAULT_WARN_FREE_RAM_MIB.max(min_free_ram_mib),
            min_free_disk_mib: DEFAULT_MIN_FREE_DISK_MIB,
            warn_free_disk_mib: DEFAULT_WARN_FREE_DISK_MIB,
            max_load_factor,
            warn_load_factor: DEFAULT_WARN_LOAD_FACTOR,
        }
    }

    /// Load thresholds from environment and apply any live workspace overrides from
    /// `.baandi/health-policy.json` (checked dynamically at both submission and queued launch).
    pub fn for_workspace(baandi_dir: &Path) -> Self {
        let mut t = Self::from_env();
        let policy_path = baandi_dir.join(WORKSPACE_HEALTH_POLICY_FILE);
        if let Ok(bytes) = fs::read(&policy_path)
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
        {
            if let Some(m) = v.get("min_free_ram_mib").and_then(|x| x.as_u64()) {
                t.min_free_ram_mib = m;
                t.warn_free_ram_mib = t.warn_free_ram_mib.max(m);
            }
            if let Some(w) = v.get("warn_free_ram_mib").and_then(|x| x.as_u64()) {
                t.warn_free_ram_mib = w.max(t.min_free_ram_mib);
            }
            if let Some(d) = v.get("min_free_disk_mib").and_then(|x| x.as_u64()) {
                t.min_free_disk_mib = d;
                t.warn_free_disk_mib = t.warn_free_disk_mib.max(d);
            }
            if let Some(w) = v.get("warn_free_disk_mib").and_then(|x| x.as_u64()) {
                t.warn_free_disk_mib = w.max(t.min_free_disk_mib);
            }
            if let Some(l) = v.get("max_load_factor").and_then(|x| x.as_f64())
                && l.is_finite()
                && l > 0.0
            {
                t.max_load_factor = l;
            }
            if let Some(w) = v.get("warn_load_factor").and_then(|x| x.as_f64())
                && w.is_finite()
                && w > 0.0
            {
                t.warn_load_factor = w;
            }
        }
        t
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostHealthReport {
    /// `healthy` | `degraded` | `overloaded`
    pub status: String,
    pub can_launch: bool,
    pub metrics: HostMetrics,
    pub active_workspace_running_jobs: usize,
    pub allocated_workspace_cores: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_job_min_ram_mib: Option<u64>,
    pub warnings: Vec<String>,
    pub blockers: Vec<String>,
}

/// Probe live host CPU cores, load average, RAM/swap, and workspace disk free space.
pub fn probe_host(workspace_root: &Path) -> HostMetrics {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (load_avg_1m, load_avg_5m, load_avg_15m) = read_loadavg();
    let (mem_total_mib, mem_available_mib, swap_used_mib) = read_memory_mib();
    let disk_free_mib = read_disk_free_mib(workspace_root);
    HostMetrics {
        cpu_cores,
        load_avg_1m,
        load_avg_5m,
        load_avg_15m,
        mem_total_mib,
        mem_available_mib,
        swap_used_mib,
        disk_free_mib,
    }
}

/// Conservative lower-bound working-set RAM estimate (MiB) from a parsed BAANDI `Config`.
///
/// Accounts for wavefunctions, Davidson subspace/residual work arrays, and real-space FFT grids.
/// Always labeled as a lower bound, never an exact peak RSS guarantee.
pub fn estimate_job_min_ram_mib(cfg: &Config) -> Option<u64> {
    let prep = cfg.prepare().ok()?;
    let n_pw = prep.wavefunctions.vectors().len() as u64;
    let d = prep.grid.dims();
    let fft_pts = (d[0] as u64)
        .saturating_mul(d[1] as u64)
        .saturating_mul(d[2] as u64);
    let n_k = cfg
        .resolved_points()
        .ok()
        .map(|p| p.len() as u64)
        .unwrap_or(1)
        .max(1);
    let spin = if cfg.collinear() { 2u64 } else { 1u64 };
    let n_atoms = cfg.system.atoms.len() as u64;
    let n_bands = cfg
        .scf
        .as_ref()
        .and_then(|s| s.nbands)
        .map(|n| n as u64)
        .unwrap_or_else(|| (n_atoms.saturating_mul(4)).max(8));

    // Complex128 = 16 bytes; Davidson subspace + Hpsi + overlap work buffers ~ 6x wavefunction block.
    let wfc_bytes = n_pw
        .saturating_mul(n_bands)
        .saturating_mul(n_k)
        .saturating_mul(spin)
        .saturating_mul(16)
        .saturating_mul(6);
    // Density, potentials, and workspace FFT grids (~10 grids of complex128/f64).
    let grid_bytes = fft_pts.saturating_mul(16).saturating_mul(10);
    // Base process overhead (~32 MiB).
    let total_bytes = wfc_bytes
        .saturating_add(grid_bytes)
        .saturating_add(32 * 1024 * 1024);
    Some(total_bytes.div_ceil(1024 * 1024))
}

/// Evaluate host metrics against thresholds and optional job requirements.
pub fn evaluate_health(
    metrics: HostMetrics,
    thresholds: &HealthThresholds,
    active_running_jobs: usize,
    allocated_cores: usize,
    requested_cores: usize,
    estimated_job_min_ram_mib: Option<u64>,
) -> HostHealthReport {
    let bypass = std::env::var(HEALTH_BYPASS_ENV)
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on"));

    let mut warnings = Vec::new();
    let mut blockers = Vec::new();

    if let Some(avail) = metrics.mem_available_mib {
        if avail < thresholds.min_free_ram_mib {
            blockers.push(format!(
                "Available RAM is critically low ({avail} MiB < {} MiB minimum); launching a DFT job risks OS freeze or OOM kill.",
                thresholds.min_free_ram_mib
            ));
        } else if avail < thresholds.warn_free_ram_mib {
            warnings.push(format!(
                "Available RAM is modest ({avail} MiB < {} MiB recommended headroom).",
                thresholds.warn_free_ram_mib
            ));
        }
        if let Some(est) = estimated_job_min_ram_mib {
            let needed = est.saturating_mul(5) / 4; // 1.25x lower-bound safety factor
            if avail < needed {
                blockers.push(format!(
                    "Estimated job minimum RAM (~{est} MiB, safety headroom {needed} MiB) exceeds currently available RAM ({avail} MiB)."
                ));
            }
        }
    }

    if let (Some(total), Some(swap)) = (metrics.mem_total_mib, metrics.swap_used_mib)
        && total > 0
        && swap.saturating_mul(2) > total
    {
        warnings.push(format!(
            "Heavy swap usage detected ({swap} MiB used vs {total} MiB physical RAM); system may thrash under additional DFT load."
        ));
    }

    if let Some(disk) = metrics.disk_free_mib {
        if disk < thresholds.min_free_disk_mib {
            blockers.push(format!(
                "Free disk space in workspace is critically low ({disk} MiB < {} MiB minimum).",
                thresholds.min_free_disk_mib
            ));
        } else if disk < thresholds.warn_free_disk_mib {
            warnings.push(format!(
                "Free disk space is low ({disk} MiB < {} MiB recommended).",
                thresholds.warn_free_disk_mib
            ));
        }
    }

    if let Some(l1) = metrics.load_avg_1m {
        let cores = metrics.cpu_cores.max(1) as f64;
        if l1 > cores * thresholds.max_load_factor {
            blockers.push(format!(
                "Host 1-minute load average ({l1:.2}) exceeds {:.1}x CPU cores ({}) — server is severely overloaded.",
                thresholds.max_load_factor, metrics.cpu_cores
            ));
        } else if l1 > cores * thresholds.warn_load_factor {
            warnings.push(format!(
                "Host 1-minute load average ({l1:.2}) exceeds {:.2}x CPU cores ({}).",
                thresholds.warn_load_factor, metrics.cpu_cores
            ));
        }
    }

    let projected_cores = allocated_cores.saturating_add(requested_cores);
    if requested_cores > 0 && projected_cores > metrics.cpu_cores {
        warnings.push(format!(
            "Workspace CPU oversubscription: {allocated_cores} allocated + {requested_cores} requested = {projected_cores} > {} CPU cores.",
            metrics.cpu_cores
        ));
    }

    let status = if !blockers.is_empty() && !bypass {
        "overloaded"
    } else if !warnings.is_empty() || !blockers.is_empty() {
        "degraded"
    } else {
        "healthy"
    };
    let can_launch = status != "overloaded";

    HostHealthReport {
        status: status.into(),
        can_launch,
        metrics,
        active_workspace_running_jobs: active_running_jobs,
        allocated_workspace_cores: allocated_cores,
        estimated_job_min_ram_mib,
        warnings,
        blockers,
    }
}

fn read_loadavg() -> (Option<f64>, Option<f64>, Option<f64>) {
    // Linux: /proc/loadavg
    if let Ok(text) = fs::read_to_string("/proc/loadavg") {
        let mut parts = text.split_whitespace();
        let l1 = parts.next().and_then(|s| s.parse::<f64>().ok());
        let l5 = parts.next().and_then(|s| s.parse::<f64>().ok());
        let l15 = parts.next().and_then(|s| s.parse::<f64>().ok());
        if l1.is_some() {
            return (l1, l5, l15);
        }
    }
    // macOS / BSD: sysctl -n vm.loadavg -> "{ 2.41 3.12 2.98 }"
    if let Ok(out) = Command::new("sysctl").args(["-n", "vm.loadavg"]).output()
        && out.status.success()
        && let Ok(text) = String::from_utf8(out.stdout)
    {
        let nums: Vec<f64> = text
            .split(|c: char| c.is_whitespace() || c == '{' || c == '}')
            .filter_map(|s| s.parse::<f64>().ok())
            .collect();
        if nums.len() >= 3 {
            return (Some(nums[0]), Some(nums[1]), Some(nums[2]));
        }
    }
    (None, None, None)
}

fn read_memory_mib() -> (Option<u64>, Option<u64>, Option<u64>) {
    // Linux: /proc/meminfo
    if let Ok(text) = fs::read_to_string("/proc/meminfo") {
        let mut total_kb = None;
        let mut avail_kb = None;
        let mut free_kb = None;
        let mut swap_total_kb = None;
        let mut swap_free_kb = None;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match key {
                "MemTotal:" => total_kb = Some(val),
                "MemAvailable:" => avail_kb = Some(val),
                "MemFree:" => free_kb = Some(val),
                "SwapTotal:" => swap_total_kb = Some(val),
                "SwapFree:" => swap_free_kb = Some(val),
                _ => {}
            }
        }
        let swap_used_mib = match (swap_total_kb, swap_free_kb) {
            (Some(t), Some(f)) => Some(t.saturating_sub(f) / 1024),
            _ => None,
        };
        if total_kb.is_some() {
            return (
                total_kb.map(|k| k / 1024),
                avail_kb.or(free_kb).map(|k| k / 1024),
                swap_used_mib,
            );
        }
    }

    // macOS: hw.memsize + vm_stat + vm.swapusage
    let total_mib = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|bytes| bytes / (1024 * 1024));

    let avail_mib = Command::new("vm_stat")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|text| parse_macos_vm_stat(&text));

    let swap_used_mib = Command::new("sysctl")
        .args(["-n", "vm.swapusage"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|text| parse_macos_swap_used_mib(&text));

    (total_mib, avail_mib, swap_used_mib)
}

fn parse_macos_vm_stat(text: &str) -> Option<u64> {
    let mut page_size: u64 = 16384;
    let mut avail_pages: u64 = 0;
    let mut saw_any = false;
    for line in text.lines() {
        if let Some(idx) = line.find("page size of ") {
            let rest = &line[idx + "page size of ".len()..];
            if let Some(ps) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                page_size = ps;
            }
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_end_matches('.').parse::<u64>().ok();
        if let Some(pages) = val
            && matches!(
                key,
                "Pages free" | "Pages inactive" | "Pages speculative" | "Pages purgeable"
            )
        {
            avail_pages = avail_pages.saturating_add(pages);
            saw_any = true;
        }
    }
    saw_any.then(|| avail_pages.saturating_mul(page_size) / (1024 * 1024))
}

fn parse_macos_swap_used_mib(text: &str) -> Option<u64> {
    // Format: "total = 2048.00M  used = 512.00M  free = 1536.00M  (encrypted)"
    let idx = text.find("used = ")?;
    let token = text[idx + "used = ".len()..].split_whitespace().next()?;
    if let Some(g) = token.strip_suffix('G') {
        g.parse::<f64>().ok().map(|v| (v * 1024.0).round() as u64)
    } else if let Some(m) = token.strip_suffix('M') {
        m.parse::<f64>().ok().map(|v| v.round() as u64)
    } else if let Some(k) = token.strip_suffix('K') {
        k.parse::<f64>().ok().map(|v| (v / 1024.0).round() as u64)
    } else {
        None
    }
}

fn read_disk_free_mib(path: &Path) -> Option<u64> {
    let out = Command::new("df").arg("-Pk").arg(path).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    // Second line, column 4 (0-indexed 3) is 1024-byte blocks available.
    let line = text.lines().nth(1)?;
    let avail_kb = line.split_whitespace().nth(3)?.parse::<u64>().ok()?;
    Some(avail_kb / 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluate_health_blocks_low_ram_and_extreme_load() {
        let thresholds = HealthThresholds {
            min_free_ram_mib: 512,
            warn_free_ram_mib: 2048,
            min_free_disk_mib: 256,
            warn_free_disk_mib: 2048,
            max_load_factor: 4.0,
            warn_load_factor: 1.25,
        };
        let ok = evaluate_health(
            HostMetrics {
                cpu_cores: 8,
                load_avg_1m: Some(1.5),
                load_avg_5m: Some(1.2),
                load_avg_15m: Some(1.0),
                mem_total_mib: Some(16384),
                mem_available_mib: Some(8192),
                swap_used_mib: Some(128),
                disk_free_mib: Some(50_000),
            },
            &thresholds,
            0,
            0,
            2,
            Some(256),
        );
        assert_eq!(ok.status, "healthy");
        assert!(ok.can_launch);

        let oom = evaluate_health(
            HostMetrics {
                cpu_cores: 8,
                load_avg_1m: Some(1.0),
                load_avg_5m: None,
                load_avg_15m: None,
                mem_total_mib: Some(16384),
                mem_available_mib: Some(200),
                swap_used_mib: Some(12000),
                disk_free_mib: Some(50_000),
            },
            &thresholds,
            1,
            4,
            4,
            Some(500),
        );
        assert_eq!(oom.status, "overloaded");
        assert!(!oom.can_launch);
        assert!(!oom.blockers.is_empty());
    }

    #[test]
    fn macos_vm_stat_and_swap_parsers_work() {
        let sample = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                             50000.
Pages inactive:                           20000.
Pages speculative:                         2000.
Pages purgeable:                           4000.
";
        // (10000 + 20000 + 2000 + 4000) * 16384 / 1048576 = 36000 / 64 = 562 MiB
        assert_eq!(parse_macos_vm_stat(sample), Some(562));
        assert_eq!(
            parse_macos_swap_used_mib("total = 4096.00M  used = 1536.00M  free = 2560.00M"),
            Some(1536)
        );
        assert_eq!(
            parse_macos_swap_used_mib("total = 4.00G  used = 1.50G  free = 2.50G"),
            Some(1536)
        );
    }
}
