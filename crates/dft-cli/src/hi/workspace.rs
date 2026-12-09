//! Multi-job research workspace coordinator, legacy run discovery, DAG lineage,
//! CPU budget accounting, 2-phase plan snapshots, and detached worker spawning.

use crate::{
    config::Config,
    hi::{health, plot, steer},
    monitor, progress, task,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

pub const BAANDI_DIR: &str = ".baandi";
pub const RUNS_DIR: &str = "runs";
pub const WORKSPACE_FILE: &str = "workspace.json";
pub const JOBS_FILE: &str = "jobs.json";
pub const PLANS_DIR: &str = "plans";
pub const WORKER_STATE_FILE: &str = "worker-state.json";
pub const LAUNCH_CLAIM_FILE: &str = "launch.claim";
pub const ACTIVE_WORKSPACE_ENV: &str = "BAANDI_HI_CONFIG_DIR";

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a unique same-directory temporary path for atomic write-and-rename.
pub fn unique_tmp_path(target: &Path) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!(".{name}.tmp.{}.{seq}", std::process::id()))
}

/// Atomically replace `path` via write + fsync + same-directory rename so concurrent readers
/// never observe empty or truncated files.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = unique_tmp_path(path);
    let write_res = (|| -> io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_data()
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", tmp.display()));
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Atomically persist `<run_dir>/worker-state.json` via write-and-rename so readers never observe torn JSON.
pub fn write_worker_state(run_dir: &Path, state: &WorkerState) {
    let dst = run_dir.join(WORKER_STATE_FILE);
    if let Ok(bytes) = serde_json::to_vec_pretty(state) {
        let _ = atomic_write(&dst, &bytes);
    }
}

/// Atomically publish an initial `<run_dir>/worker-state.json` ONLY if the file does not yet exist
/// (`write(tmp) + sync_data + hard_link(tmp, dst)`), so `start_job_from_plan` can never overwrite a
/// fresher state already written by `_hi-worker`.
pub fn write_worker_state_if_absent(run_dir: &Path, state: &WorkerState) {
    let dst = run_dir.join(WORKER_STATE_FILE);
    let Ok(bytes) = serde_json::to_vec_pretty(state) else {
        return;
    };
    let tmp = unique_tmp_path(&dst);
    let wrote = (|| -> io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_data()
    })()
    .is_ok();
    if wrote {
        let _ = fs::hard_link(&tmp, &dst);
    }
    let _ = fs::remove_file(&tmp);
}

/// Exclusive handoff record written atomically via `O_CREAT | O_EXCL` (`create_new(true)`)
/// to make queued cancellation and solver launch strictly mutually exclusive.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaunchClaim {
    /// `"launch"` (worker won exclusive right to spawn solver) or `"cancel"` (canceller won).
    pub winner: String,
    pub pid: u32,
    pub updated_unix: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Atomically claim the `queued -> running` transition gate via `O_CREAT | O_EXCL` (`create_new(true)`).
///
/// Returns `Ok(true)` if the caller won exclusive ownership of `launch.claim`, or `Ok(false)` if
/// the competing side already created it.
pub fn try_claim_launch_gate(run_dir: &Path, claim: &LaunchClaim) -> Result<bool, String> {
    let path = run_dir.join(LAUNCH_CLAIM_FILE);
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
    {
        Ok(mut f) => {
            let bytes = serde_json::to_vec_pretty(claim).map_err(|e| e.to_string())?;
            f.write_all(&bytes)
                .and_then(|()| f.sync_data())
                .map_err(|e| format!("write {}: {e}", path.display()))?;
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(format!("claim {}: {e}", path.display())),
    }
}

pub fn read_launch_claim(run_dir: &Path) -> Option<LaunchClaim> {
    fs::read(run_dir.join(LAUNCH_CLAIM_FILE))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Config directory for cross-session active-workspace pointer (used by Desktop/Web bridges).
pub fn user_config_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os(ACTIVE_WORKSPACE_ENV) {
        return PathBuf::from(dir);
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join("baandi");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".config").join("baandi");
    }
    std::env::temp_dir().join("baandi-config")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveWorkspacePointer {
    pub schema: String,
    pub workspace: String,
    pub updated_unix: f64,
    pub host: String,
}

/// Persist the active workspace path so Desktop/Web MCP bridges switch directories without restart.
pub fn set_active_workspace(root: &Path) -> Result<PathBuf, String> {
    let canonical = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let dir = user_config_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create config dir {}: {e}", dir.display()))?;
    let path = dir.join("active-workspace.json");
    let pointer = ActiveWorkspacePointer {
        schema: "baandi-active-workspace-1".into(),
        workspace: canonical.display().to_string(),
        updated_unix: unix_now(),
        host: progress::host().into(),
    };
    let bytes = serde_json::to_vec_pretty(&pointer).map_err(|e| e.to_string())?;
    atomic_write(&path, &bytes)?;
    Ok(canonical)
}

pub fn get_active_workspace() -> Option<PathBuf> {
    let path = user_config_dir().join("active-workspace.json");
    let bytes = fs::read(&path).ok()?;
    let ptr: ActiveWorkspacePointer = serde_json::from_slice(&bytes).ok()?;
    let p = PathBuf::from(ptr.workspace);
    p.is_dir().then_some(p)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkspaceMeta {
    pub schema: String,
    pub created_unix: f64,
    pub cpu_budget: usize,
    pub next_job_seq: u32,
}

impl Default for WorkspaceMeta {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            schema: "baandi-workspace-1".into(),
            created_unix: unix_now(),
            cpu_budget: cores,
            next_job_seq: 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub managed: bool,
    pub name: String,
    pub task: String,
    pub run_dir: String,
    pub input_path: String,
    pub output_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    pub threads: usize,
    pub ranks: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub created_unix: f64,
    pub input_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_min_ram_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub force_overloaded: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerState {
    pub status: String,
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_pid: Option<u32>,
    pub updated_unix: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "plan_type", rename_all = "snake_case")]
pub enum PlanPayload {
    Job {
        name: String,
        slug: String,
        task: String,
        input_toml: String,
        input_sha256: String,
        threads: usize,
        ranks: usize,
        parent_job_id: Option<String>,
        depends_on: Vec<String>,
        tags: Vec<String>,
        note: Option<String>,
        valid: bool,
        warning_count: usize,
        error_count: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        estimated_min_ram_mib: Option<u64>,
    },
    PolicyChange {
        job_id: String,
        action: steer::SteerAction,
        reason: String,
        observed_cycle: u64,
        observed_maps: usize,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanRecord {
    pub schema: String,
    pub plan_id: String,
    pub created_unix: f64,
    pub consumed: bool,
    pub payload: PlanPayload,
}

#[derive(Clone, Debug, Serialize)]
pub struct JobLiveSummary {
    pub id: String,
    pub managed: bool,
    pub name: String,
    pub task: String,
    pub status: String,
    pub phase: String,
    pub run_dir: String,
    pub input_path: String,
    pub output_dir: String,
    pub parent_job_id: Option<String>,
    pub depends_on: Vec<String>,
    pub threads: usize,
    pub ranks: usize,
    pub pid: Option<u32>,
    pub cycles: usize,
    pub maps: usize,
    pub relax_steps: usize,
    pub last_energy_ha: Option<f64>,
    pub last_dr2_ry: Option<f64>,
    pub last_max_force_ha_bohr: Option<f64>,
    pub converged: Option<bool>,
    pub verified: Option<bool>,
    pub elapsed_s: f64,
    pub warnings: Vec<String>,
    pub detail: Option<String>,
}

pub struct Workspace {
    pub root: PathBuf,
}

impl Workspace {
    pub fn open(root: impl AsRef<Path>) -> Self {
        let root = fs::canonicalize(root.as_ref()).unwrap_or_else(|_| root.as_ref().to_path_buf());
        Self { root }
    }

    pub fn baandi_dir(&self) -> PathBuf {
        self.root.join(BAANDI_DIR)
    }

    pub fn ensure_initialized(&self) -> Result<WorkspaceMeta, String> {
        let dir = self.baandi_dir();
        fs::create_dir_all(dir.join(PLANS_DIR))
            .map_err(|e| format!("create {}: {e}", dir.display()))?;
        let meta_path = dir.join(WORKSPACE_FILE);
        if meta_path.is_file() {
            let bytes =
                fs::read(&meta_path).map_err(|e| format!("read {}: {e}", meta_path.display()))?;
            serde_json::from_slice(&bytes)
                .map_err(|e| format!("parse {}: {e}", meta_path.display()))
        } else {
            let meta = WorkspaceMeta::default();
            self.save_meta(&meta)?;
            Ok(meta)
        }
    }

    pub fn load_meta(&self) -> WorkspaceMeta {
        let meta_path = self.baandi_dir().join(WORKSPACE_FILE);
        fs::read(&meta_path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save_meta(&self, meta: &WorkspaceMeta) -> Result<(), String> {
        let dir = self.baandi_dir();
        fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let bytes = serde_json::to_vec_pretty(meta).map_err(|e| e.to_string())?;
        atomic_write(&dir.join(WORKSPACE_FILE), &bytes)
    }

    /// Load managed jobs, distinguishing a missing `jobs.json` (`Ok(vec![])`) from
    /// an I/O or JSON decode error (`Err(...)`) so corrupt state is never misreported as "job not found".
    pub fn try_load_managed_jobs(&self) -> Result<Vec<JobRecord>, String> {
        let path = self.baandi_dir().join(JOBS_FILE);
        match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| format!("decode {}: {e}", path.display())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(format!("read {}: {e}", path.display())),
        }
    }

    pub fn load_managed_jobs(&self) -> Vec<JobRecord> {
        self.try_load_managed_jobs().unwrap_or_default()
    }

    pub fn save_managed_jobs(&self, jobs: &[JobRecord]) -> Result<(), String> {
        let dir = self.baandi_dir();
        fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let bytes = serde_json::to_vec_pretty(jobs).map_err(|e| e.to_string())?;
        atomic_write(&dir.join(JOBS_FILE), &bytes)
    }

    /// Discover pre-existing manual BAANDI runs in root or immediate subdirectories without modifying them.
    pub fn discover_legacy_jobs(&self, managed: &[JobRecord]) -> Vec<JobRecord> {
        let managed_inputs: BTreeSet<PathBuf> = managed
            .iter()
            .map(|j| self.root.join(&j.input_path))
            .collect();
        let mut out = Vec::new();

        // 1) Root-level input.toml
        let root_input = self.root.join(task::DEFAULT_INPUT);
        if root_input.is_file()
            && !managed_inputs.contains(&root_input)
            && let Some(rec) = self.inspect_legacy_dir("legacy-root", &self.root, &root_input)
        {
            out.push(rec);
        }

        // 2) Immediate subdirectories (excluding hidden dirs, target, runs)
        if let Ok(entries) = fs::read_dir(&self.root) {
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for sub in subdirs {
                let Some(name) = sub.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if name.starts_with('.') || name == RUNS_DIR || name == "target" {
                    continue;
                }
                let inp = sub.join(task::DEFAULT_INPUT);
                if inp.is_file() && !managed_inputs.contains(&inp) {
                    let id = format!("legacy-{}", slugify(name));
                    if let Some(rec) = self.inspect_legacy_dir(&id, &sub, &inp) {
                        out.push(rec);
                    }
                }
            }
        }
        out
    }

    fn inspect_legacy_dir(&self, id: &str, dir: &Path, input_path: &Path) -> Option<JobRecord> {
        let text = fs::read_to_string(input_path).ok()?;
        let val: toml::Value = toml::from_str(&text).unwrap_or(toml::Value::Integer(0));
        let task_name = val
            .get("task")
            .and_then(|t| t.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("scf")
            .to_string();
        let out_rel = task::output_dir(&val);
        let out_abs = if out_rel.is_absolute() {
            out_rel
        } else {
            dir.join(out_rel)
        };
        let threads = extract_threads(&val);
        let run_rel = relative_display(&self.root, dir);
        let input_rel = relative_display(&self.root, input_path);
        let output_rel = relative_display(&self.root, &out_abs);
        let name = val
            .get("system")
            .and_then(|s| s.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or(id)
            .to_string();
        Some(JobRecord {
            id: id.to_string(),
            managed: false,
            name,
            task: task_name,
            run_dir: run_rel,
            input_path: input_rel,
            output_dir: output_rel,
            parent_job_id: None,
            depends_on: Vec::new(),
            threads,
            ranks: 1,
            tags: vec!["legacy".into()],
            note: Some("Auto-discovered existing BAANDI run".into()),
            created_unix: 0.0,
            input_sha256: sha256_hex(text.as_bytes()),
            worker_pid: None,
            estimated_min_ram_mib: None,
            force_overloaded: false,
        })
    }

    /// Return all jobs (managed + discovered legacy runs), propagating any `jobs.json` decode error.
    pub fn try_all_jobs(&self) -> Result<Vec<JobRecord>, String> {
        let mut jobs = self.try_load_managed_jobs()?;
        let legacy = self.discover_legacy_jobs(&jobs);
        jobs.extend(legacy);
        Ok(jobs)
    }

    /// Return all jobs (managed + discovered legacy runs).
    pub fn all_jobs(&self) -> Vec<JobRecord> {
        self.try_all_jobs().unwrap_or_default()
    }

    pub fn try_find_job(&self, job_id: &str) -> Result<Option<JobRecord>, String> {
        Ok(self.try_all_jobs()?.into_iter().find(|j| j.id == job_id))
    }

    pub fn find_job(&self, job_id: &str) -> Option<JobRecord> {
        self.all_jobs().into_iter().find(|j| j.id == job_id)
    }

    pub fn resolve_path(&self, rel_or_abs: &str) -> PathBuf {
        let p = Path::new(rel_or_abs);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }

    /// Fold live liveness, `progress.jsonl`, `results.json`, and `worker-state.json` into a summary.
    pub fn job_live_summary(&self, job: &JobRecord) -> JobLiveSummary {
        let out_dir = self.resolve_path(&job.output_dir);
        let run_dir = self.resolve_path(&job.run_dir);
        let lock = progress::read_lock(&out_dir);
        let lock_alive = lock
            .as_ref()
            .is_some_and(|l| matches!(progress::liveness(l), progress::Liveness::Alive));
        let read_worker_state = || -> Option<WorkerState> {
            fs::read(run_dir.join(WORKER_STATE_FILE))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
        };
        let mut worker_state = read_worker_state();
        let worker_alive = worker_state
            .as_ref()
            .is_some_and(|w| progress::pid_alive(w.pid));
        // The worker writes its final state (blocked, cancelled, completed, ...) before it
        // exits. A `queued`/`running` state read just before that write, followed by the
        // liveness check seeing the exit, would be misreported as "worker exited while
        // queued" (issue #176); re-read once the exit has been observed.
        if !worker_alive
            && worker_state
                .as_ref()
                .is_some_and(|w| matches!(w.status.as_str(), "queued" | "running"))
        {
            worker_state = read_worker_state();
        }
        let solver_alive = worker_state
            .as_ref()
            .and_then(|w| w.solver_pid)
            .is_some_and(progress::pid_alive);

        let prog_text = fs::read_to_string(out_dir.join(progress::FILE)).unwrap_or_default();
        let state = monitor::State::parse(&prog_text);

        let results: Option<Value> = fs::read(out_dir.join("results.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());

        let last_cycle = state.cycles.last();
        let last_map = last_cycle.and_then(|c| c.maps.last());
        let last_step = state.steps.last();

        let mut last_energy_ha = last_step
            .map(|s| s.energy_ha)
            .or_else(|| last_map.and_then(|m| m.energy_ha));
        let mut converged = last_cycle.and_then(|c| c.end.and_then(|(_, conv)| conv));
        let mut verified = None;

        if let Some(res) = &results {
            if last_energy_ha.is_none() {
                last_energy_ha = res["energies"]["total_ha"]
                    .as_f64()
                    .or_else(|| res["total_energy_ha"].as_f64())
                    .or_else(|| res["energy_ha"].as_f64());
            }
            if converged.is_none() {
                converged = res["converged"].as_bool();
            }
            verified = res["verified"]
                .as_bool()
                .or_else(|| res["verification"]["passed"].as_bool());
        }

        let mut detail = state
            .end
            .as_ref()
            .and_then(|e| e["message"].as_str().map(str::to_string));

        let status = if lock_alive || solver_alive {
            "running".to_string()
        } else if let Some(ws) = &worker_state
            && ws.status == "cancelled"
        {
            detail = ws.detail.clone();
            "cancelled".to_string()
        } else if let Some(ws) = &worker_state
            && ws.status == "blocked"
        {
            detail = ws.detail.clone();
            "blocked".to_string()
        } else if let Some(ws) = &worker_state
            && ws.status == "queued"
            && worker_alive
        {
            detail = ws.detail.clone();
            "queued".to_string()
        } else if let Some(end) = &state.end {
            end["status"].as_str().unwrap_or("completed").to_string()
        } else if results.is_some() {
            match converged {
                Some(false) => "not_converged".to_string(),
                _ => "completed".to_string(),
            }
        } else if let Some(ws) = &worker_state {
            detail = ws.detail.clone();
            if (ws.status == "queued" || ws.status == "running") && !worker_alive {
                let cancelled_in_audit = steer::read_audit(&out_dir).iter().any(|e| {
                    e["outcome"].as_str() == Some("applied")
                        && e["action"]["kind"].as_str() == Some("cancel")
                });
                if cancelled_in_audit {
                    "cancelled".to_string()
                } else {
                    detail = Some(format!(
                        "worker process (pid {}) exited while {}",
                        ws.pid, ws.status
                    ));
                    "failed".to_string()
                }
            } else {
                ws.status.clone()
            }
        } else {
            "idle".to_string()
        };

        let warnings: Vec<String> = state
            .events
            .iter()
            .filter(|(_, msg)| {
                msg.contains("warning") || msg.contains("stall") || msg.contains("failed")
            })
            .map(|(_, msg)| msg.clone())
            .collect();

        let maps_total: usize = state.cycles.iter().map(|c| c.maps.len()).sum();

        JobLiveSummary {
            id: job.id.clone(),
            managed: job.managed,
            name: job.name.clone(),
            task: job.task.clone(),
            status,
            phase: if state.phase.is_empty() {
                "none".into()
            } else {
                state.phase
            },
            run_dir: job.run_dir.clone(),
            input_path: job.input_path.clone(),
            output_dir: job.output_dir.clone(),
            parent_job_id: job.parent_job_id.clone(),
            depends_on: job.depends_on.clone(),
            threads: job.threads,
            ranks: job.ranks,
            pid: lock
                .map(|l| l.pid)
                .or_else(|| worker_state.map(|w| w.pid))
                .or(job.worker_pid),
            cycles: state.cycles.len(),
            maps: maps_total,
            relax_steps: state.steps.len(),
            last_energy_ha,
            last_dr2_ry: last_map.map(|m| m.dr2_ry),
            last_max_force_ha_bohr: last_step.map(|s| s.max_force_ha_bohr),
            converged,
            verified,
            elapsed_s: state.elapsed_s,
            warnings,
            detail,
        }
    }

    /// Extract policy-applied markers from a job's `progress.jsonl` for SCF plot overlays.
    pub fn policy_markers(&self, job: &JobRecord) -> Vec<plot::PolicyMarker> {
        let out_dir = self.resolve_path(&job.output_dir);
        let Ok(text) = fs::read_to_string(out_dir.join(progress::FILE)) else {
            return Vec::new();
        };
        let mut markers = Vec::new();
        let mut map_count = 0usize;
        for line in text.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            match v["event"].as_str() {
                Some("scf_start") => map_count = 0,
                Some("scf_map") => map_count += 1,
                Some("policy_applied") => {
                    let mut parts = Vec::new();
                    if let Some(b) = v["mixing_beta"].as_f64() {
                        parts.push(format!("beta={b:.3}"));
                    }
                    if let Some(h) = v["mixing_history"].as_u64() {
                        parts.push(format!("hist={h}"));
                    }
                    if let Some(t) = v["threshold_ry"].as_f64() {
                        parts.push(format!("thr={t:.1e}"));
                    }
                    let label = if parts.is_empty() {
                        "policy".into()
                    } else {
                        parts.join(",")
                    };
                    markers.push(plot::PolicyMarker {
                        map_index: map_count.max(1),
                        label,
                    });
                }
                _ => {}
            }
        }
        markers
    }

    /// Compute workspace CPU budget and currently allocated cores across live jobs.
    pub fn cpu_budget_status(&self) -> (usize, usize, usize) {
        let meta = self.load_meta();
        let total = meta.cpu_budget.max(1);
        let allocated: usize = self
            .all_jobs()
            .iter()
            .filter(|j| self.job_live_summary(j).status == "running")
            .map(|j| j.threads.saturating_mul(j.ranks.max(1)))
            .sum();
        let available = total.saturating_sub(allocated);
        (total, allocated, available)
    }

    /// Probe live host CPU load, RAM, swap, and workspace disk space against safety thresholds.
    pub fn host_health(
        &self,
        requested_cores: usize,
        estimated_job_min_ram_mib: Option<u64>,
    ) -> health::HostHealthReport {
        let summaries: Vec<JobLiveSummary> = self
            .all_jobs()
            .iter()
            .map(|j| self.job_live_summary(j))
            .collect();
        let running_jobs = summaries.iter().filter(|j| j.status == "running").count();
        let allocated_cores: usize = summaries
            .iter()
            .filter(|j| j.status == "running")
            .map(|j| j.threads.saturating_mul(j.ranks.max(1)))
            .sum();
        let metrics = health::probe_host(&self.root);
        let thresholds = health::HealthThresholds::for_workspace(&self.baandi_dir());
        health::evaluate_health(
            metrics,
            &thresholds,
            running_jobs,
            allocated_cores,
            requested_cores,
            estimated_job_min_ram_mib,
        )
    }

    /// Scan workspace for structure files, UPF files, jobs, and compute budget.
    pub fn inspect(&self) -> Value {
        let mut structures = Vec::new();
        let mut upfs = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.root) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                if !p.is_file() {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let lower = name.to_ascii_lowercase();
                if name == "POSCAR"
                    || name == "CONTCAR"
                    || lower.ends_with(".vasp")
                    || lower.ends_with(".xyz")
                    || lower.ends_with(".extxyz")
                    || lower.ends_with(".cif")
                {
                    structures.push(name.to_string());
                } else if lower.ends_with(".upf") {
                    upfs.push(name.to_string());
                }
            }
        }
        let pseudo_dir = std::env::var("PSEUDO_DIR").ok();
        let mut pseudo_dir_upfs = Vec::new();
        if let Some(pd) = &pseudo_dir
            && let Ok(entries) = fs::read_dir(pd)
        {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file()
                    && let Some(n) = p.file_name().and_then(|s| s.to_str())
                    && n.to_ascii_lowercase().ends_with(".upf")
                {
                    pseudo_dir_upfs.push(n.to_string());
                }
            }
            pseudo_dir_upfs.sort();
        }

        let jobs: Vec<JobLiveSummary> = self
            .all_jobs()
            .iter()
            .map(|j| self.job_live_summary(j))
            .collect();
        let (cpu_total, cpu_allocated, cpu_available) = self.cpu_budget_status();
        let host_health = self.host_health(0, None);

        json!({
            "workspace": self.root.display().to_string(),
            "structures": structures,
            "workspace_upfs": upfs,
            "pseudo_dir": pseudo_dir,
            "pseudo_dir_upfs": pseudo_dir_upfs,
            "host_health": host_health,
            "cpu_budget": {
                "total_cores": cpu_total,
                "allocated_cores": cpu_allocated,
                "available_cores": cpu_available,
            },
            "jobs": jobs,
            "summary": {
                "total_jobs": jobs.len(),
                "running": jobs.iter().filter(|j| j.status == "running").count(),
                "queued": jobs.iter().filter(|j| j.status == "queued").count(),
                "completed": jobs.iter().filter(|j| j.status == "completed").count(),
                "legacy": jobs.iter().filter(|j| !j.managed).count(),
            }
        })
    }

    pub fn save_plan(&self, plan: &PlanRecord) -> Result<(), String> {
        self.ensure_initialized()?;
        let path = self
            .baandi_dir()
            .join(PLANS_DIR)
            .join(format!("{}.json", plan.plan_id));
        let bytes = serde_json::to_vec_pretty(plan).map_err(|e| e.to_string())?;
        atomic_write(&path, &bytes)
    }

    pub fn load_plan(&self, plan_id: &str) -> Result<PlanRecord, String> {
        if !plan_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!("invalid plan_id: {plan_id:?}"));
        }
        let path = self
            .baandi_dir()
            .join(PLANS_DIR)
            .join(format!("{plan_id}.json"));
        let bytes = fs::read(&path)
            .map_err(|_| format!("unknown plan_id {plan_id:?}; create a plan first"))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("corrupt plan {plan_id}: {e}"))
    }

    /// Create a validated `JobPlan` without starting any process or mutating existing runs.
    #[allow(clippy::too_many_arguments)]
    pub fn create_job_plan(
        &self,
        name: Option<&str>,
        input_toml: &str,
        threads_override: Option<usize>,
        ranks: usize,
        parent_job_id: Option<String>,
        depends_on: Vec<String>,
        tags: Vec<String>,
        note: Option<String>,
    ) -> Result<(PlanRecord, Value, Option<Vec<u8>>), String> {
        self.ensure_initialized()?;

        // Verify referenced parent and dependencies exist
        if let Some(pid) = &parent_job_id
            && self.try_find_job(pid)?.is_none()
        {
            return Err(format!("parent_job_id {pid:?} not found in workspace"));
        }
        for dep in &depends_on {
            if self.try_find_job(dep)?.is_none() {
                return Err(format!("depends_on job {dep:?} not found in workspace"));
            }
        }

        // Write temporary input in workspace root so relative structure/UPF paths resolve identically.
        let tmp_dir = self.baandi_dir().join("tmp-validate");
        fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
        let tmp_input = self.root.join(".baandi-plan-validate.tmp.toml");
        fs::write(&tmp_input, input_toml).map_err(|e| format!("write temp input: {e}"))?;
        let validation = crate::config::preflight::inspect(&tmp_input);
        let parsed = Config::parse_at(input_toml, &tmp_input).ok();
        let _ = fs::remove_file(&tmp_input);

        let val_toml: toml::Value = toml::from_str(input_toml).unwrap_or(toml::Value::Integer(0));
        let task_name = val_toml
            .get("task")
            .and_then(|t| t.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("scf")
            .to_string();
        let derived_name = name
            .map(str::to_string)
            .or_else(|| {
                val_toml
                    .get("system")
                    .and_then(|s| s.get("name"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| task_name.clone());
        let slug = slugify(&derived_name);
        let threads = threads_override.unwrap_or_else(|| extract_threads(&val_toml));
        let valid = validation["valid"].as_bool().unwrap_or(false);
        let findings = validation["findings"].as_array();
        let error_count = findings
            .map(|arr| {
                arr.iter()
                    .filter(|f| f["severity"].as_str() == Some("error"))
                    .count()
            })
            .unwrap_or(0);
        let warning_count = findings
            .map(|arr| {
                arr.iter()
                    .filter(|f| f["severity"].as_str() == Some("warning"))
                    .count()
            })
            .unwrap_or(0);

        let input_sha256 = sha256_hex(input_toml.as_bytes());
        let plan_id = format!(
            "plan-{}-{}",
            &input_sha256[..8],
            (unix_now() * 1000.0) as u64 % 1_000_000
        );

        let (total_cores, allocated_cores, available_cores) = self.cpu_budget_status();
        let requested_cores = threads.saturating_mul(ranks.max(1));
        let budget_warning = if depends_on.is_empty() && requested_cores > available_cores {
            Some(format!(
                "Requested {requested_cores} core(s) exceeds currently available {available_cores}/{total_cores} core(s) ({allocated_cores} allocated). Consider lowering [scf].threads or queueing via depends_on."
            ))
        } else {
            None
        };

        // Optional structure preview PNG
        let preview_png = parsed.as_ref().and_then(|cfg| {
            let prep = cfg.prepare().ok()?;
            let lat = prep.cell.lattice_columns_bohr();
            let atoms: Vec<(String, [f64; 3])> = cfg
                .system
                .atoms
                .iter()
                .map(|a| {
                    let f = a.fractional;
                    let cart = [
                        lat[0][0] * f[0] + lat[0][1] * f[1] + lat[0][2] * f[2],
                        lat[1][0] * f[0] + lat[1][1] * f[1] + lat[1][2] * f[2],
                        lat[2][0] * f[0] + lat[2][1] * f[1] + lat[2][2] * f[2],
                    ];
                    (a.species.clone(), cart)
                })
                .collect();
            Some(plot::render_structure_preview(
                &format!("Plan Preview: {derived_name} ({task_name})"),
                lat,
                &atoms,
            ))
        });

        let estimated_min_ram_mib = parsed.as_ref().and_then(health::estimate_job_min_ram_mib);
        let host_health = self.host_health(
            if depends_on.is_empty() {
                requested_cores
            } else {
                0
            },
            estimated_min_ram_mib,
        );

        let plan = PlanRecord {
            schema: "baandi-plan-1".into(),
            plan_id: plan_id.clone(),
            created_unix: unix_now(),
            consumed: false,
            payload: PlanPayload::Job {
                name: derived_name.clone(),
                slug,
                task: task_name.clone(),
                input_toml: input_toml.to_string(),
                input_sha256: input_sha256.clone(),
                threads,
                ranks: ranks.max(1),
                parent_job_id: parent_job_id.clone(),
                depends_on: depends_on.clone(),
                tags: tags.clone(),
                note: note.clone(),
                valid,
                warning_count,
                error_count,
                estimated_min_ram_mib,
            },
        };
        self.save_plan(&plan)?;

        let card = json!({
            "plan_id": plan_id,
            "name": derived_name,
            "task": task_name,
            "valid": valid,
            "error_count": error_count,
            "warning_count": warning_count,
            "input_sha256": input_sha256,
            "resources": {
                "threads": threads,
                "ranks": ranks.max(1),
                "estimated_min_ram_mib": estimated_min_ram_mib,
                "workspace_total_cores": total_cores,
                "workspace_allocated_cores": allocated_cores,
                "workspace_available_cores": available_cores,
                "budget_warning": budget_warning,
            },
            "host_health": host_health,
            "lineage": {
                "parent_job_id": parent_job_id,
                "depends_on": depends_on,
            },
            "validation": validation,
            "next_step": if !valid {
                "Input failed preflight validation. Fix the reported errors and call plan_job again."
            } else if !host_health.can_launch {
                "Host health check reports OVERLOADED (insufficient RAM/disk or extreme load). Free host resources or queue via depends_on before calling start_job."
            } else {
                "Present this Plan Card to the user; once confirmed, call start_job(plan_id)."
            }
        });
        Ok((plan, card, preview_png))
    }

    /// Consume a validated `JobPlan`, check host health, materialize `runs/NNN-<slug>/`,
    /// and spawn a detached worker using atomic metadata publication.
    pub fn start_job_from_plan(
        &self,
        plan_id: &str,
        force_overloaded: bool,
    ) -> Result<Value, String> {
        let mut plan = self.load_plan(plan_id)?;
        if plan.consumed {
            return Err(format!("plan {plan_id:?} has already been executed"));
        }
        let PlanPayload::Job {
            name,
            slug,
            task,
            input_toml,
            input_sha256,
            threads,
            ranks,
            parent_job_id,
            depends_on,
            tags,
            note,
            valid,
            estimated_min_ram_mib,
            ..
        } = plan.payload.clone()
        else {
            return Err(format!("plan {plan_id:?} is not a job plan"));
        };
        if !valid {
            return Err(format!(
                "plan {plan_id:?} failed preflight validation and cannot be started"
            ));
        }

        // Server readiness guard: refuse launch if host is critically low on RAM/disk or severely overloaded.
        let req_cores = if depends_on.is_empty() {
            threads.saturating_mul(ranks.max(1))
        } else {
            0
        };
        let host_health = self.host_health(req_cores, estimated_min_ram_mib);
        if !host_health.can_launch && !force_overloaded {
            return Err(format!(
                "refusing to start job on overloaded host (status={}): {}; resolve resource pressure, queue via depends_on, or pass force=true only with explicit user confirmation",
                host_health.status,
                host_health.blockers.join(" | ")
            ));
        }

        let mut meta = self.ensure_initialized()?;
        let seq = meta.next_job_seq;
        meta.next_job_seq += 1;
        self.save_meta(&meta)?;

        let job_id = format!("j{seq:03}");
        let dir_name = format!("{seq:03}-{slug}");
        let run_dir_rel = format!("{RUNS_DIR}/{dir_name}");
        let run_dir_abs = self.root.join(&run_dir_rel);
        let out_dir_abs = run_dir_abs.join("results");
        fs::create_dir_all(&out_dir_abs)
            .map_err(|e| format!("create {}: {e}", out_dir_abs.display()))?;

        // Rebase relative paths from workspace root so input.toml inside runs/NNN-slug/ works standalone!
        let normalized_toml = normalize_input_for_run_dir(&input_toml, &self.root, &run_dir_abs)?;
        let input_rel = format!("{run_dir_rel}/input.toml");
        let output_rel = format!("{run_dir_rel}/results");
        atomic_write(&run_dir_abs.join("input.toml"), normalized_toml.as_bytes())?;

        let mut record = JobRecord {
            id: job_id.clone(),
            managed: true,
            name: name.clone(),
            task: task.clone(),
            run_dir: run_dir_rel.clone(),
            input_path: input_rel.clone(),
            output_dir: output_rel.clone(),
            parent_job_id,
            depends_on: depends_on.clone(),
            threads,
            ranks,
            tags,
            note,
            created_unix: unix_now(),
            input_sha256,
            worker_pid: None,
            estimated_min_ram_mib,
            force_overloaded,
        };

        // Atomically write per-run metadata and jobs.json BEFORE spawning so workers never read partial JSON.
        let run_json_bytes = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
        atomic_write(&run_dir_abs.join("run.json"), &run_json_bytes)?;

        let mut jobs = self.try_load_managed_jobs()?;
        jobs.push(record.clone());
        self.save_managed_jobs(&jobs)?;

        // Spawn detached background worker using the current `baandi` binary.
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let log_file = fs::File::create(out_dir_abs.join("worker.log"))
            .map_err(|e| format!("create worker.log: {e}"))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("clone worker.log: {e}"))?;

        let mut child = Command::new(&exe)
            .arg("_hi-worker")
            .arg("--workspace")
            .arg(&self.root)
            .arg("--job-id")
            .arg(&job_id)
            .current_dir(&run_dir_abs)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .spawn()
            .map_err(|e| format!("spawn detached worker: {e}"))?;

        let pid = child.id();
        record.worker_pid = Some(pid);
        // Reap exited detached workers in a background waiter thread so long-lived `baandi mcp`
        // processes never accumulate `<defunct>` zombie workers on Linux/macOS (if `baandi mcp`
        // exits first, the worker stays detached and is reparented to init/PID 1).
        std::thread::spawn(move || {
            let _ = child.wait();
        });

        // Atomically create initial worker state ONLY if the worker hasn't already published its own.
        let init_status = if depends_on.is_empty() {
            "running"
        } else {
            "queued"
        };
        let ws = WorkerState {
            status: init_status.into(),
            pid,
            solver_pid: None,
            updated_unix: unix_now(),
            detail: if depends_on.is_empty() {
                None
            } else {
                Some(format!(
                    "waiting for dependencies: {}",
                    depends_on.join(", ")
                ))
            },
        };
        write_worker_state_if_absent(&run_dir_abs, &ws);

        // Atomically update worker_pid in jobs.json (rename never truncates visible file for concurrent readers).
        if let Some(slot) = jobs.iter_mut().find(|j| j.id == job_id) {
            slot.worker_pid = Some(pid);
        }
        self.save_managed_jobs(&jobs)?;

        plan.consumed = true;
        self.save_plan(&plan)?;

        Ok(json!({
            "job_id": job_id,
            "name": name,
            "task": task,
            "status": init_status,
            "pid": pid,
            "run_dir": run_dir_rel,
            "input_path": input_rel,
            "output_dir": output_rel,
            "depends_on": depends_on,
            "detached": true,
            "host_health": host_health,
            "note": "Calculation is running in a detached background worker. You can keep chatting, inspect plots via get_job_status, or launch additional jobs."
        }))
    }

    /// Verify that a job's configured/observed driver supports safe-point steering
    /// (independent of current lifecycle state).
    pub fn check_steerable_driver(&self, job: &JobRecord) -> Result<(), String> {
        if !job.managed {
            return Err(format!(
                "job {:?} is an unmanaged legacy run without a BAANDI steering channel; safe-point control is unsupported",
                job.id
            ));
        }
        let out_dir = self.resolve_path(&job.output_dir);
        if let Ok(prog_text) = fs::read_to_string(out_dir.join(progress::FILE)) {
            for line in prog_text.lines().rev() {
                if let Ok(v) = serde_json::from_str::<Value>(line)
                    && v["event"].as_str() == Some("driver")
                {
                    if v["steerable"].as_bool() == Some(false) {
                        let drv = v["driver"].as_str().unwrap_or("non-reference");
                        return Err(format!(
                            "job {:?} is running on non-steerable driver {:?}; safe-point control/policy commands are unsupported",
                            job.id, drv
                        ));
                    }
                    break;
                }
            }
        }
        // Static driver resolution catches strict oracle immediately (even before `driver` event is flushed).
        let input_abs = self.resolve_path(&job.input_path);
        if let Ok(Some(run_cfg)) = crate::run_config::resolve_file(&input_abs) {
            let _guard = run_cfg.enter();
            if let Ok(text) = fs::read_to_string(&input_abs)
                && let Ok(cfg) = Config::parse_at(&text, &input_abs)
            {
                let sel = crate::driver_select::select(
                    &cfg,
                    crate::driver_select::Mode::Classic,
                    crate::driver_select::Command::Run,
                    &[],
                );
                if !sel.reference() {
                    return Err(format!(
                        "job {:?} selected the strict_oracle driver ({}); safe-point control/policy commands are unsupported",
                        job.id,
                        sel.reason.unwrap_or("strict oracle")
                    ));
                }
            }
        }
        Ok(())
    }

    /// Verify that a running job can actually consume safe-point steering commands.
    ///
    /// Rejects terminal/idle jobs, unmanaged legacy runs, and non-steerable drivers
    /// (such as the strict validation oracle via `BAANDI_REFERENCE_STRICT=on`,
    /// `[performance] reference_strict = true`, or G4D fallback).
    pub fn check_steerable(&self, job: &JobRecord, summary: &JobLiveSummary) -> Result<(), String> {
        if summary.status != "running" {
            return Err(format!(
                "job {:?} is {:?}, not running; safe-point control/policy commands apply only to active running jobs",
                job.id, summary.status
            ));
        }
        self.check_steerable_driver(job)
    }

    /// Cancel a queued job with strict mutual exclusion against `_hi-worker`'s `queued -> running`
    /// solver launch via atomic `O_CREAT | O_EXCL` ownership of `<run_dir>/launch.claim`.
    ///
    /// Protocol:
    /// 1. Enqueue `Cancel` into `steer.jsonl` FIRST (without recording `applied`), so if the worker
    ///    already owns launch, the solver consumes `Cancel` at its first safe point.
    /// 2. Atomically attempt `try_claim_launch_gate(winner = "cancel")`:
    ///    - **Canceller wins (`Ok(true)`)**: `_hi-worker` is guaranteed unable to win `launch.claim`
    ///      and will never spawn the solver. Wait cooperatively for `_hi-worker` to exit (falling back
    ///      to SIGTERM only if wedged, which can never orphan a solver because no solver was launched),
    ///      then confirm exit + absence of `results.json` before persisting `applied` audit & `cancelled`.
    ///    - **Worker already won (`Ok(false)`, `winner == "launch"`)**: NEVER kill `_hi-worker` and
    ///      NEVER write `applied` prematurely. Wait briefly for solver launch/terminal state; if the
    ///      solver is running/launching on a steerable driver, return `cancel_queued_for_safe_point`
    ///      so only the solver records `applied` when cancellation actually takes effect.
    pub fn cancel_queued_job(&self, job: &JobRecord, reason: &str) -> Result<Value, String> {
        let run_dir = self.resolve_path(&job.run_dir);
        let out_dir = self.resolve_path(&job.output_dir);

        let read_ws = || -> Option<WorkerState> {
            fs::read(run_dir.join(WORKER_STATE_FILE))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
        };
        let solver_is_live = |ws: &Option<WorkerState>| -> bool {
            let lock_alive = progress::read_lock(&out_dir)
                .is_some_and(|l| matches!(progress::liveness(&l), progress::Liveness::Alive));
            let spid_alive = ws
                .as_ref()
                .and_then(|w| w.solver_pid)
                .is_some_and(progress::pid_alive);
            lock_alive || spid_alive
        };

        // Step 1: Enqueue `Cancel` into steer.jsonl FIRST so both queued-loop and handoff-to-solver see it.
        let cmd_id = format!(
            "ctrl-{}-{}",
            job.id,
            (unix_now() * 1000.0) as u64 % 1_000_000
        );
        let cmd = steer::new_command(
            cmd_id.clone(),
            None,
            "baandi-hi-user",
            reason,
            steer::SteerAction::Cancel,
        );
        let steer_path = steer::enqueue(&out_dir, &cmd)?;

        // Step 2: Compete atomically for exclusive ownership of `launch.claim` (`O_CREAT | O_EXCL`).
        let cancel_claim = LaunchClaim {
            winner: "cancel".into(),
            pid: std::process::id(),
            updated_unix: unix_now(),
            command_id: Some(cmd_id.clone()),
            reason: Some(reason.to_string()),
        };
        let won_claim = try_claim_launch_gate(&run_dir, &cancel_claim)?;

        if !won_claim {
            // `launch.claim` already exists — inspect whether worker won launch or cancel already claimed.
            let existing = (0..10).find_map(|_| {
                if let Some(c) = read_launch_claim(&run_dir) {
                    return Some(c);
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
                None
            });
            if existing.as_ref().is_some_and(|c| c.winner == "cancel") {
                // Another cancel (or worker's own queued-loop cancel) already claimed cancellation.
                let pid = read_ws().map(|w| w.pid).or(job.worker_pid);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while std::time::Instant::now() < deadline {
                    if pid.is_none_or(|p| !progress::pid_alive(p)) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                let fresh = self.job_live_summary(job);
                if fresh.status == "cancelled" {
                    return Ok(json!({
                        "job_id": job.id,
                        "command_id": cmd_id,
                        "action": "cancel",
                        "reason": reason,
                        "status": "cancelled",
                        "worker_exited": pid.is_none_or(|p| !progress::pid_alive(p)),
                        "note": "Queued job cancelled cleanly by cooperative handoff."
                    }));
                }
                return Err(format!(
                    "job {:?} is in state {:?}; cancellation not marked applied",
                    job.id, fresh.status
                ));
            }

            // Worker WON `launch.claim` (`winner == "launch"`):
            // NEVER SIGTERM `_hi-worker` and NEVER write `applied` prematurely!
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(800);
            while std::time::Instant::now() < deadline {
                let ws = read_ws();
                if solver_is_live(&ws) {
                    let fresh = self.job_live_summary(job);
                    if fresh.status == "cancelled" {
                        return Ok(json!({
                            "job_id": job.id,
                            "command_id": cmd_id,
                            "action": "cancel",
                            "reason": reason,
                            "status": "cancelled",
                            "worker_exited": true,
                            "note": "Solver cancelled cleanly at safe point."
                        }));
                    }
                    self.check_steerable_driver(job)?;
                    return Ok(json!({
                        "job_id": job.id,
                        "command_id": cmd_id,
                        "action": "cancel",
                        "reason": reason,
                        "queued_to": steer_path.display().to_string(),
                        "status": "cancel_queued_for_safe_point",
                        "note": "Worker won atomic launch gate before cancel; Cancel is queued in steer.jsonl for safe-point termination by the solver."
                    }));
                }
                if let Some(w) = &ws
                    && !matches!(w.status.as_str(), "queued" | "running")
                    && !progress::pid_alive(w.pid)
                {
                    if w.status == "cancelled" {
                        return Ok(json!({
                            "job_id": job.id,
                            "command_id": cmd_id,
                            "action": "cancel",
                            "reason": reason,
                            "status": "cancelled",
                            "worker_exited": true,
                            "note": "Solver cancelled cleanly at safe point."
                        }));
                    }
                    return Err(format!(
                        "job {:?} reached terminal state {:?} before cancellation could be applied",
                        job.id, w.status
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }

            // Worker won launch and is still alive transitioning into solver spawn.
            let ws_now = read_ws();
            let worker_pid = ws_now.as_ref().map(|w| w.pid).or(job.worker_pid);
            if worker_pid.is_some_and(progress::pid_alive) {
                self.check_steerable_driver(job)?;
                return Ok(json!({
                    "job_id": job.id,
                    "command_id": cmd_id,
                    "action": "cancel",
                    "reason": reason,
                    "queued_to": steer_path.display().to_string(),
                    "status": "cancel_queued_for_safe_point",
                    "note": "Worker won atomic launch gate and is spawning the solver; Cancel is queued in steer.jsonl for safe-point termination."
                }));
            }
            let fresh = self.job_live_summary(job);
            if fresh.status == "cancelled" {
                return Ok(json!({
                    "job_id": job.id,
                    "command_id": cmd_id,
                    "action": "cancel",
                    "reason": reason,
                    "status": "cancelled",
                    "worker_exited": true,
                    "note": "Job cancelled cleanly at safe point."
                }));
            }
            return Err(format!(
                "job {:?} reached state {:?} after launch claim before cancellation could be applied",
                job.id, fresh.status
            ));
        }

        // Canceller WON `launch.claim` (`winner == "cancel"`):
        // `_hi-worker` CANNOT spawn a solver now. Wait cooperatively for `_hi-worker` to observe
        // `steer.jsonl` / `launch.claim` and exit cleanly.
        let pid = read_ws().map(|w| w.pid).or(job.worker_pid);
        let coop_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while std::time::Instant::now() < coop_deadline {
            if pid.is_none_or(|p| !progress::pid_alive(p)) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }

        // Only if `_hi-worker` failed to exit cooperatively (wedged), terminate it cleanly;
        // because canceller owns `launch.claim`, no solver child can have been spawned.
        if let Some(p) = pid
            && progress::pid_alive(p)
        {
            let _ = Command::new("kill")
                .args(["-TERM", &p.to_string()])
                .status();
            let term_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < term_deadline && progress::pid_alive(p) {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            if progress::pid_alive(p) {
                let _ = Command::new("kill")
                    .args(["-KILL", &p.to_string()])
                    .status();
                let kill_deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
                while std::time::Instant::now() < kill_deadline && progress::pid_alive(p) {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }

        if out_dir.join("results.json").is_file() {
            return Err(format!(
                "job {:?} completed and wrote results.json before cancellation could take effect",
                job.id
            ));
        }

        let worker_exited = pid.is_none_or(|p| !progress::pid_alive(p));
        if !worker_exited {
            return Err(format!(
                "failed to confirm worker exit for job {:?}; cancellation not marked applied",
                job.id
            ));
        }

        // Worker is confirmed exited with no solver spawned and no results.json -> ensure durable audit & cancelled state.
        let already_audited = steer::read_audit(&out_dir).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("cancel")
        });
        if !already_audited {
            steer::write_direct_audit(
                &out_dir,
                &cmd,
                "applied",
                Some("cancelled while queued waiting on dependencies".into()),
            )?;
        }

        let cancelled_state = WorkerState {
            status: "cancelled".into(),
            pid: pid.unwrap_or(0),
            solver_pid: None,
            updated_unix: unix_now(),
            detail: Some(format!("cancelled while queued: {reason}")),
        };
        write_worker_state(&run_dir, &cancelled_state);

        Ok(json!({
            "job_id": job.id,
            "command_id": cmd_id,
            "action": "cancel",
            "reason": reason,
            "status": "cancelled",
            "worker_exited": true,
            "note": "Queued job cancelled via exclusive launch claim, audit recorded, and worker slot released."
        }))
    }

    /// Create a validated `PolicyChange` plan for an active steerable job.
    pub fn create_policy_plan(
        &self,
        job_id: &str,
        action: steer::SteerAction,
        reason: &str,
    ) -> Result<(PlanRecord, Value), String> {
        action.validate_static()?;
        let job = self
            .try_find_job(job_id)?
            .ok_or_else(|| format!("job {job_id:?} not found"))?;
        let summary = self.job_live_summary(&job);
        self.check_steerable(&job, &summary)?;
        let plan_id = format!(
            "pol-{}-{}",
            job_id,
            (unix_now() * 1000.0) as u64 % 1_000_000
        );
        let plan = PlanRecord {
            schema: "baandi-plan-1".into(),
            plan_id: plan_id.clone(),
            created_unix: unix_now(),
            consumed: false,
            payload: PlanPayload::PolicyChange {
                job_id: job_id.to_string(),
                action: action.clone(),
                reason: reason.to_string(),
                observed_cycle: summary.cycles as u64,
                observed_maps: summary.maps,
            },
        };
        self.save_plan(&plan)?;
        let card = json!({
            "plan_id": plan_id,
            "job_id": job_id,
            "current_status": summary.status,
            "observed_cycle": summary.cycles,
            "observed_maps": summary.maps,
            "last_dr2_ry": summary.last_dr2_ry,
            "proposed_action": action,
            "reason": reason,
            "safety": "Applied only at the next SCF map safe point; engine rejects threshold relaxation or out-of-range values and logs every outcome to control-audit.jsonl.",
            "next_step": "Confirm with the user and call apply_policy_change(plan_id)."
        });
        Ok((plan, card))
    }

    /// Consume a `PolicyChange` plan and enqueue it into `<job>/results/steer.jsonl`.
    /// Rechecks that the target job is still running and steerable before enqueueing.
    pub fn apply_policy_plan(&self, plan_id: &str) -> Result<Value, String> {
        let mut plan = self.load_plan(plan_id)?;
        if plan.consumed {
            return Err(format!("plan {plan_id:?} has already been applied"));
        }
        let PlanPayload::PolicyChange {
            job_id,
            action,
            reason,
            ..
        } = plan.payload.clone()
        else {
            return Err(format!("plan {plan_id:?} is not a policy change plan"));
        };
        let job = self
            .try_find_job(&job_id)?
            .ok_or_else(|| format!("job {job_id:?} not found"))?;
        let summary = self.job_live_summary(&job);
        self.check_steerable(&job, &summary)?;
        let out_dir = self.resolve_path(&job.output_dir);
        let cmd_id = format!(
            "cmd-{}-{}",
            job_id,
            (unix_now() * 1000.0) as u64 % 1_000_000
        );
        let cmd = steer::new_command(
            cmd_id.clone(),
            Some(plan_id.to_string()),
            "baandi-hi-user",
            reason.clone(),
            action.clone(),
        );
        let path = steer::enqueue(&out_dir, &cmd)?;
        plan.consumed = true;
        self.save_plan(&plan)?;
        Ok(json!({
            "job_id": job_id,
            "plan_id": plan_id,
            "command_id": cmd_id,
            "queued_to": path.display().to_string(),
            "action": action,
            "reason": reason,
            "status": "queued_for_next_safe_point"
        }))
    }

    /// Build a diagnostic report from a job's `progress.jsonl` and `control-audit.jsonl`.
    pub fn diagnose_job(&self, job: &JobRecord) -> Value {
        let summary = self.job_live_summary(job);
        let out_dir = self.resolve_path(&job.output_dir);
        let prog_text = fs::read_to_string(out_dir.join(progress::FILE)).unwrap_or_default();
        let state = monitor::State::parse(&prog_text);
        let audit = steer::read_audit(&out_dir);

        let mut findings = Vec::new();
        let mut recommendations = Vec::new();

        if let Some(cycle) = state.cycles.last() {
            let dr2s: Vec<f64> = cycle
                .maps
                .iter()
                .map(|m| m.dr2_ry)
                .filter(|v| v.is_finite() && *v > 0.0)
                .collect();
            if dr2s.len() >= 4 {
                let tail = &dr2s[dr2s.len() - 4..];
                let increases = tail.windows(2).filter(|w| w[1] >= w[0] * 0.92).count();
                if increases >= 2 {
                    findings.push(json!({
                        "code": "scf_oscillation_or_stall",
                        "severity": "warning",
                        "evidence": format!("Last 4 dr2_ry values: {:?}", tail),
                        "message": "SCF density residual is oscillating or plateauing (common with charge sloshing or overly aggressive mixing)."
                    }));
                    recommendations.push(json!({
                        "kind": "safe_point_policy_change",
                        "tool": "plan_policy_change",
                        "suggestion": "Lower mixing_beta (e.g. 0.10-0.15) or adjust mixing_history at the next SCF safe point."
                    }));
                }
            }
            if let Some(err) = &cycle.error {
                findings.push(json!({
                    "code": "scf_stop_reason",
                    "severity": "error",
                    "message": err
                }));
            }
        }

        for (t, msg) in &state.events {
            if msg.contains("near_gap") || msg.contains("smearing") {
                findings.push(json!({
                    "code": "fixed_occupation_near_gap",
                    "severity": "warning",
                    "elapsed_s": t,
                    "message": msg
                }));
                recommendations.push(json!({
                    "kind": "fork_job",
                    "tool": "fork_job",
                    "suggestion": "Fork into a new run with Fermi-Dirac smearing ([occupations] method = 'fermi-dirac')."
                }));
            } else if msg.contains("stall") {
                findings.push(json!({
                    "code": "driver_stall_warning",
                    "severity": "warning",
                    "elapsed_s": t,
                    "message": msg
                }));
            }
        }

        if state.steps.len() >= 5 {
            let recent_f: Vec<f64> = state.steps[state.steps.len() - 5..]
                .iter()
                .map(|s| s.max_force_ha_bohr)
                .collect();
            if recent_f.last() >= recent_f.first() {
                findings.push(json!({
                    "code": "relax_force_plateau",
                    "severity": "warning",
                    "evidence": format!("Last 5 max|F| (Ha/Bohr): {:?}", recent_f),
                    "message": "Ionic max force did not decrease over the last 5 relaxation steps."
                }));
                recommendations.push(json!({
                    "kind": "fork_job",
                    "tool": "fork_job",
                    "suggestion": "Fork from the latest geometry with [relax] method = 'precon_lbfgs' or tighter SCF threshold."
                }));
            }
        }

        if findings.is_empty() && summary.status == "completed" {
            recommendations.push(json!({
                "kind": "follow_up",
                "tool": "fork_job",
                "suggestion": "Calculation completed cleanly. You can chain bands, dos, or compare_jobs against another branch."
            }));
        }

        json!({
            "job": summary,
            "findings": findings,
            "recommendations": recommendations,
            "control_audit_count": audit.len(),
            "recent_control_audit": audit.iter().rev().take(5).cloned().collect::<Vec<_>>(),
        })
    }

    /// Build a forked `input.toml` from a parent job (managed or legacy) with optional TOML patch.
    pub fn build_fork_toml(
        &self,
        parent: &JobRecord,
        override_toml: Option<&str>,
        new_task: Option<&str>,
        from_relaxed_geometry: bool,
    ) -> Result<String, String> {
        let src_input = self.resolve_path(&parent.input_path);
        let src_text = fs::read_to_string(&src_input)
            .map_err(|e| format!("read parent input {}: {e}", src_input.display()))?;
        let mut base: toml::Value =
            toml::from_str(&src_text).map_err(|e| format!("parse parent TOML: {e}"))?;

        // Rebase relative paths from parent's directory to workspace root so `create_job_plan` resolves cleanly.
        let parent_dir = src_input.parent().unwrap_or(&self.root);
        rebase_toml_paths_to_abs(&mut base, parent_dir);

        if from_relaxed_geometry {
            let out_dir = self.resolve_path(&parent.output_dir);
            let contcar = out_dir.join("CONTCAR");
            let relaxed_poscar = out_dir.join("relaxed.vasp");
            let geom_file = if contcar.is_file() {
                Some(contcar)
            } else if relaxed_poscar.is_file() {
                Some(relaxed_poscar)
            } else {
                None
            };
            if let Some(gf) = geom_file
                && let Some(tbl) = base.as_table_mut()
            {
                tbl.remove("system");
                let mut structure = toml::map::Map::new();
                structure.insert("file".into(), toml::Value::String(gf.display().to_string()));
                tbl.insert("structure".into(), toml::Value::Table(structure));
            }
        }

        if let Some(t) = new_task
            && let Some(tbl) = base.as_table_mut()
        {
            let task_tbl = tbl
                .entry("task")
                .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
            if let Some(m) = task_tbl.as_table_mut() {
                m.insert("type".into(), toml::Value::String(t.to_string()));
            }
        }

        if let Some(patch_str) = override_toml
            && !patch_str.trim().is_empty()
        {
            let patch: toml::Value =
                toml::from_str(patch_str).map_err(|e| format!("parse override_toml: {e}"))?;
            merge_toml(&mut base, patch);
        }

        toml::to_string_pretty(&base).map_err(|e| format!("encode forked TOML: {e}"))
    }
}

fn extract_threads(val: &toml::Value) -> usize {
    val.get("scf")
        .and_then(|s| s.get("threads"))
        .and_then(|v| v.as_integer())
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .unwrap_or(1)
}

fn relative_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .map(|p| {
            let s = p.display().to_string();
            if s.is_empty() { ".".into() } else { s }
        })
        .unwrap_or_else(|_| path.display().to_string())
}

pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "job".into()
    } else {
        trimmed.chars().take(32).collect()
    }
}

fn rebase_toml_paths_to_abs(val: &mut toml::Value, base_dir: &Path) {
    let Some(tbl) = val.as_table_mut() else {
        return;
    };
    if let Some(pp) = tbl
        .get_mut("pseudopotentials")
        .and_then(|v| v.as_table_mut())
    {
        for (_, v) in pp.iter_mut() {
            if let Some(s) = v.as_str() {
                let p = Path::new(s);
                if p.is_relative() {
                    let abs = base_dir.join(p);
                    if abs.exists() {
                        *v = toml::Value::String(abs.display().to_string());
                    }
                }
            }
        }
    }
    if let Some(st) = tbl.get_mut("structure").and_then(|v| v.as_table_mut())
        && let Some(v) = st.get_mut("file")
        && let Some(s) = v.as_str()
    {
        let p = Path::new(s);
        if p.is_relative() {
            let abs = base_dir.join(p);
            if abs.exists() {
                *v = toml::Value::String(abs.display().to_string());
            }
        }
    }
}

/// Rewrite workspace-relative file paths (`[pseudopotentials]`, `[structure].file`) to absolute paths
/// and force `[output].directory = "results"` so `runs/NNN-slug/input.toml` is portable & self-contained.
fn normalize_input_for_run_dir(
    input_toml: &str,
    workspace_root: &Path,
    _run_dir: &Path,
) -> Result<String, String> {
    let mut val: toml::Value =
        toml::from_str(input_toml).map_err(|e| format!("parse input TOML: {e}"))?;
    rebase_toml_paths_to_abs(&mut val, workspace_root);
    if let Some(tbl) = val.as_table_mut() {
        let out_tbl = tbl
            .entry("output")
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()));
        if let Some(m) = out_tbl.as_table_mut() {
            m.insert("directory".into(), toml::Value::String("results".into()));
        }
    }
    toml::to_string_pretty(&val).map_err(|e| format!("serialize input TOML: {e}"))
}

fn merge_toml(base: &mut toml::Value, patch: toml::Value) {
    match (base, patch) {
        (toml::Value::Table(b), toml::Value::Table(p)) => {
            for (k, v) in p {
                match b.get_mut(&k) {
                    Some(existing) => merge_toml(existing, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, p) => *b = p,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_discovers_legacy_runs_and_structures() {
        let root = std::env::temp_dir().join(format!("baandi-ws-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("old_scf/results")).unwrap();
        fs::write(root.join("POSCAR"), "Si\n1.0\n").unwrap();
        fs::write(
            root.join("old_scf/input.toml"),
            "[system]\nname = 'old-si'\n[task]\ntype = 'scf'\n",
        )
        .unwrap();
        fs::write(
            root.join("old_scf/results/results.json"),
            r#"{"converged":true,"verified":true,"energies":{"total_ha":-7.9123}}"#,
        )
        .unwrap();

        let ws = Workspace::open(&root);
        let report = ws.inspect();
        assert_eq!(report["structures"], json!(["POSCAR"]));
        assert_eq!(report["summary"]["legacy"], json!(1));
        assert_eq!(report["jobs"][0]["id"], json!("legacy-old-scf"));
        assert_eq!(report["jobs"][0]["status"], json!("completed"));
        assert_eq!(report["jobs"][0]["last_energy_ha"], json!(-7.9123));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn slugify_produces_clean_directory_names() {
        assert_eq!(slugify("Pt(111) + CO / Water"), "pt-111-co-water");
        assert_eq!(slugify("!!!"), "job");
    }

    #[test]
    fn try_load_managed_jobs_distinguishes_missing_from_corrupt_json() {
        let root = std::env::temp_dir().join(format!("baandi-ws-decode-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join(BAANDI_DIR)).unwrap();
        let ws = Workspace::open(&root);

        // Missing jobs.json -> Ok(empty)
        assert!(ws.try_load_managed_jobs().unwrap().is_empty());

        // Truncated/corrupt jobs.json -> explicit Err (never silently Ok(empty) / "job not found")
        fs::write(root.join(BAANDI_DIR).join(JOBS_FILE), b"[{truncated").unwrap();
        let err = ws.try_load_managed_jobs().unwrap_err();
        assert!(err.contains("decode"), "expected decode error, got: {err}");
        let find_err = ws.try_find_job("j001").unwrap_err();
        assert!(
            find_err.contains("decode"),
            "expected decode error, got: {find_err}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
