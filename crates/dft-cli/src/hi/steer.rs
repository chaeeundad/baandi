//! Safe-point mid-flight steering inbox and durable audit trail for detached `baandi hi` workers.
//!
//! Commands are appended as single JSON lines to `<output_dir>/steer.jsonl` (mode 0600 on Unix)
//! and consumed only at SCF map safe points by `dft_engine::refscf::runtime::Runtime`.
//! No command ever mutates a running SCF inside a map; engine rules (such as forbidding
//! threshold relaxation or out-of-range mixing parameters) remain strictly enforced in Rust.

use dft_engine::refscf::runtime::{Control, PolicyPatch, Runtime, Snapshot};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub const STEER_FILE: &str = "steer.jsonl";
pub const AUDIT_FILE: &str = "control-audit.jsonl";
pub const STEER_ENV: &str = "BAANDI_STEER_FILE";
pub const STEER_SCHEMA: &str = "baandi-steer-1";

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// A validated steering command written to `steer.jsonl`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SteerAction {
    Policy {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mixing_beta: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mixing_history: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold_ry: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        verification: Option<bool>,
    },
    Pause,
    Resume,
    Cancel,
}

impl SteerAction {
    /// Convert a policy variant into the engine's closed `PolicyPatch` allow-list.
    pub fn to_policy_patch(&self) -> Option<PolicyPatch> {
        match *self {
            Self::Policy {
                mixing_beta,
                mixing_history,
                threshold_ry,
                verification,
            } => Some(PolicyPatch {
                beta: mixing_beta,
                history: mixing_history,
                threshold_ry,
                verification,
            }),
            _ => None,
        }
    }

    /// Validate static parameter bounds before queuing a command.
    pub fn validate_static(&self) -> Result<(), String> {
        match *self {
            Self::Policy {
                mixing_beta,
                mixing_history,
                threshold_ry,
                verification,
            } => {
                if mixing_beta.is_none()
                    && mixing_history.is_none()
                    && threshold_ry.is_none()
                    && verification.is_none()
                {
                    return Err("policy patch must set at least one field".into());
                }
                if let Some(beta) = mixing_beta
                    && (!beta.is_finite() || beta <= 0.0 || beta > 1.0)
                {
                    return Err(format!("mixing_beta must be finite in (0, 1], got {beta}"));
                }
                if let Some(h) = mixing_history
                    && !(1..=64).contains(&h)
                {
                    return Err(format!("mixing_history must be in 1..=64, got {h}"));
                }
                if let Some(thr) = threshold_ry
                    && (!thr.is_finite() || thr <= 0.0)
                {
                    return Err(format!("threshold_ry must be finite and > 0, got {thr}"));
                }
                Ok(())
            }
            Self::Pause | Self::Resume | Self::Cancel => Ok(()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SteerCommand {
    pub schema: String,
    pub id: String,
    pub submitted_unix: f64,
    pub plan_id: Option<String>,
    pub actor: String,
    pub reason: String,
    pub action: SteerAction,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditEntry {
    pub schema: String,
    pub timestamp_unix: f64,
    pub command_id: String,
    pub plan_id: Option<String>,
    pub actor: String,
    pub reason: String,
    pub action: SteerAction,
    pub outcome: String,
    pub detail: Option<String>,
    pub state_version: u64,
    pub policy_revision: u64,
    pub completed_maps: usize,
    pub iteration: usize,
}

/// Append a validated steering command to `<output_dir>/steer.jsonl`.
pub fn enqueue(output_dir: &Path, cmd: &SteerCommand) -> Result<PathBuf, String> {
    cmd.action.validate_static()?;
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("create output dir {}: {e}", output_dir.display()))?;
    let path = output_dir.join(STEER_FILE);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    let mut line = serde_json::to_vec(cmd).map_err(|e| format!("encode steer command: {e}"))?;
    line.push(b'\n');
    file.write_all(&line)
        .and_then(|()| file.sync_data())
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

/// Read all recorded audit entries in `<output_dir>/control-audit.jsonl`.
pub fn read_audit(output_dir: &Path) -> Vec<Value> {
    let path = output_dir.join(AUDIT_FILE);
    let Ok(text) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

/// Worker-side cursor that reads new commands from `steer.jsonl` and logs outcomes to `control-audit.jsonl`.
pub struct SteerReceiver {
    steer_path: PathBuf,
    audit_path: PathBuf,
    consumed_lines: usize,
}

impl SteerReceiver {
    pub fn from_env() -> Option<Self> {
        let steer_path = PathBuf::from(std::env::var_os(STEER_ENV)?);
        let audit_path = steer_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(AUDIT_FILE);
        Some(Self {
            steer_path,
            audit_path,
            consumed_lines: 0,
        })
    }

    pub fn new(steer_path: PathBuf, audit_path: PathBuf) -> Self {
        Self {
            steer_path,
            audit_path,
            consumed_lines: 0,
        }
    }

    /// Read any newly appended lines from `steer.jsonl`.
    pub fn poll_commands(&mut self) -> Vec<SteerCommand> {
        let Ok(file) = fs::File::open(&self.steer_path) else {
            return Vec::new();
        };
        let reader = BufReader::new(file);
        let mut out = Vec::new();
        for (idx, line) in reader.lines().enumerate() {
            let Ok(line) = line else { break };
            if idx < self.consumed_lines {
                continue;
            }
            self.consumed_lines = idx + 1;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(cmd) = serde_json::from_str::<SteerCommand>(&line) {
                out.push(cmd);
            }
        }
        out
    }

    /// True when `steer.jsonl` holds at least one complete (newline-terminated) line
    /// that `poll_commands` has not consumed yet. Read-only: nothing is consumed.
    fn has_unconsumed_line(&self) -> bool {
        fs::read(&self.steer_path)
            .is_ok_and(|bytes| bytes.iter().filter(|&&b| b == b'\n').count() > self.consumed_lines)
    }

    /// Integration-test hold at the first safe point of a steerable SCF.
    ///
    /// Only active when `BAANDI_TEST_SAFE_POINT_DIR` is set (tests); a no-op otherwise, so
    /// production runs are unchanged. The solver writes `<dir>/<run>.first_safe_point.ready`
    /// (`<run>` is the job's run directory name, the parent of the output directory) and waits
    /// until a steering command is queued in `steer.jsonl` or `<dir>/<run>.first_safe_point.go`
    /// exists. A control sent by a test therefore always lands while the SCF is running,
    /// independent of how fast the fixture converges. A generous deadline keeps a forgotten
    /// release from hanging a test run forever.
    pub fn test_first_safe_point_hold(&self) {
        let Some(dir) = dft_numerics::switches::os(dft_numerics::switches::Id::TEST_SAFE_POINT_DIR)
            .filter(|d| !d.is_empty())
        else {
            return;
        };
        let Some(run) = self
            .steer_path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
        else {
            return;
        };
        let dir = Path::new(dir);
        let ready = dir.join(format!("{run}.first_safe_point.ready"));
        let go = dir.join(format!("{run}.first_safe_point.go"));
        let _ = crate::hi::workspace::atomic_write(&ready, b"ready\n");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while std::time::Instant::now() < deadline && !go.exists() && !self.has_unconsumed_line() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Apply all queued commands to `runtime` at a safe point, emitting audit records and progress events.
    pub fn apply_pending<T: dft_engine::refscf::runtime::Completion>(
        &mut self,
        runtime: &mut Runtime<'_, T>,
        mut on_event: impl FnMut(&str, Value),
    ) {
        let cmds = self.poll_commands();
        for cmd in cmds {
            let (outcome, detail) = match &cmd.action {
                SteerAction::Policy { .. } => {
                    if let Some(patch) = cmd.action.to_policy_patch() {
                        match runtime.apply_policy(patch) {
                            Ok(rec) => {
                                on_event(
                                    "policy_applied",
                                    json!({
                                        "command_id": cmd.id,
                                        "plan_id": cmd.plan_id,
                                        "revision": rec.revision,
                                        "iteration": rec.iteration,
                                        "completed_maps": rec.completed_maps,
                                        "history_reset": rec.history_reset,
                                        "mixing_beta": patch.beta,
                                        "mixing_history": patch.history,
                                        "threshold_ry": patch.threshold_ry,
                                        "verification": patch.verification,
                                        "reason": cmd.reason,
                                    }),
                                );
                                ("applied".to_string(), None)
                            }
                            Err(e) => ("rejected".to_string(), Some(e.to_string())),
                        }
                    } else {
                        ("rejected".to_string(), Some("empty policy patch".into()))
                    }
                }
                SteerAction::Pause => match runtime.control(Control::Pause) {
                    Ok(()) => {
                        on_event(
                            "control",
                            json!({"command_id": cmd.id, "action": "pause", "reason": cmd.reason}),
                        );
                        ("applied".to_string(), None)
                    }
                    Err(e) => ("rejected".to_string(), Some(e.to_string())),
                },
                SteerAction::Resume => match runtime.control(Control::Resume) {
                    Ok(()) => {
                        on_event(
                            "control",
                            json!({"command_id": cmd.id, "action": "resume", "reason": cmd.reason}),
                        );
                        ("applied".to_string(), None)
                    }
                    Err(e) => ("rejected".to_string(), Some(e.to_string())),
                },
                SteerAction::Cancel => match runtime.control(Control::Cancel) {
                    Ok(()) => {
                        on_event(
                            "control",
                            json!({"command_id": cmd.id, "action": "cancel", "reason": cmd.reason}),
                        );
                        ("applied".to_string(), None)
                    }
                    Err(e) => ("rejected".to_string(), Some(e.to_string())),
                },
            };
            self.write_audit(&cmd, runtime.snapshot(), &outcome, detail);
        }
    }

    fn write_audit(
        &self,
        cmd: &SteerCommand,
        snap: Snapshot,
        outcome: &str,
        detail: Option<String>,
    ) {
        let entry = AuditEntry {
            schema: "baandi-control-audit-1".into(),
            timestamp_unix: unix_now(),
            command_id: cmd.id.clone(),
            plan_id: cmd.plan_id.clone(),
            actor: cmd.actor.clone(),
            reason: cmd.reason.clone(),
            action: cmd.action.clone(),
            outcome: outcome.into(),
            detail,
            state_version: snap.state_version,
            policy_revision: snap.policy_revision,
            completed_maps: snap.completed_maps,
            iteration: snap.last_step.map_or(0, |s| s.iteration),
        };
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.audit_path)
            && let Ok(mut bytes) = serde_json::to_vec(&entry)
        {
            bytes.push(b'\n');
            let _ = file.write_all(&bytes).and_then(|()| file.sync_data());
        }
    }
}

/// Build a new `SteerCommand` with current timestamp.
pub fn new_command(
    id: String,
    plan_id: Option<String>,
    actor: impl Into<String>,
    reason: impl Into<String>,
    action: SteerAction,
) -> SteerCommand {
    SteerCommand {
        schema: STEER_SCHEMA.into(),
        id,
        submitted_unix: unix_now(),
        plan_id,
        actor: actor.into(),
        reason: reason.into(),
        action,
    }
}

/// Write a durable audit entry directly to `<output_dir>/control-audit.jsonl`
/// (used for lifecycle transitions outside the SCF stepper, e.g. cancelling a queued job).
pub fn write_direct_audit(
    output_dir: &Path,
    cmd: &SteerCommand,
    outcome: &str,
    detail: Option<String>,
) -> Result<(), String> {
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("create output dir {}: {e}", output_dir.display()))?;
    let audit_path = output_dir.join(AUDIT_FILE);
    let entry = AuditEntry {
        schema: "baandi-control-audit-1".into(),
        timestamp_unix: unix_now(),
        command_id: cmd.id.clone(),
        plan_id: cmd.plan_id.clone(),
        actor: cmd.actor.clone(),
        reason: cmd.reason.clone(),
        action: cmd.action.clone(),
        outcome: outcome.into(),
        detail,
        state_version: 0,
        policy_revision: 0,
        completed_maps: 0,
        iteration: 0,
    };
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&audit_path)
        .map_err(|e| format!("open {}: {e}", audit_path.display()))?;
    let mut bytes = serde_json::to_vec(&entry).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    file.write_all(&bytes)
        .and_then(|()| file.sync_data())
        .map_err(|e| format!("write {}: {e}", audit_path.display()))
}

/// Record both initial launch policy and effective final policy in `results.json`
/// after mid-flight safe-point policy changes were applied during `progress::solve`.
///
/// Matches the provenance contract of `telemetry::annotate_reference_result`:
/// - Preserves initial launch policy under `steering.initial_policy` and
///   `{single_path,execution}.initial_verification`.
/// - Records effective final policy under `steering.effective_policy` and updates
///   `{single_path,execution}.verification`, `scf.mixing`, and threshold fields
///   to reflect what actually governed convergence and post-SCF verification.
pub fn annotate_results_with_steering(
    result: &mut Value,
    policies: &[dft_engine::refscf::runtime::PolicyRecord],
) {
    if policies.is_empty() {
        return;
    }
    let initial_mixing = result["scf"]["mixing"].clone();
    let initial_threshold_ha = result["single_path"]["standard_threshold_ha"].clone();
    let initial_verification = result["single_path"]["verification"].clone();

    let initial_policy = json!({
        "mixing": initial_mixing,
        "threshold_ha": initial_threshold_ha,
        "verification": initial_verification,
    });

    if !initial_verification.is_null() {
        for key in ["single_path", "execution"] {
            if result[key].is_object() {
                result[key]["initial_verification"] = initial_verification.clone();
            }
        }
    }

    for rec in policies {
        if let Some(beta) = rec.patch.beta
            && result["scf"]["mixing"].is_object()
        {
            result["scf"]["mixing"]["beta"] = json!(beta);
        }
        if let Some(history) = rec.patch.history
            && result["scf"]["mixing"].is_object()
        {
            result["scf"]["mixing"]["history"] = json!(history);
        }
        if let Some(ry) = rec.patch.threshold_ry {
            let ha = ry / 2.0;
            if result["reference_scf"].is_object() {
                result["reference_scf"]["threshold_ry"] = json!(ry);
                result["reference_scf"]["threshold_ha"] = json!(ha);
            }
            result["standard_threshold_ha"] = json!(ha);
            for key in ["scf", "single_path", "execution"] {
                if result[key].is_object() {
                    result[key]["standard_threshold_ha"] = json!(ha);
                }
            }
            if result["single_path"].is_object() {
                result["single_path"]["threshold_source"] = json!("runtime_policy");
            }
        }
        if let Some(enabled) = rec.patch.verification {
            let name = if enabled {
                dft_engine::Verification::FixedPoint
            } else {
                dft_engine::Verification::Off
            }
            .name();
            for key in ["single_path", "execution"] {
                if result[key].is_object() {
                    result[key]["verification"] = json!(name);
                }
            }
        }
    }

    let effective_policy = json!({
        "mixing": result["scf"]["mixing"],
        "threshold_ha": result["single_path"]["standard_threshold_ha"],
        "verification": result["single_path"]["verification"],
    });
    let applied_json: Vec<Value> = policies
        .iter()
        .map(|r| {
            json!({
                "revision": r.revision,
                "completed_maps": r.completed_maps,
                "iteration": r.iteration,
                "state_version": r.state_version,
                "history_reset": r.history_reset,
                "beta": r.patch.beta,
                "history": r.patch.history,
                "threshold_ry": r.patch.threshold_ry,
                "verification": r.patch.verification,
            })
        })
        .collect();
    let final_revision = policies.last().map_or(0, |r| r.revision);
    result["steering"] = json!({
        "schema": "baandi-steering-provenance-1",
        "policy_revision": final_revision,
        "initial_policy": initial_policy,
        "effective_policy": effective_policy,
        "applied_policies": applied_json,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_validation_rejects_empty_and_out_of_range_policy() {
        assert!(
            SteerAction::Policy {
                mixing_beta: None,
                mixing_history: None,
                threshold_ry: None,
                verification: None,
            }
            .validate_static()
            .is_err()
        );
        assert!(
            SteerAction::Policy {
                mixing_beta: Some(1.5),
                mixing_history: None,
                threshold_ry: None,
                verification: None,
            }
            .validate_static()
            .is_err()
        );
        assert!(
            SteerAction::Policy {
                mixing_beta: Some(0.15),
                mixing_history: Some(8),
                threshold_ry: Some(1e-8),
                verification: Some(true),
            }
            .validate_static()
            .is_ok()
        );
    }

    #[test]
    fn enqueue_and_poll_round_trip() {
        let dir = std::env::temp_dir().join(format!("baandi-steer-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cmd = new_command(
            "cmd-1".into(),
            Some("plan-1".into()),
            "user",
            "dampen charge sloshing",
            SteerAction::Policy {
                mixing_beta: Some(0.12),
                mixing_history: None,
                threshold_ry: None,
                verification: None,
            },
        );
        let path = enqueue(&dir, &cmd).unwrap();
        let mut rx = SteerReceiver::new(path, dir.join(AUDIT_FILE));
        let got = rx.poll_commands();
        assert_eq!(got, vec![cmd]);
        assert!(rx.poll_commands().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
