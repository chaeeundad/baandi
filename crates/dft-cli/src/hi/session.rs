//! Multi-session registry and OS-user access control for `baandi hi` on shared Linux/macOS servers.
//!
//! Security & isolation guarantees (zero `unsafe` code):
//! - Session state lives exclusively under the OS user's private config directory (`0700` dir, `0600` files).
//! - Every session records `owner_uid` and `owner_user`; files owned by another UID or with
//!   group/other permission bits (`mode & 0o077 != 0`) are rejected.
//! - Mutating workspace operations verify the workspace directory is owned by the current OS user
//!   and reject path escapes outside the workspace root.

use crate::{hi::workspace, progress};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

pub const SESSIONS_DIR: &str = "sessions";
pub const ACTIVE_SESSION_FILE: &str = "active-session.json";
pub const SESSION_SCHEMA: &str = "baandi-session-1";

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Current OS numeric UID (cached via `id -u` — zero FFI, zero `unsafe`).
pub fn current_uid() -> u32 {
    static UID: OnceLock<u32> = OnceLock::new();
    *UID.get_or_init(|| {
        Command::new("id")
            .arg("-u")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0)
    })
}

/// Current OS username (cached via `id -un`, falling back to `$USER`).
pub fn current_username() -> &'static str {
    static USER: OnceLock<String> = OnceLock::new();
    USER.get_or_init(|| {
        Command::new("id")
            .arg("-un")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("USER").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| format!("uid-{}", current_uid()))
    })
}

#[cfg(unix)]
pub fn enforce_private_dir(dir: &Path) -> Result<(), String> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    fs::create_dir_all(dir).map_err(|e| format!("create private dir {}: {e}", dir.display()))?;
    let meta = fs::metadata(dir).map_err(|e| format!("stat {}: {e}", dir.display()))?;
    if meta.uid() != current_uid() {
        return Err(format!(
            "access denied: {} is owned by uid {}, current user is uid {}",
            dir.display(),
            meta.uid(),
            current_uid()
        ));
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("chmod 0700 {}: {e}", dir.display()))
}

#[cfg(not(unix))]
pub fn enforce_private_dir(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {e}", dir.display()))
}

#[cfg(unix)]
pub fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    if let Some(parent) = path.parent() {
        enforce_private_dir(parent)?;
    }
    let tmp = workspace::unique_tmp_path(path);
    fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("chmod 0600 {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

#[cfg(not(unix))]
pub fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    workspace::atomic_write(path, bytes)
}

/// Verify a session metadata file belongs to the current OS user and is not group/world accessible.
#[cfg(unix)]
fn verify_private_owner(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::symlink_metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlink session file {}", path.display()));
    }
    if meta.uid() != current_uid() {
        return Err(format!(
            "access denied: {} owned by uid {}, expected uid {}",
            path.display(),
            meta.uid(),
            current_uid()
        ));
    }
    if meta.mode() & 0o077 != 0 {
        return Err(format!(
            "unsafe permissions {:o} on {} (expected 0600)",
            meta.mode() & 0o777,
            path.display()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_private_owner(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Enforce OS-user ownership of a workspace directory for mutating operations.
#[cfg(unix)]
pub fn verify_workspace_owner(workspace_root: &Path) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(workspace_root)
        .map_err(|e| format!("workspace {}: {e}", workspace_root.display()))?;
    if !meta.is_dir() {
        return Err(format!("{} is not a directory", workspace_root.display()));
    }
    let me = current_uid();
    if meta.uid() != me {
        return Err(format!(
            "OS user access denied: workspace {} is owned by uid {}, current OS user is {} (uid {})",
            workspace_root.display(),
            meta.uid(),
            current_username(),
            me
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn verify_workspace_owner(workspace_root: &Path) -> Result<(), String> {
    if !workspace_root.is_dir() {
        return Err(format!("{} is not a directory", workspace_root.display()));
    }
    Ok(())
}

/// Verify a workspace-relative or absolute path stays inside `workspace_root` (no `..` escape).
pub fn verify_path_within_workspace(
    workspace_root: &Path,
    target: &Path,
) -> Result<PathBuf, String> {
    let root_canon =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let candidate = if target.is_absolute() {
        target.to_path_buf()
    } else {
        root_canon.join(target)
    };
    let canon = fs::canonicalize(&candidate)
        .map_err(|e| format!("resolve path {}: {e}", candidate.display()))?;
    if !canon.starts_with(&root_canon) {
        return Err(format!(
            "access denied: path {} escapes workspace root {}",
            canon.display(),
            root_canon.display()
        ));
    }
    Ok(canon)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SessionRecord {
    pub schema: String,
    pub session_id: String,
    pub name: String,
    pub workspace: String,
    pub owner_uid: u32,
    pub owner_user: String,
    pub host: String,
    pub pid: Option<u32>,
    /// `cli` | `http` | `attached`
    pub transport: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub started_unix: f64,
    pub updated_unix: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ActiveSessionPointer {
    schema: String,
    session_id: String,
    updated_unix: f64,
}

fn sessions_dir() -> PathBuf {
    workspace::user_config_dir().join(SESSIONS_DIR)
}

fn session_file(session_id: &str) -> PathBuf {
    sessions_dir().join(format!("{session_id}.json"))
}

pub fn validate_session_name(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("session name cannot be empty".into());
    }
    if trimmed.len() > 64 {
        return Err("session name must be at most 64 characters".into());
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err("session name cannot contain control characters".into());
    }
    Ok(trimmed.to_string())
}

fn default_name_for_workspace(root: &Path) -> String {
    root.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("baandi-session")
        .to_string()
}

/// Register a new session (or update an existing session for the same workspace + transport)
/// and mark it as the current OS user's active session.
pub fn register_session(
    workspace_root: &Path,
    explicit_name: Option<&str>,
    transport: &str,
    pid: Option<u32>,
    endpoint: Option<String>,
) -> Result<SessionRecord, String> {
    let canonical =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    verify_workspace_owner(&canonical)?;
    enforce_private_dir(&workspace::user_config_dir())?;
    enforce_private_dir(&sessions_dir())?;

    let ws_str = canonical.display().to_string();
    let now = unix_now();

    // Reuse an existing session record for the same workspace when re-attaching (preserving user's custom name!).
    let existing = list_sessions()
        .into_iter()
        .find(|s| s.workspace == ws_str && (transport == "attached" || s.transport == "attached"));

    let session_id = existing
        .as_ref()
        .map(|s| s.session_id.clone())
        .unwrap_or_else(|| {
            let seed = format!("{}-{}-{now}", current_uid(), ws_str);
            format!("s-{}", &workspace::sha256_hex(seed.as_bytes())[..8])
        });

    let name = match explicit_name {
        Some(n) => validate_session_name(n)?,
        None => existing
            .as_ref()
            .map(|s| s.name.clone())
            .unwrap_or_else(|| default_name_for_workspace(&canonical)),
    };

    let record = SessionRecord {
        schema: SESSION_SCHEMA.into(),
        session_id: session_id.clone(),
        name,
        workspace: ws_str,
        owner_uid: current_uid(),
        owner_user: current_username().into(),
        host: progress::host().into(),
        pid,
        transport: transport.into(),
        endpoint,
        started_unix: existing.as_ref().map_or(now, |s| s.started_unix),
        updated_unix: now,
    };

    let bytes = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
    write_private_file(&session_file(&session_id), &bytes)?;
    set_active_session_id(&session_id)?;
    workspace::set_active_workspace(&canonical)?;
    Ok(record)
}

fn set_active_session_id(session_id: &str) -> Result<(), String> {
    let ptr = ActiveSessionPointer {
        schema: "baandi-active-session-1".into(),
        session_id: session_id.into(),
        updated_unix: unix_now(),
    };
    let bytes = serde_json::to_vec_pretty(&ptr).map_err(|e| e.to_string())?;
    write_private_file(
        &workspace::user_config_dir().join(ACTIVE_SESSION_FILE),
        &bytes,
    )
}

pub fn active_session_id() -> Option<String> {
    let path = workspace::user_config_dir().join(ACTIVE_SESSION_FILE);
    verify_private_owner(&path).ok()?;
    let bytes = fs::read(&path).ok()?;
    let ptr: ActiveSessionPointer = serde_json::from_slice(&bytes).ok()?;
    Some(ptr.session_id)
}

/// List all valid sessions belonging exclusively to the current OS user.
/// Ephemeral `http` / `cli` sessions whose PID has exited on this host are pruned automatically.
pub fn list_sessions() -> Vec<SessionRecord> {
    let dir = sessions_dir();
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let me = current_uid();
    let here = progress::host();
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if verify_private_owner(&path).is_err() {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else { continue };
        let Ok(rec) = serde_json::from_slice::<SessionRecord>(&bytes) else {
            continue;
        };
        if rec.owner_uid != me {
            continue;
        }
        // Prune dead ephemeral http/cli sessions on this host (keep persistent attached workspaces).
        if rec.transport != "attached"
            && rec.host == here
            && let Some(pid) = rec.pid
            && !progress::pid_alive(pid)
        {
            let _ = fs::remove_file(&path);
            continue;
        }
        out.push(rec);
    }
    out.sort_by(|a, b| {
        b.updated_unix
            .partial_cmp(&a.updated_unix)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Find a session by exact `session_id` or exact `name` (case-insensitive fallback).
pub fn find_session(selector: &str) -> Option<SessionRecord> {
    let all = list_sessions();
    if let Some(s) = all.iter().find(|s| s.session_id == selector) {
        return Some(s.clone());
    }
    if let Some(s) = all.iter().find(|s| s.name == selector) {
        return Some(s.clone());
    }
    let lower = selector.to_ascii_lowercase();
    all.into_iter()
        .find(|s| s.name.to_ascii_lowercase() == lower)
}

pub fn active_session() -> Option<SessionRecord> {
    if let Some(id) = active_session_id()
        && let Some(rec) = find_session(&id)
    {
        return Some(rec);
    }
    list_sessions().into_iter().next()
}

/// Switch the current OS user's active session (and active workspace pointer) by ID or name.
pub fn select_session(selector: &str) -> Result<SessionRecord, String> {
    let mut rec = find_session(selector).ok_or_else(|| {
        format!(
            "session {selector:?} not found for OS user {}",
            current_username()
        )
    })?;
    let ws_path = PathBuf::from(&rec.workspace);
    verify_workspace_owner(&ws_path)?;
    rec.updated_unix = unix_now();
    let bytes = serde_json::to_vec_pretty(&rec).map_err(|e| e.to_string())?;
    write_private_file(&session_file(&rec.session_id), &bytes)?;
    set_active_session_id(&rec.session_id)?;
    workspace::set_active_workspace(&ws_path)?;
    Ok(rec)
}

/// Rename a session (target by ID/name, or by workspace, or the active session when omitted).
pub fn rename_session(
    selector: Option<&str>,
    workspace_hint: Option<&Path>,
    new_name: &str,
) -> Result<SessionRecord, String> {
    let validated = validate_session_name(new_name)?;
    let target = match selector {
        Some(sel) => find_session(sel),
        None => {
            if let Some(ws) = workspace_hint {
                let canon = fs::canonicalize(ws).unwrap_or_else(|_| ws.to_path_buf());
                let ws_str = canon.display().to_string();
                list_sessions()
                    .into_iter()
                    .find(|s| s.workspace == ws_str)
                    .or_else(active_session)
            } else {
                active_session()
            }
        }
    };

    let mut rec = match target {
        Some(r) => r,
        None => {
            let ws = workspace_hint
                .map(Path::to_path_buf)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            return register_session(&ws, Some(&validated), "attached", None, None);
        }
    };

    // Enforce unique session names per OS user (excluding self).
    let duplicate = list_sessions()
        .into_iter()
        .any(|s| s.session_id != rec.session_id && s.name.eq_ignore_ascii_case(&validated));
    if duplicate {
        return Err(format!(
            "another active session is already named {validated:?}; choose a distinct name"
        ));
    }

    rec.name = validated;
    rec.updated_unix = unix_now();
    let bytes = serde_json::to_vec_pretty(&rec).map_err(|e| e.to_string())?;
    write_private_file(&session_file(&rec.session_id), &bytes)?;
    Ok(rec)
}

/// Remove a session record on clean shutdown of an ephemeral `http` bridge.
pub fn remove_session(session_id: &str) {
    let _ = fs::remove_file(session_file(session_id));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_session_register_rename_and_select() {
        let base = std::env::temp_dir().join(format!("baandi-sess-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cfg = base.join("cfg");
        let ws1 = base.join("proj-a");
        let ws2 = base.join("proj-b");
        fs::create_dir_all(&ws1).unwrap();
        fs::create_dir_all(&ws2).unwrap();

        // Point active config dir to isolated scratch dir? Test helpers that don't race env vars:
        // Directly validate naming & ownership primitives here; full env-isolated tests run in hi_mcp.rs.
        assert_eq!(
            validate_session_name("  pt-co-water  ").unwrap(),
            "pt-co-water"
        );
        assert!(validate_session_name("   ").is_err());
        assert!(validate_session_name("bad\nname").is_err());
        verify_workspace_owner(&ws1).unwrap();
        assert!(verify_path_within_workspace(&ws1, Path::new("../proj-b")).is_err());
        assert!(verify_path_within_workspace(&ws1, &ws1).is_ok());

        let _ = fs::remove_dir_all(&base);
        let _ = cfg;
    }
}
