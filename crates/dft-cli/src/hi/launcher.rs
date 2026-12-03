//! `baandi hi` session launcher, multi-session CLI management, OS-user access control,
//! Desktop/Web/LAN MCP setup helpers, and detached `_hi-worker`.

use crate::hi::{
    HiArgs, McpArgs,
    mcp::{self, McpServer},
    session, steer,
    workspace::{WorkerState, Workspace},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub const TOKEN_ENV: &str = "BAANDI_MCP_TOKEN";

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentKind {
    Claude,
    Gemini,
    Codex,
}

impl AgentKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "claude" | "claude-code" => Ok(Self::Claude),
            "gemini" | "gemini-cli" => Ok(Self::Gemini),
            "codex" | "codex-cli" => Ok(Self::Codex),
            _ => Err(format!(
                "unknown agent {s:?}; supported CLI agents are: claude, gemini, codex"
            )),
        }
    }

    pub fn bin_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Gemini => "gemini",
            Self::Codex => "codex",
        }
    }
}

pub fn command_exists(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub fn detect_installed_agents() -> Vec<AgentKind> {
    [AgentKind::Claude, AgentKind::Gemini, AgentKind::Codex]
        .into_iter()
        .filter(|a| command_exists(a.bin_name()))
        .collect()
}

pub fn current_baandi_exe() -> String {
    std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "baandi".into())
}

/// Build the initial workspace-aware greeting/bootstrap prompt for CLI agents.
pub fn build_bootstrap_prompt(ws: &Workspace, session_name: &str) -> String {
    let report = ws.inspect();
    let structures = report["structures"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let total_jobs = report["summary"]["total_jobs"].as_u64().unwrap_or(0);
    let running = report["summary"]["running"].as_u64().unwrap_or(0);
    format!(
        "You are connected to the BAANDI DFT MCP server (`baandi`) for session `{session_name}` \
         (OS user: {}, workspace: `{}`).\n\
         Workspace snapshot: structures=[{}], jobs={} (running={}).\n\
         {}",
        session::current_username(),
        ws.root.display(),
        if structures.is_empty() {
            "none"
        } else {
            &structures
        },
        total_jobs,
        running,
        mcp::SERVER_INSTRUCTIONS
    )
}

/// Run `baandi hi`: manage sessions, attach workspace, start HTTP bridge, or launch an LLM CLI.
pub fn run_hi(args: &HiArgs) -> Result<u8, String> {
    if let Some(target) = args.setup.as_deref() {
        run_setup(target)?;
        return Ok(0);
    }

    if args.list {
        print_session_list();
        return Ok(0);
    }

    if args.status_line {
        print_status_line(args.workspace.as_deref());
        return Ok(0);
    }

    if let Some(sel) = args.select.as_deref() {
        let rec = session::select_session(sel)?;
        println!(
            "Active session switched -> {} ({}) [{}] (OS user: {})",
            rec.name, rec.session_id, rec.workspace, rec.owner_user
        );
        return Ok(0);
    }

    let root = args
        .workspace
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    if let Some(new_name) = args.rename.as_deref() {
        let rec = session::rename_session(None, Some(&root), new_name)?;
        println!(
            "Renamed session {} -> {:?} [{}]",
            rec.session_id, rec.name, rec.workspace
        );
        return Ok(0);
    }

    let ws = Workspace::open(&root);

    if args.http {
        return run_http_bridge(&ws, args.name.as_deref(), &args.bind, args.port);
    }

    if args.attach {
        let rec =
            session::register_session(&ws.root, args.name.as_deref(), "attached", None, None)?;
        print_attach_summary(&ws, &rec);
        return Ok(0);
    }

    let rec = session::register_session(&ws.root, args.name.as_deref(), "attached", None, None)?;

    let agent = match args.agent.as_deref() {
        Some(a) => Some(AgentKind::parse(a)?),
        None => detect_installed_agents().into_iter().next(),
    };

    let Some(agent) = agent else {
        print_no_cli_help(&ws, &rec);
        return Ok(0);
    };

    if !command_exists(agent.bin_name()) {
        return Err(format!(
            "`{}` was not found on PATH. Install it, or use `baandi hi --setup claude-desktop` / `baandi hi --http` to connect from a Desktop or Web app.",
            agent.bin_name()
        ));
    }

    launch_cli_agent(&ws, &rec, agent, args.model.as_deref())
}

fn print_status_line(workspace_override: Option<&Path>) {
    let (label, ws_path) = if let Some(p) = workspace_override {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("workspace")
            .to_string();
        (name, p.to_path_buf())
    } else if let Some(rec) = session::active_session() {
        (rec.name, PathBuf::from(rec.workspace))
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let name = cwd
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("baandi")
            .to_string();
        (name, cwd)
    };
    let ws = Workspace::open(&ws_path);
    let jobs: Vec<_> = ws
        .all_jobs()
        .iter()
        .map(|j| ws.job_live_summary(j))
        .collect();
    let running: Vec<_> = jobs.iter().filter(|j| j.status == "running").collect();
    let queued = jobs.iter().filter(|j| j.status == "queued").count();
    let done = jobs.iter().filter(|j| j.status == "completed").count();

    if let Some(first) = running.first() {
        let detail = if let Some(dr2) = first.last_dr2_ry {
            format!("{} {} m={} dr2={dr2:.1e}", first.id, first.task, first.maps)
        } else {
            format!("{} {} {}", first.id, first.task, first.phase)
        };
        let extra = if running.len() > 1 {
            format!(" +{} more", running.len() - 1)
        } else {
            String::new()
        };
        println!("baandi[{label}]: RUNNING {detail}{extra} | {queued} queued | {done} done");
    } else if queued > 0 {
        println!("baandi[{label}]: {queued} queued | {done} done");
    } else {
        println!("baandi[{label}]: idle ({done} done)");
    }
}

fn print_session_list() {
    let sessions = session::list_sessions();
    let active_id = session::active_session_id();
    println!(
        "BAANDI sessions for OS user `{}` (uid {}):",
        session::current_username(),
        session::current_uid()
    );
    if sessions.is_empty() {
        println!("  (none) — run `baandi hi` or `baandi hi --attach` in a project directory.");
        return;
    }
    for s in sessions {
        let mark = if active_id.as_deref() == Some(s.session_id.as_str()) {
            "*"
        } else {
            " "
        };
        let ep = s
            .endpoint
            .as_deref()
            .map(|e| format!("  {e}"))
            .unwrap_or_default();
        println!(
            " {mark} {:<20} {:<10} [{}]  {}{}",
            s.name, s.session_id, s.transport, s.workspace, ep
        );
    }
}

fn launch_cli_agent(
    ws: &Workspace,
    rec: &session::SessionRecord,
    agent: AgentKind,
    model: Option<&str>,
) -> Result<u8, String> {
    let exe = current_baandi_exe();
    let ws_str = ws.root.display().to_string();
    let bootstrap = build_bootstrap_prompt(ws, &rec.name);

    eprintln!(
        "BAANDI hi [experimental] -> session {:?} ({}) | connecting `{}` to {} via `baandi mcp`...",
        rec.name,
        rec.session_id,
        agent.bin_name(),
        ws.root.display()
    );

    let mut cmd = Command::new(agent.bin_name());
    cmd.current_dir(&ws.root);

    match agent {
        AgentKind::Claude => {
            let cfg_dir = ws.baandi_dir();
            session::enforce_private_dir(&cfg_dir)?;
            let mcp_cfg_path = cfg_dir.join("claude-mcp-config.json");
            let mcp_cfg = json!({
                "mcpServers": {
                    "baandi": {
                        "command": exe,
                        "args": ["mcp", "--workspace", ws_str]
                    }
                }
            });
            session::write_private_file(
                &mcp_cfg_path,
                &serde_json::to_vec_pretty(&mcp_cfg).map_err(|e| e.to_string())?,
            )?;

            cmd.arg("--mcp-config")
                .arg(&mcp_cfg_path)
                .arg("--append-system-prompt")
                .arg(&bootstrap);
            if let Some(m) = model {
                cmd.arg("--model").arg(m);
            }
        }
        AgentKind::Codex => {
            let mcp_args = format!(
                "[\"mcp\", \"--workspace\", \"{}\"]",
                ws_str.replace('\\', "\\\\").replace('"', "\\\"")
            );
            let exe_escaped = exe.replace('\\', "\\\\").replace('"', "\\\"");
            cmd.arg("-c")
                .arg(format!("mcp_servers.baandi.command=\"{exe_escaped}\""))
                .arg("-c")
                .arg(format!("mcp_servers.baandi.args={mcp_args}"));
            if let Some(m) = model {
                cmd.arg("--model").arg(m);
            }
            eprintln!("Tip: ask Codex to call `inspect_workspace` first, or use `/rename <name>`.");
        }
        AgentKind::Gemini => {
            ensure_gemini_workspace_mcp(&ws.root, &exe, &ws_str)?;
            if let Some(m) = model {
                cmd.arg("-m").arg(m);
            }
        }
    }

    let status = cmd
        .status()
        .map_err(|e| format!("failed to launch `{}`: {e}", agent.bin_name()))?;
    Ok(status.code().unwrap_or(1) as u8)
}

fn ensure_gemini_workspace_mcp(root: &Path, exe: &str, ws_str: &str) -> Result<(), String> {
    let dir = root.join(".gemini");
    fs::create_dir_all(&dir).map_err(|e| format!("create .gemini: {e}"))?;
    let path = dir.join("settings.json");
    let mut doc: Value = fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| json!({}));
    if !doc.is_object() {
        doc = json!({});
    }
    let servers = doc
        .as_object_mut()
        .unwrap()
        .entry("mcpServers")
        .or_insert_with(|| json!({}));
    if let Some(obj) = servers.as_object_mut() {
        obj.insert(
            "baandi".into(),
            json!({
                "command": exe,
                "args": ["mcp", "--workspace", ws_str]
            }),
        );
    }
    fs::write(
        &path,
        serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", path.display()))
}

fn is_loopback_bind(bind: &str) -> bool {
    matches!(bind, "127.0.0.1" | "localhost" | "::1")
}

fn run_http_bridge(
    ws: &Workspace,
    explicit_name: Option<&str>,
    bind: &str,
    requested_port: u16,
) -> Result<u8, String> {
    // If default port 7821 is busy on a multi-session server, transparently fall back to an ephemeral port.
    let (listener, actual_port) = match McpServer::bind_http_listener(bind, requested_port) {
        Ok(pair) => pair,
        Err(_) if requested_port == 7821 => McpServer::bind_http_listener(bind, 0)
            .map_err(|e| format!("bind {bind}:0 failed: {e}"))?,
        Err(e) => return Err(format!("bind {bind}:{requested_port} failed: {e}")),
    };

    let token = std::env::var(TOKEN_ENV)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(mcp::generate_session_token);
    let url = format!("http://{bind}:{actual_port}/mcp");

    let rec = session::register_session(
        &ws.root,
        explicit_name,
        "http",
        Some(std::process::id()),
        Some(url.clone()),
    )?;

    eprintln!("BAANDI Streamable HTTP MCP bridge [experimental] listening on {url}");
    eprintln!(
        "Notice    : Experimental labs feature; tool schemas and session workflows may evolve."
    );
    eprintln!(
        "Session   : {} ({}) | OS user: {} (uid {})",
        rec.name, rec.session_id, rec.owner_user, rec.owner_uid
    );
    eprintln!("Workspace : {}", ws.root.display());
    eprintln!("Auth      : Authorization: Bearer {token}");
    if !is_loopback_bind(bind) {
        eprintln!(
            "WARNING   : Non-loopback bind ({bind}) uses plaintext HTTP; place behind TLS (Caddy/Nginx) or prefer 127.0.0.1 + SSH/Tailscale."
        );
    }
    eprintln!();
    eprintln!("Connection options:");
    eprintln!(
        "  • Laptop Desktop app / CLI (LAN/HPC): ssh -L {actual_port}:127.0.0.1:{actual_port} {}@<server>",
        rec.owner_user
    );
    eprintln!("  • Web app (claude.ai / chatgpt.com) : expose via your own HTTPS tunnel");
    eprintln!(
        "    (`tailscale funnel {actual_port}` or `cloudflared tunnel --url http://127.0.0.1:{actual_port}`)"
    );
    eprintln!("    and configure the Bearer token above.");
    eprintln!(
        "  • Rename session in chat with `/rename <new-name>` or `baandi hi --rename <new-name>`."
    );
    eprintln!("Press Ctrl-C to stop the bridge (background DFT workers will keep running).");

    let mut server = McpServer::new(Some(ws.root.clone()), false);
    let res = server
        .serve_listener(listener, &token)
        .map_err(|e| format!("HTTP MCP server failed on {bind}:{actual_port}: {e}"));
    session::remove_session(&rec.session_id);
    res?;
    Ok(0)
}

fn print_attach_summary(ws: &Workspace, rec: &session::SessionRecord) {
    let report = ws.inspect();
    println!(
        "Active BAANDI session: {:?} ({}) | OS user: {} (uid {})",
        rec.name, rec.session_id, rec.owner_user, rec.owner_uid
    );
    println!("  Workspace  : {}", ws.root.display());
    println!(
        "  Structures : {}",
        report["structures"]
            .as_array()
            .map(|a| {
                let list: Vec<_> = a.iter().filter_map(Value::as_str).collect();
                if list.is_empty() {
                    "none".into()
                } else {
                    list.join(", ")
                }
            })
            .unwrap_or_else(|| "none".into())
    );
    println!(
        "  Jobs       : {} total ({} running, {} queued, {} completed, {} legacy)",
        report["summary"]["total_jobs"],
        report["summary"]["running"],
        report["summary"]["queued"],
        report["summary"]["completed"],
        report["summary"]["legacy"]
    );
    println!(
        "Open your connected Desktop/Web LLM window (use `/rename <name>` to rename) and start chatting!"
    );
}

fn print_no_cli_help(ws: &Workspace, rec: &session::SessionRecord) {
    print_attach_summary(ws, rec);
    println!();
    println!("No CLI agent (`claude`, `gemini`, `codex`) was detected on PATH.");
    println!("Connect from any Desktop or Web LLM app:");
    println!(
        "  1) Claude Desktop / Codex Desktop : `baandi hi --setup claude-desktop` (or `--setup print`)"
    );
    println!("  2) Web app / LAN / Remote HPC     : `baandi hi --http --port 7821`");
}

/// Generate or install one-time MCP configuration snippets for Desktop/CLI apps.
pub fn run_setup(target: &str) -> Result<(), String> {
    let exe = current_baandi_exe();
    let snippet = json!({
        "mcpServers": {
            "baandi": {
                "command": exe,
                "args": ["mcp", "--follow-active"]
            }
        }
    });
    let pretty = serde_json::to_string_pretty(&snippet).map_err(|e| e.to_string())?;

    match target.to_ascii_lowercase().as_str() {
        "print" | "desktop" => {
            println!(
                "# Add this MCP server once to Claude Desktop, Codex Desktop, or any MCP host."
            );
            println!(
                "# Then run `baandi hi --attach` in any project folder to switch active session instantly."
            );
            println!("{pretty}");
            Ok(())
        }
        "claude-desktop" => {
            let cfg_path = claude_desktop_config_path()?;
            merge_mcp_json_file(&cfg_path, &exe)?;
            println!("Updated Claude Desktop MCP config: {}", cfg_path.display());
            println!(
                "Restart Claude Desktop once. Thereafter, run `baandi hi --attach` in any folder to switch projects without restarting."
            );
            Ok(())
        }
        "gemini" => {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .ok_or("HOME environment variable not set")?;
            let cfg_path = home.join(".gemini").join("settings.json");
            merge_mcp_json_file(&cfg_path, &exe)?;
            println!("Updated Gemini CLI MCP config: {}", cfg_path.display());
            Ok(())
        }
        "codex" => {
            println!("# Add to ~/.codex/config.toml:");
            println!("[mcp_servers.baandi]");
            println!("command = {exe:?}");
            println!("args = [\"mcp\", \"--follow-active\"]");
            Ok(())
        }
        other => Err(format!(
            "unknown --setup target {other:?}; choose one of: claude-desktop, codex, gemini, print"
        )),
    }
}

fn claude_desktop_config_path() -> Result<PathBuf, String> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or("HOME environment variable not set")?;
    #[cfg(target_os = "macos")]
    {
        Ok(home
            .join("Library")
            .join("Application Support")
            .join("Claude")
            .join("claude_desktop_config.json"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(home
            .join(".config")
            .join("Claude")
            .join("claude_desktop_config.json"))
    }
}

fn merge_mcp_json_file(path: &Path, exe: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let mut doc: Value = fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| json!({}));
    if !doc.is_object() {
        return Err(format!("{} is not a JSON object", path.display()));
    }
    let servers = doc
        .as_object_mut()
        .unwrap()
        .entry("mcpServers")
        .or_insert_with(|| json!({}));
    let Some(obj) = servers.as_object_mut() else {
        return Err(format!("{}: mcpServers is not an object", path.display()));
    };
    obj.insert(
        "baandi".into(),
        json!({
            "command": exe,
            "args": ["mcp", "--follow-active"]
        }),
    );
    fs::write(
        path,
        serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", path.display()))
}

/// Run the standalone `baandi mcp` server (stdio by default, or Streamable HTTP).
pub fn run_mcp(args: &McpArgs) -> Result<u8, String> {
    let pinned = if let Some(sel) = args.session.as_deref() {
        let rec = session::find_session(sel)
            .ok_or_else(|| format!("session {sel:?} not found for current OS user"))?;
        Some(PathBuf::from(rec.workspace))
    } else {
        args.workspace.clone()
    };
    let follow = args.follow_active || pinned.is_none();
    let mut server = McpServer::new(pinned, follow);
    if args.http {
        let token = std::env::var(TOKEN_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(mcp::generate_session_token);
        let (listener, actual_port) = McpServer::bind_http_listener(&args.bind, args.port)
            .map_err(|e| format!("bind {}:{} failed: {e}", args.bind, args.port))?;
        eprintln!(
            "BAANDI MCP HTTP [experimental] listening on http://{}:{actual_port}/mcp (Bearer {token})",
            args.bind
        );
        server
            .serve_listener(listener, &token)
            .map_err(|e| format!("HTTP MCP failed: {e}"))?;
    } else {
        server
            .serve_stdio()
            .map_err(|e| format!("stdio MCP failed: {e}"))?;
    }
    Ok(0)
}

/// Optional deterministic handoff synchronization barrier used only when `BAANDI_TEST_HANDOFF_DIR`
/// is set by integration tests. Zero-overhead no-op in production runs.
fn test_handoff_barrier(job_id: &str, stage: &str) {
    let Some(dir) = dft_numerics::switches::os(dft_numerics::switches::Id::TEST_HANDOFF_DIR)
        .and_then(|d| d.to_str())
        .map(str::to_owned)
    else {
        return;
    };
    if dir.trim().is_empty() {
        return;
    }
    let dir = PathBuf::from(dir);
    let ready = dir.join(format!("{job_id}.{stage}.ready"));
    let go = dir.join(format!("{job_id}.{stage}.go"));
    let _ = crate::hi::workspace::atomic_write(&ready, b"ready\n");
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while std::time::Instant::now() < deadline && !go.exists() {
        thread::sleep(Duration::from_millis(5));
    }
}

/// Detached background worker (`baandi _hi-worker --workspace DIR --job-id ID`).
pub fn run_detached_worker(workspace_root: &Path, job_id: &str) -> Result<u8, String> {
    session::verify_workspace_owner(workspace_root)?;
    let ws = Workspace::open(workspace_root);
    let job = ws
        .try_find_job(job_id)?
        .ok_or_else(|| format!("worker: job {job_id:?} not found in {}", ws.root.display()))?;
    let run_dir = ws.resolve_path(&job.run_dir);
    let out_dir = ws.resolve_path(&job.output_dir);
    let pid = std::process::id();

    let write_state = |status: &str, solver_pid: Option<u32>, detail: Option<String>| {
        let st = WorkerState {
            status: status.into(),
            pid,
            solver_pid,
            updated_unix: unix_now(),
            detail,
        };
        crate::hi::workspace::write_worker_state(&run_dir, &st);
    };

    let steer_file = out_dir.join(steer::STEER_FILE);
    let mut steer_rx =
        steer::SteerReceiver::new(steer_file.clone(), out_dir.join(steer::AUDIT_FILE));
    let finalize_queued_cancel = |cmd: Option<steer::SteerCommand>, fallback_reason: &str| -> u8 {
        let already_audited = steer::read_audit(&out_dir).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("cancel")
        });
        let reason_text = cmd
            .as_ref()
            .map(|c| c.reason.clone())
            .unwrap_or_else(|| fallback_reason.to_string());
        if !already_audited {
            let audit_cmd = cmd.unwrap_or_else(|| {
                steer::new_command(
                    format!("ctrl-{job_id}-claim"),
                    None,
                    "baandi-hi-user",
                    &reason_text,
                    steer::SteerAction::Cancel,
                )
            });
            let _ = steer::write_direct_audit(
                &out_dir,
                &audit_cmd,
                "applied",
                Some("cancelled while queued waiting on dependencies".into()),
            );
        }
        write_state(
            "cancelled",
            None,
            Some(format!("cancelled while queued: {reason_text}")),
        );
        crate::progress::EXIT_CANCELLED
    };

    let mut check_queued_cancel = || -> Option<u8> {
        let mut cancel_cmd = None;
        for cmd in steer_rx.poll_commands() {
            if matches!(cmd.action, steer::SteerAction::Cancel) {
                cancel_cmd = Some(cmd);
                break;
            }
        }
        if let Some(cmd) = cancel_cmd {
            let claim = crate::hi::workspace::LaunchClaim {
                winner: "cancel".into(),
                pid,
                updated_unix: unix_now(),
                command_id: Some(cmd.id.clone()),
                reason: Some(cmd.reason.clone()),
            };
            let _ = crate::hi::workspace::try_claim_launch_gate(&run_dir, &claim);
            return Some(finalize_queued_cancel(Some(cmd), "cancelled while queued"));
        }
        if let Some(claim) = crate::hi::workspace::read_launch_claim(&run_dir)
            && claim.winner == "cancel"
        {
            let reason = claim
                .reason
                .unwrap_or_else(|| "cancelled via exclusive launch claim".into());
            return Some(finalize_queued_cancel(None, &reason));
        }
        None
    };

    // Wait on declared DAG dependencies.
    if !job.depends_on.is_empty() {
        write_state(
            "queued",
            None,
            Some(format!("waiting for {}", job.depends_on.join(", "))),
        );
        loop {
            // Check if this queued job itself was cancelled via steer.jsonl or launch.claim.
            if let Some(code) = check_queued_cancel() {
                return Ok(code);
            }

            let mut all_done = true;
            for dep_id in &job.depends_on {
                let Some(dep) = ws.try_find_job(dep_id)? else {
                    write_state(
                        "blocked",
                        None,
                        Some(format!("dependency {dep_id} disappeared")),
                    );
                    return Ok(1);
                };
                let summary = ws.job_live_summary(&dep);
                match summary.status.as_str() {
                    "completed" => {}
                    "running" | "queued" => {
                        all_done = false;
                    }
                    other => {
                        write_state(
                            "blocked",
                            None,
                            Some(format!("dependency {dep_id} ended with status {other}")),
                        );
                        return Ok(1);
                    }
                }
            }
            if all_done {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }

        // Recheck host readiness right when the queued job is released to launch!
        if !job.force_overloaded {
            let req_cores = job.threads.saturating_mul(job.ranks.max(1));
            let host_health = ws.host_health(req_cores, job.estimated_min_ram_mib);
            if !host_health.can_launch {
                write_state(
                    "blocked",
                    None,
                    Some(format!(
                        "host overloaded at dependency release (status={}): {}; resolve resource pressure or resubmit with force=true",
                        host_health.status,
                        host_health.blockers.join(" | ")
                    )),
                );
                return Ok(1);
            }
        }
    }

    // Optional deterministic barrier right BEFORE attempting the atomic launch gate claim.
    test_handoff_barrier(job_id, "before_claim");

    // Mutually exclusive `queued -> running` transition via `O_CREAT | O_EXCL` on `launch.claim`.
    let launch_claim = crate::hi::workspace::LaunchClaim {
        winner: "launch".into(),
        pid,
        updated_unix: unix_now(),
        command_id: None,
        reason: None,
    };
    let won_launch = crate::hi::workspace::try_claim_launch_gate(&run_dir, &launch_claim)?;
    if !won_launch {
        // Canceller won `launch.claim` atomically — NEVER spawn the solver!
        let cancel_cmd = steer_rx
            .poll_commands()
            .into_iter()
            .find(|c| matches!(c.action, steer::SteerAction::Cancel));
        let fallback_reason = crate::hi::workspace::read_launch_claim(&run_dir)
            .and_then(|c| c.reason)
            .unwrap_or_else(|| "cancelled at launch handoff".into());
        return Ok(finalize_queued_cancel(cancel_cmd, &fallback_reason));
    }

    // Optional deterministic barrier right AFTER winning `launch.claim` and BEFORE updating
    // `worker-state.json` / spawning the solver.
    test_handoff_barrier(job_id, "after_claim");

    write_state("running", None, Some("launching solver".into()));
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;

    let mut child = Command::new(&exe)
        .arg("-i")
        .arg(run_dir.join("input.toml"))
        .current_dir(&run_dir)
        .env(steer::STEER_ENV, &steer_file)
        .stdin(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn baandi calculation: {e}"))?;

    // Immediately persist the real solver child PID so cancellation and liveness checks see it.
    write_state("running", Some(child.id()), None);

    let status = child
        .wait()
        .map_err(|e| format!("wait baandi calculation: {e}"))?;

    let code = status.code().unwrap_or(1) as u8;
    let prog_status = fs::read_to_string(out_dir.join(crate::progress::FILE))
        .ok()
        .and_then(|t| {
            crate::monitor::State::parse(&t)
                .end
                .and_then(|e| e["status"].as_str().map(str::to_string))
        });
    let (final_status, final_detail) =
        if code == crate::progress::EXIT_CANCELLED || prog_status.as_deref() == Some("cancelled") {
            ("cancelled", Some("cancelled at safe point".to_string()))
        } else if code == 0 {
            ("completed", None)
        } else if code == 3 {
            ("not_converged", None)
        } else {
            ("failed", None)
        };
    write_state(final_status, None, final_detail);

    maybe_notify_user(job_id, &job.name, final_status);
    Ok(code)
}

fn maybe_notify_user(job_id: &str, name: &str, status: &str) {
    if dft_numerics::switches::present(dft_numerics::switches::Id::NO_NOTIFY) {
        return;
    }
    let msg = format!("BAANDI {job_id} ({name}) finished: {status}");
    #[cfg(target_os = "macos")]
    {
        let escaped = msg.replace('"', "'");
        let script = format!("display notification \"{escaped}\" with title \"BAANDI\"");
        let _ = Command::new("osascript")
            .args(["-e", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("notify-send")
            .args(["BAANDI", &msg])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}
