//! `baandi hi` conversational multi-job UX workbench and unified MCP bridge (Issue #146).
//!
//! Keeps BAANDI's core principles intact:
//! - Classic `input.toml` single-entry CLI stays 100% first-class and portable.
//! - Zero outbound network calls from BAANDI; zero LLM API keys or lock-in.
//! - Detached background workers outlive LLM chat sessions and support safe-point steering.
//! - Pure-Rust offline PNG rendering delivers visual intermediate/final results directly in chat.
//! - Multi-session registry with per-OS-user (`0700`/`0600` + UID) access control for shared servers.

pub mod health;
pub mod launcher;
pub mod mcp;
pub mod plot;
pub mod recipes;
pub mod session;
pub mod steer;
pub mod workspace;

use clap::Args;
use std::path::PathBuf;

/// Start a conversational BAANDI session or connect your Desktop/Web LLM app to this workspace.
#[derive(Args, Debug, Clone)]
pub struct HiArgs {
    /// Workspace directory (default: current working directory).
    #[arg(long)]
    pub workspace: Option<PathBuf>,
    /// Human-readable name for this session (default: workspace directory name).
    #[arg(long)]
    pub name: Option<String>,
    /// Rename the current workspace's session (equivalent to `/rename` in chat) and exit.
    #[arg(long)]
    pub rename: Option<String>,
    /// List all active `baandi hi` sessions belonging to the current OS user and exit.
    #[arg(long)]
    pub list: bool,
    /// Switch the active session by session name or ID and exit.
    #[arg(long)]
    pub select: Option<String>,
    /// Print a single-line live status summary (for tmux, shell prompt, or Claude Code statusLine) and exit.
    #[arg(long)]
    pub status_line: bool,
    /// CLI agent to launch (`claude`, `gemini`, `codex`). Auto-detects when omitted.
    #[arg(long)]
    pub agent: Option<String>,
    /// Optional model name forwarded to the selected CLI agent.
    #[arg(long)]
    pub model: Option<String>,
    /// Bind this directory as the active session/workspace for Desktop/Web apps without launching a CLI.
    #[arg(long)]
    pub attach: bool,
    /// Serve Streamable HTTP MCP with a fresh Bearer session token (for LAN/Web/HPC).
    #[arg(long)]
    pub http: bool,
    /// Bind address used with `--http` (default: 127.0.0.1; set a LAN IP for internal network access).
    #[arg(long, default_value = "127.0.0.1")]
    pub bind: String,
    /// Port used with `--http` (default: 7821; 0 auto-selects a free port for multi-session servers).
    #[arg(long, default_value_t = 7821)]
    pub port: u16,
    /// Print or install one-time MCP config (`claude-desktop`, `codex`, `gemini`, `print`).
    #[arg(long)]
    pub setup: Option<String>,
}

/// Run the unified BAANDI MCP server (stdio by default, or Streamable HTTP).
#[derive(Args, Debug, Clone)]
pub struct McpArgs {
    /// Pin the server to a specific workspace directory.
    #[arg(long)]
    pub workspace: Option<PathBuf>,
    /// Pin the server to a named session belonging to the current OS user.
    #[arg(long)]
    pub session: Option<String>,
    /// Follow the active session/workspace set by `baandi hi` (default when --workspace and --session are omitted).
    #[arg(long)]
    pub follow_active: bool,
    /// Serve Streamable HTTP instead of stdio.
    #[arg(long)]
    pub http: bool,
    /// Bind address used with `--http` (default: 127.0.0.1).
    #[arg(long, default_value = "127.0.0.1")]
    pub bind: String,
    /// Port used with `--http` (0 auto-selects a free port).
    #[arg(long, default_value_t = 7821)]
    pub port: u16,
}

/// Internal detached worker spawned by `start_job`.
#[derive(Args, Debug, Clone)]
pub struct WorkerArgs {
    #[arg(long)]
    pub workspace: PathBuf,
    #[arg(long)]
    pub job_id: String,
}
