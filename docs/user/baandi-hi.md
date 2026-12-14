# Conversational multi-job workbench (`baandi hi` & `baandi mcp`) — Experimental

> [!NOTE]
> **Experimental (Labs) feature**: `baandi hi` and `baandi mcp` are built into `baandi` as an experimental UX layer (zero extra dependencies; the classic `baandi` DFT engine path is unaffected). MCP tool schemas, session metadata, and conversational workflows may evolve based on field feedback.

Design reference: [Issue #146](https://github.com/chaeeundad/baandi/issues/146).

`baandi hi` lets researchers run, monitor, visualize, fork, and steer BAANDI calculations through a single LLM chat window (Claude, ChatGPT/Codex, or Gemini — via CLI, Desktop app, or Web app) without memorizing proprietary TOML tags, while keeping standard `input.toml` files and BAANDI's offline, verification-first principles intact.

## Core properties

- **100% compatible with classic `baandi`**: Every managed run writes a standalone, portable `input.toml` under `runs/NNN-<slug>/` and standard `progress.jsonl`, `baandi.lock`, and `results.json` under `runs/NNN-<slug>/results/`. Classic CLI runs also accept `baandi FILE.toml` as a positional alias of `baandi -i FILE.toml`, and single-rank nonmagnetic fixed-occupation `SCF -> Bands/DOS` pipelines can run directly via `[task] type = "workflow"` (`baandi workflow`); `baandi mcp` does not override CLI preflight or workflow v1 exclusions.
- **Offline-first, zero LLM lock-in**: BAANDI makes no outbound network calls and stores no LLM API keys. It exposes a unified MCP server (`baandi mcp`) that connects to your existing LLM client.
- **Non-blocking detached workers**: Calculations execute in independent background worker processes that survive closing or switching LLM sessions.
- **Multi-job & legacy-run native**: Run multiple jobs concurrently (with CPU budget tracking), chain jobs with `depends_on`, fork from existing runs, and automatically discover and link pre-existing manual BAANDI runs in the same workspace.
- **Single-window visual results**: MCP tool responses return both unit-annotated JSON numbers and pure-Rust offline PNG images (structure projections, live SCF convergence with policy markers, relaxation trajectories, DOS curves, and multi-job comparisons).
- **Host readiness & overload protection**: Before launching a calculation—and again when a queued dependency job is released to launch—`baandi mcp` / `_hi-worker` probes live CPU load, available RAM/swap, workspace disk space, and the job's estimated minimum RAM (`check_host_health`, also embedded in `inspect_workspace` and `plan_job`). If the host is critically low on memory/disk or severely overloaded, `start_job` blocks submission and waiting workers transition to `blocked` without spawning the solver unless explicitly authorized (`force: true` or `BAANDI_HEALTH_BYPASS=1`; thresholds tunable via `BAANDI_MIN_FREE_RAM_MIB`, `BAANDI_MAX_LOAD_FACTOR`, or live `.baandi/health-policy.json`).
- **Atomic metadata & mutually exclusive handoff cancellation**: `.baandi/jobs.json`, `worker-state.json`, plans, and session records are published via atomic same-directory temp + `sync_data` + `rename` so concurrent workers never read truncated JSON, and decode errors surface explicitly instead of masking as `"job not found"`. Queued cancellation and solver launch are mutually exclusive via `O_CREAT | O_EXCL` on `<run_dir>/launch.claim`, ensuring no orphan solvers and never recording `"applied"` unless cancellation actually takes effect.
- **Safe-point mid-flight steering**: Numerical policy adjustments (`mixing_beta`, `mixing_history`, `threshold_ry` tighten-only, `verification`) and lifecycle controls (`pause`, `resume`, `cancel`) are applied only at SCF map safe points through `dft_engine::refscf::runtime::Runtime` and recorded in `control-audit.jsonl`.

## Quick start

### 1. CLI agents (`claude`, `gemini`, `codex`)

In any directory (even an empty folder or a folder containing only `POSCAR`):

```sh
baandi hi                      # auto-detects installed claude / gemini / codex
baandi hi --agent claude       # explicit agent selection
baandi hi --agent gemini --model gemini-2.5-pro
```

### 2. Desktop apps (Claude Desktop, Codex/ChatGPT Desktop)

Register the MCP bridge once:

```sh
baandi hi --setup claude-desktop   # merges into Claude Desktop config
baandi hi --setup codex            # prints ~/.codex/config.toml snippet
baandi hi --setup print            # prints generic MCP JSON config
```

Because the registered server uses `baandi mcp --follow-active`, switching projects never requires restarting the desktop app. In any project directory, run:

```sh
baandi hi --attach
```

Then open your Desktop app and start chatting — BAANDI immediately inspects the newly attached directory.

### 3. Internal network (LAN/HPC), multi-session servers, OS-user isolation & Web apps

Multiple `baandi hi` sessions can run concurrently on a shared Linux/macOS server, isolated strictly per OS user (`~/.config/baandi/sessions/` mode `0700`/`0600`, UID verification, path-escape guard, and per-session Bearer tokens passed via `BAANDI_MCP_TOKEN` rather than CLI args so `ps aux` never exposes secrets):

```sh
baandi hi --name pt-co-water --http --port 0       # auto-selects a free port
baandi hi --list                                   # lists only current OS user's sessions
baandi hi --select pt-co-water                     # switches active session
baandi hi --rename pt111-co-solvation              # or type `/rename pt111-co-solvation` in chat!
baandi hi --status-line                            # one-line summary for tmux / shell / statusLine
```

Network connectivity options:
- **Laptop Desktop app / CLI -> LAN or HPC server (recommended)**: Keep `--bind 127.0.0.1` on the server and forward privately via `ssh -L 7821:127.0.0.1:7821 user@server` (or Tailscale).
- **Direct LAN bind**: `baandi hi --http --bind <LAN_IP> --port 0` binds to an internal network IP with Bearer token auth (place behind TLS Caddy/Nginx on shared LANs).
- **Cloud Web apps (`claude.ai`, `chatgpt.com`)**: Cloud backends cannot reach private LAN IPs directly; expose `http://127.0.0.1:<port>` through an explicit outbound HTTPS tunnel (`tailscale funnel` or `cloudflared tunnel`) and supply the printed `Authorization: Bearer <token>` header.

## Workspace layout

```text
my-project/
├── POSCAR
├── old_manual_scf/              # auto-discovered as legacy-old-manual-scf (read-only)
├── .baandi/
│   ├── workspace.json           # CPU budget and job sequence counter
│   ├── jobs.json                # managed job registry and DAG lineage
│   └── plans/                   # single-use validated Plan snapshots
└── runs/
    ├── 001-si-scf/
    │   ├── input.toml           # portable standalone input
    │   ├── run.json             # job metadata, parent_job_id, depends_on
    │   └── results/
    │       ├── progress.jsonl
    │       ├── baandi.lock
    │       ├── steer.jsonl      # safe-point steering inbox (0600)
    │       ├── control-audit.jsonl
    │       ├── results.json
    │       └── plots/
    └── 002-si-bands/
```

## MCP tools (22 tools in 6 groups) & prompts

| Group | Tools |
|---|---|
| Sessions (per OS user) | `list_sessions`, `select_session`, `rename_session` (+ MCP prompts `rename`, `sessions`) |
| Discovery, Health & Compare | `inspect_workspace`, `check_host_health`, `list_jobs`, `compare_jobs` |
| Input & Preflight | `get_schema`, `list_recipes`, `get_recipe`, `validate_input`, `explain_input`, `preview_structure` |
| Plan, Run & Fork | `plan_job`, `start_job`, `fork_job` |
| Monitor & Results | `get_job_status`, `diagnose_job`, `get_job_results` (with SCF/relax/bands/DOS PNGs + offline `report.html`) |
| Safe-Point Steering | `plan_policy_change`, `apply_policy_change`, `control_job` |
