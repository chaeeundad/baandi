# ADR 0069: Conversational multi-job UX (`baandi hi`) and unified MCP bridge

- Status: **Proposed (Experimental)** (Issue [#146](https://github.com/chaeeundad/baandi/issues/146), 2026-12-02).
- Scope: `crates/dft-cli/src/hi/{mod.rs, launcher.rs, mcp.rs, workspace.rs, session.rs, health.rs, steer.rs, plot.rs, recipes.rs}`, additive safe-point steering hook in `crates/dft-cli/src/progress.rs`, CLI wiring in `crates/dft-cli/src/main.rs`, integration tests in `crates/dft-cli/tests/hi_mcp.rs`, user guide in [baandi-hi.md](../user/baandi-hi.md).
- Written by: gemini-ux (Antigravity / UX architect & implementer).

## Context

Learning a new electronic-structure engine normally requires memorizing proprietary input keys, units, and workflow conventions before running a valid calculation. Researchers also rarely run one isolated job: they iterate on inputs, monitor live SCF/relaxation convergence visually, adjust numerical mixing strategies mid-flight when a calculation oscillates, fork branches to compare physical models, chain follow-up tasks (`relax` -> `bands`/`dos`), and connect to pre-existing manual runs.

At the same time, BAANDI maintains strict architectural principles:
1. Classic `input.toml` single-entry execution (`baandi`, ADR 0053) remains portable and first-class.
2. BAANDI makes zero outbound network calls, stores no LLM API keys, and locks into no single LLM vendor.
3. Physical validation (`validate`), safe-point runtime controls (`dft_engine::refscf::runtime::Runtime`), and audit provenance (`control-audit.jsonl`) are enforced by deterministic Rust code, not prompt conventions.
4. Multi-user Linux/HPC servers require strict OS-user isolation and concurrent multi-session support.

## Decision

1. **Decoupled 4-layer architecture**:
   - `baandi hi`: zero-tag session launcher, multi-session CLI (`--name`, `--rename`, `--list`, `--select`, `--status-line`), Desktop setup helper (`--setup`), active-session binder (`--attach`), and Streamable HTTP launcher (`--http --bind --port`).
   - `baandi mcp`: thin stateless MCP server (`2025-06-18`) supporting both `stdio` and Bearer-authenticated Streamable HTTP (`127.0.0.1` default, optional `--bind <LAN_IP>`, auto-port fallback when default 7821 is busy on multi-session servers).
   - **Workspace Coordinator** (`.baandi/` + `runs/NNN-<slug>/`): manages multi-job DAG lineage (`parent_job_id`, `depends_on`), CPU/thread budget tracking, 2-phase single-use Plan snapshots (`.baandi/plans/`), and automatic read-only discovery of pre-existing manual runs (`legacy-*`).
   - **Detached Background Workers** (`baandi _hi-worker`): one independent OS process per job, surviving LLM session exit or client switches, running standard `input.toml` through BAANDI's single-entry path with `BAANDI_STEER_FILE` enabled.
2. **Single-window end-to-end UX (no terminal switching)**:
   - Two-phase `plan_job` -> `start_job` and `plan_policy_change` -> `apply_policy_change` confirmation completes inside the user's LLM window (CLI, Desktop app, or Web app).
   - Pure-Rust offline PNG renderer (`hi::plot`, zero external crate dependencies, zero `unsafe`) returns structure projections, live SCF convergence charts with policy markers, relaxation trajectories, band-structure diagrams, DOS curves, and multi-job comparisons as MCP `image/png` `ImageContent` alongside unit-annotated JSON numbers, plus a self-contained offline `report.html` (no external CDN/scripts).
3. **Safe-point mid-flight steering with bit-identical classic path**:
   - When `BAANDI_STEER_FILE` is unset (all classic CLI runs), `progress::solve` executes the exact existing `Stepper` loop unchanged.
   - When `BAANDI_STEER_FILE` is set by `_hi-worker`, `progress::solve` wraps `api::stepper` in `dft_engine::refscf::runtime::Runtime`, polling `<output_dir>/steer.jsonl` (mode `0600`) only at safe points, applying closed-allowlist `PolicyPatch` (`mixing_beta`, `mixing_history`, `threshold_ry` tighten-only, `verification`) and `Control` (`pause`, `resume`, `cancel`), writing durable records to `control-audit.jsonl`, and emitting additive `policy_applied`/`control` events to `progress.jsonl`.
   - Safe-point cancellation exits with distinct exit code `6` and terminal status `cancelled` (never `failed`), writing no scientific `results.json`.
   - Non-steerable drivers (`strict_oracle`, unmanaged legacy runs) and terminal jobs reject `control_job` / `plan_policy_change` / `apply_policy_change` immediately; `apply_policy_change` rechecks live steerability before enqueueing.
   - Cancelling a queued job terminates its waiting worker cleanly, persists `cancelled` with an audit entry, and cascades downstream `depends_on` jobs to `blocked` identifying the cancelled dependency while releasing their worker slots. Across the `queued -> running` handoff boundary, `_hi-worker` and `cancel_queued_job` compete atomically via `O_CREAT | O_EXCL` (`create_new(true)`) on `<run_dir>/launch.claim`: if cancellation wins, the worker cannot spawn a solver and exits cooperatively; if launch wins, the canceller never sends `SIGTERM` and never writes `applied` prematurely, deferring safe-point termination and auditing to the solver itself (with `solver_pid` tracked in `WorkerState`).
   - Mid-flight policy changes preserve initial launch settings (`steering.initial_policy`, `{single_path,execution}.initial_verification`) while updating effective final policy in `results.json` (`steering.effective_policy`, `{single_path,execution}.verification`, mixing, threshold) and exposing both under MCP `get_job_results.policy_provenance`.
   - All workspace metadata and session files (`.baandi/jobs.json`, `worker-state.json`, plans, session JSONs) are published via atomic same-directory temp + `sync_data` + `rename`, and job registry reads distinguish missing files from JSON decode errors.
4. **Host readiness guard (`hi::health`)**:
   - Before launching calculations via MCP—and again inside `_hi-worker` when a queued `depends_on` job is released to launch—`check_host_health` (also surfaced in `inspect_workspace` and `plan_job`) probes live CPU load, available RAM/swap, workspace disk space, and an estimated minimum job RAM floor (with optional live `.baandi/health-policy.json` overrides). `start_job` refuses launch and queued workers block without spawning the solver on an `overloaded` host unless explicitly authorized (`force: true` or `BAANDI_HEALTH_BYPASS=1`) to prevent host OOM/freeze on laptops and shared workstations.
5. **Multi-session per-OS-user isolation and `/rename`**:
   - Per-OS-user session registry under `~/.config/baandi/sessions/` (`0700` dir, `0600` files) rejects symlinks, foreign UIDs, and group/world-accessible modes (`mode & 0o077 != 0`).
   - Mutating MCP tools verify workspace UID ownership; file path inputs are canonicalized and rejected if they escape the workspace root.
   - Custom HTTP Bearer tokens are supplied via `BAANDI_MCP_TOKEN` environment variable rather than CLI flags so `ps aux` never leaks tokens on shared Linux hosts.
   - `/rename` is exposed through native MCP Prompts (`prompts/list`, `prompts/get` for `rename` and `sessions`), MCP tool `rename_session`, server instructions, and CLI `baandi hi --rename <name>`.

## Consequences

- Zero new external Cargo dependencies and zero `unsafe` code are introduced; frozen repository files remain untouched.
- Cloud Web apps (`claude.ai`, `chatgpt.com`) cannot directly reach private LAN IPs from cloud backends; they require an explicit user-managed outbound HTTPS tunnel (`tailscale funnel` / `cloudflared`) over the Bearer-authenticated endpoint, while Desktop apps and CLIs can connect over `ssh -L` or LAN directly.
- Embedded recipes (`include_str!`) keep `baandi mcp` self-contained outside repository checkouts.

## Evidence

- Unit tests: `cargo test -p dft-cli --lib -- hi::` (steering static validation & inbox round-trip, embedded recipes, PNG signature/chunks/bands/offline HTML report, legacy run discovery, missing-vs-corrupt `jobs.json` distinction, host health evaluator & macOS parser, session name/UID/path-escape checks, MCP handshake + 22 tools + prompts).
- Integration tests (`crates/dft-cli/tests/hi_mcp.rs`): real stdio MCP detached worker SCF run + live PNGs + DAG fork + 3-way compare + offline `report.html` + `--status-line`, HTTP Bearer 401/200/OPTIONS auth, `--follow-active` workspace switching, multi-session `/rename`/`select_session`/OS-user permission & path-escape enforcement, bands+DOS PNG/HTML report rendering, repeatable rapid multi-job startup stress, `queued -> running` handoff cancellation regression, host health / overloaded launch block regression, and live `dft_engine::refscf::runtime::Runtime` safe-point steering + audit verification.
- Verification gate: `scripts/check.sh fast dft-cli` (build, test, fmt, clippy `-D warnings`, production-check, production-clippy).
