//! End-to-end integration tests for `baandi hi` and `baandi mcp` (Issue #146):
//! - stdio MCP handshake, 2-phase plan -> start detached worker, live SCF plot PNGs,
//!   legacy run adoption, DAG fork (`depends_on`), and multi-job comparison PNGs
//! - localhost Streamable HTTP MCP transport with Bearer token enforcement
//! - `--follow-active` dynamic workspace switching via `baandi hi --attach`
//! - safe-point mid-flight steering (`SteerReceiver` + `control-audit.jsonl`)

#[allow(dead_code)]
mod common;

use dft_cli::hi::{
    mcp::McpServer,
    steer::{self, SteerAction, SteerReceiver},
    workspace,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Cursor, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

fn scratch_dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("baandi-hi-it-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Collect compact diagnostics for `.baandi/jobs.json`, `.baandi/health-policy.json`,
/// and every run's `worker-state.json`, `launch.claim`, `worker.log`, `progress.jsonl`,
/// `steer.jsonl`, and `control-audit.jsonl` (concise enough to stay inside CI's 40-line tail).
fn dump_workspace_diagnostics(root: &Path) -> String {
    use std::fmt::Write as _;
    let compact_json = |text: &str| -> String {
        serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|v| serde_json::to_string(&v).ok())
            .unwrap_or_else(|| text.replace('\n', " "))
    };
    let mut out = String::new();
    let _ = writeln!(out, "=== BAANDI DIAG ({}) ===", root.display());

    let jobs_path = root.join(".baandi/jobs.json");
    match fs::read_to_string(&jobs_path) {
        Ok(s) => {
            let _ = writeln!(out, "jobs.json: {}", compact_json(&s));
        }
        Err(e) => {
            let _ = writeln!(out, "jobs.json: <{e}>");
        }
    }
    if let Ok(hp) = fs::read_to_string(root.join(".baandi/health-policy.json")) {
        let _ = writeln!(out, "health-policy.json: {}", compact_json(&hp));
    }

    let runs_dir = root.join("runs");
    if let Ok(entries) = fs::read_dir(&runs_dir) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for run in dirs {
            if !run.is_dir() {
                continue;
            }
            let name = run.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            let ws = fs::read_to_string(run.join("worker-state.json"))
                .map(|s| compact_json(&s))
                .unwrap_or_else(|_| "<none>".into());
            let claim = fs::read_to_string(run.join("launch.claim"))
                .map(|s| compact_json(&s))
                .unwrap_or_else(|_| "<none>".into());
            let has_res = run.join("results/results.json").is_file();
            let has_lock = run.join("results/baandi.lock").is_file();
            let _ = writeln!(
                out,
                "RUN {name}: results={has_res} lock={has_lock} state={ws} claim={claim}"
            );
            for rel in ["results/steer.jsonl", "results/control-audit.jsonl"] {
                if let Ok(text) = fs::read_to_string(run.join(rel))
                    && !text.trim().is_empty()
                {
                    let lines: Vec<&str> = text.lines().collect();
                    let tail = &lines[lines.len().saturating_sub(3)..];
                    let _ = writeln!(out, "  {rel}: {}", tail.join(" | "));
                }
            }
            if let Ok(text) = fs::read_to_string(run.join("results/worker.log"))
                && !text.trim().is_empty()
            {
                let lines: Vec<&str> = text.lines().collect();
                let tail = &lines[lines.len().saturating_sub(2)..];
                let _ = writeln!(out, "  worker.log(tail): {}", tail.join(" | "));
            }
            if let Ok(text) = fs::read_to_string(run.join("results/progress.jsonl"))
                && !text.trim().is_empty()
            {
                let lines: Vec<&str> = text.lines().collect();
                let last = lines.last().copied().unwrap_or("");
                let _ = writeln!(out, "  progress({} lines, last): {last}", lines.len());
            }
        }
    }
    let _ = writeln!(out, "=== END DIAG ===");
    out
}

/// Kill any lingering worker or solver processes recorded under `root/runs/*` so panicking
/// tests never leave orphan `baandi` processes behind on CI or local hosts.
fn cleanup_workspace_processes(root: &Path) {
    let mut pids = Vec::new();
    if let Ok(entries) = fs::read_dir(root.join("runs")) {
        for entry in entries.flatten() {
            let run = entry.path();
            if let Ok(bytes) = fs::read(run.join("worker-state.json"))
                && let Ok(ws) = serde_json::from_slice::<workspace::WorkerState>(&bytes)
            {
                if ws.pid > 0 {
                    pids.push(ws.pid);
                }
                if let Some(spid) = ws.solver_pid
                    && spid > 0
                {
                    pids.push(spid);
                }
            }
            if let Some(lock) = dft_cli::progress::read_lock(&run.join("results"))
                && lock.pid > 0
            {
                pids.push(lock.pid);
            }
        }
    }
    pids.sort_unstable();
    pids.dedup();
    for pid in pids {
        if dft_cli::progress::pid_alive(pid) {
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
        }
    }
}

/// RAII test workspace guard: dumps full job/worker diagnostics on panic, terminates any
/// lingering workers/solvers, and removes the temporary workspace directory.
struct WorkspaceGuard {
    root: PathBuf,
}

impl WorkspaceGuard {
    fn new(name: &str) -> Self {
        Self {
            root: scratch_dir(name),
        }
    }
}

impl std::ops::Deref for WorkspaceGuard {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.root
    }
}

impl AsRef<Path> for WorkspaceGuard {
    fn as_ref(&self) -> &Path {
        &self.root
    }
}

impl AsRef<std::ffi::OsStr> for WorkspaceGuard {
    fn as_ref(&self) -> &std::ffi::OsStr {
        self.root.as_os_str()
    }
}

impl Drop for WorkspaceGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("{}", dump_workspace_diagnostics(&self.root));
        }
        cleanup_workspace_processes(&self.root);
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn synthetic_scf_toml(upf_path: &Path) -> String {
    let upf = upf_path.display().to_string().replace('\\', "\\\\");
    format!(
        r#"[task]
type = "scf"

[system]
name = "si-synthetic"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "Si"
fractional = [0.13, 0.21, 0.32]

[pseudopotentials]
Si = "{upf}"

[basis]
ecutwfc_ry = 4.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 40
threads = 1
"#
    )
}

fn rpc_call(stdin: &mut impl Write, stdout: &mut BufReader<impl Read>, req: Value) -> Value {
    let line = serde_json::to_string(&req).unwrap();
    writeln!(stdin, "{line}").unwrap();
    stdin.flush().unwrap();
    let mut resp = String::new();
    stdout.read_line(&mut resp).unwrap();
    serde_json::from_str(&resp).unwrap_or_else(|e| panic!("bad json {resp:?}: {e}"))
}

#[test]
fn stdio_mcp_detached_worker_plots_fork_and_legacy_compare() {
    let root = WorkspaceGuard::new("e2e");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    // Seed an existing pre-existing manual run to test legacy discovery.
    fs::create_dir_all(root.join("old_manual/results")).unwrap();
    fs::write(root.join("old_manual/input.toml"), synthetic_scf_toml(&upf)).unwrap();
    fs::write(
        root.join("old_manual/results/results.json"),
        r#"{"converged":true,"verified":true,"energies":{"total_ha":-1.5000}}"#,
    )
    .unwrap();

    let mut child = Command::new(baandi_bin())
        .args(["mcp", "--workspace"])
        .arg(&root)
        .env("BAANDI_NO_NOTIFY", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // 1. Handshake
    let init = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "it", "version": "0.1"}}
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "baandi");
    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
    )
    .unwrap();
    stdin.flush().unwrap();

    // 2. Inspect workspace discovers legacy run + UPF
    let insp = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inspect_workspace", "arguments": {}}}),
    );
    assert_eq!(insp["result"]["isError"], json!(false));
    let insp_json: Value =
        serde_json::from_str(insp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(insp_json["summary"]["legacy"], json!(1));
    assert_eq!(insp_json["workspace_upfs"], json!(["Si.upf"]));

    // 3. Plan job (Phase 1) -> returns valid plan_id + structure preview PNG ImageContent
    let plan_resp = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "plan_job",
                "arguments": {
                    "name": "xx-base",
                    "input_toml": synthetic_scf_toml(&upf),
                    "include_preview": true
                }
            }
        }),
    );
    assert_eq!(plan_resp["result"]["isError"], json!(false));
    let content = plan_resp["result"]["content"].as_array().unwrap();
    assert_eq!(
        content.len(),
        2,
        "expected JSON text + structure preview PNG"
    );
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    assert!(
        content[1]["data"]
            .as_str()
            .unwrap()
            .starts_with("iVBORw0KGgo")
    );
    let plan_json: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(plan_json["valid"], json!(true), "{plan_json}");
    let plan_id = plan_json["plan_id"].as_str().unwrap().to_string();

    // 4. Start job (Phase 2) -> non-blocking detached worker returns immediately
    let start_resp = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "start_job", "arguments": {"plan_id": plan_id}}
        }),
    );
    assert_eq!(start_resp["result"]["isError"], json!(false));
    let start_json: Value =
        serde_json::from_str(start_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(start_json["job_id"], "j001");
    assert_eq!(start_json["detached"], json!(true));

    // 5. Poll get_job_status until j001 finishes, verify live SCF plot PNG
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut final_status = Value::Null;
    let mut saw_scf_png = false;
    while Instant::now() < deadline {
        let st = rpc_call(
            &mut stdin,
            &mut stdout,
            json!({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "get_job_status", "arguments": {"job_id": "j001", "include_plot": true}}
            }),
        );
        let items = st["result"]["content"].as_array().unwrap();
        if items.len() >= 2 && items[1]["mimeType"] == "image/png" {
            saw_scf_png = true;
        }
        let body: Value = serde_json::from_str(items[0]["text"].as_str().unwrap()).unwrap();
        let status_str = body["job"]["status"].as_str().unwrap_or("");
        if matches!(status_str, "completed" | "not_converged" | "failed") {
            final_status = body;
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(final_status["job"]["status"], "completed", "{final_status}");
    assert!(saw_scf_png, "expected SCF convergence PNG plot");
    assert!(root.join("runs/001-xx-base/input.toml").is_file());
    assert!(root.join("runs/001-xx-base/results/results.json").is_file());

    // 6. Fork j001 with mixing_beta override and depends_on=["j001"], then run & compare
    let fork_resp = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {
                "name": "fork_job",
                "arguments": {
                    "source_job_id": "j001",
                    "name": "xx-beta025",
                    "override_toml": "[scf]\nmixing_beta = 0.25\n",
                    "depends_on": ["j001"]
                }
            }
        }),
    );
    assert_eq!(fork_resp["result"]["isError"], json!(false));
    let fork_json: Value =
        serde_json::from_str(fork_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(fork_json["valid"], json!(true), "{fork_json}");
    let fork_plan = fork_json["plan_id"].as_str().unwrap().to_string();

    let start2 = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "start_job", "arguments": {"plan_id": fork_plan}}
        }),
    );
    assert_eq!(start2["result"]["isError"], json!(false));
    let deadline2 = Instant::now() + Duration::from_secs(60);
    let mut status2 = String::new();
    while Instant::now() < deadline2 {
        let st = rpc_call(
            &mut stdin,
            &mut stdout,
            json!({
                "jsonrpc": "2.0", "id": 8, "method": "tools/call",
                "params": {"name": "get_job_status", "arguments": {"job_id": "j002", "include_plot": false}}
            }),
        );
        let body: Value =
            serde_json::from_str(st["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        status2 = body["job"]["status"].as_str().unwrap_or("").to_string();
        if matches!(status2.as_str(), "completed" | "not_converged" | "failed") {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(
        status2,
        "completed",
        "j002 did not complete:\n{}",
        dump_workspace_diagnostics(&root)
    );

    // 7. Compare all jobs (j001, j002, legacy-old-manual) with comparison PNG
    let cmp = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "compare_jobs", "arguments": {"include_plot": true}}
        }),
    );
    let cmp_items = cmp["result"]["content"].as_array().unwrap();
    assert_eq!(cmp_items.len(), 2);
    assert_eq!(cmp_items[1]["mimeType"], "image/png");
    let cmp_json: Value = serde_json::from_str(cmp_items[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(cmp_json["comparisons"].as_array().unwrap().len(), 3);

    // 8. Fetch final job results with offline HTML report & verify `--status-line`
    let res = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "get_job_results", "arguments": {"job_id": "j001", "include_plots": true}}
        }),
    );
    let res_items = res["result"]["content"].as_array().unwrap();
    assert!(
        res_items.len() >= 2,
        "expected results JSON + final SCF PNG"
    );
    let res_json: Value = serde_json::from_str(res_items[0]["text"].as_str().unwrap()).unwrap();
    let html_path = PathBuf::from(res_json["html_report"].as_str().unwrap());
    assert!(html_path.is_file(), "expected offline report.html");
    let html_body = fs::read_to_string(&html_path).unwrap();
    assert!(html_body.contains("data:image/png;base64,iVBORw0KGgo"));

    let sl = Command::new(baandi_bin())
        .args(["hi", "--status-line", "--workspace"])
        .arg(&root)
        .output()
        .unwrap();
    assert!(sl.status.success());
    let sl_text = String::from_utf8_lossy(&sl.stdout);
    assert!(sl_text.contains("3 done"), "{sl_text}");

    drop(stdin);
    let _ = child.wait();
}

#[test]
fn bands_and_dos_results_render_png_and_offline_html_report() {
    let root = scratch_dir("bands-dos");
    let out_dir = root.join("si_bands/results");
    fs::create_dir_all(&out_dir).unwrap();
    fs::write(
        root.join("si_bands/input.toml"),
        "[system]\nname = 'si-bands'\n[task]\ntype = 'bands'\n",
    )
    .unwrap();
    fs::write(
        out_dir.join("results.json"),
        r#"{"converged":true,"verified":true,"energies":{"total_ha":-7.9123}}"#,
    )
    .unwrap();
    fs::write(
        out_dir.join("bands.csv"),
        "# k fractional; distance 1/Bohr; energies eV relative to sampled VBM\n\
         k_index,distance_inv_bohr,kx,ky,kz,band_1,band_2\n\
         0,0.0,0.0,0.0,0.0,-2.5,1.1\n\
         1,0.5,0.25,0.0,0.0,-1.0,1.4\n\
         2,1.0,0.5,0.0,0.0,0.0,1.8\n",
    )
    .unwrap();
    fs::write(
        out_dir.join("bands_labels.csv"),
        "label,k_index,distance\nG,0,0.0\nX,2,1.0\n",
    )
    .unwrap();
    fs::write(
        out_dir.join("bands.json"),
        r#"{"gap_ev":1.1,"path_break_indices":[]}"#,
    )
    .unwrap();
    fs::write(
        out_dir.join("dos.csv"),
        "energy_ev,dos\n-2.0,0.5\n0.0,1.2\n2.0,0.8\n",
    )
    .unwrap();

    let mut srv = McpServer::new(Some(root.clone()), false);
    let resp = srv
        .handle_frame(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_job_results","arguments":{"job_id":"legacy-si-bands","include_plots":true}}}"#,
        )
        .unwrap();
    assert_eq!(resp["result"]["isError"], json!(false));
    let items = resp["result"]["content"].as_array().unwrap();
    assert_eq!(items.len(), 3, "expected JSON + bands PNG + DOS PNG");
    assert_eq!(items[1]["mimeType"], "image/png");
    assert_eq!(items[2]["mimeType"], "image/png");
    assert!(out_dir.join("report.html").is_file());

    let _ = fs::remove_dir_all(&root);
}

fn multi_map_si_toml(upf_path: &Path, extra: &str) -> String {
    let upf = upf_path.display().to_string().replace('\\', "\\\\");
    format!(
        r#"[task]
type = "scf"

[system]
name = "si-e2e"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "Si"
fractional = [0.13, 0.21, 0.32]

[pseudopotentials]
Si = "{upf}"

[basis]
ecutwfc_ry = 14.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 80
threads = 1
{extra}
"#
    )
}

fn spawn_stdio_mcp_with_env(
    root: &Path,
    extra_env: &[(&str, &str)],
) -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
) {
    let mut cmd = Command::new(baandi_bin());
    cmd.args(["mcp", "--workspace"])
        .arg(root)
        .env("BAANDI_NO_NOTIFY", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let init = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pr149-reg", "version": "0.1"}}
        }),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "baandi");
    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    (child, stdin, stdout)
}

fn spawn_stdio_mcp(
    root: &Path,
) -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
) {
    spawn_stdio_mcp_with_env(root, &[])
}

/// Stdio MCP whose steerable solvers hold at their first safe point
/// (`BAANDI_TEST_SAFE_POINT_DIR`) until a steering command is queued in `steer.jsonl` or the
/// test releases them with [`release_first_safe_point`]. A control sent by the test therefore
/// always lands while the SCF is running, however fast the tiny fixture converges (issue #176).
/// Every steerable job started through this server must either receive a control or be
/// released explicitly.
fn spawn_stdio_mcp_held(
    root: &Path,
) -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
    PathBuf,
) {
    let hold_dir = root.join(".baandi/test-safe-point");
    fs::create_dir_all(&hold_dir).unwrap();
    let hold_env = hold_dir.display().to_string();
    let (child, stdin, stdout) =
        spawn_stdio_mcp_with_env(root, &[("BAANDI_TEST_SAFE_POINT_DIR", &hold_env)]);
    (child, stdin, stdout, hold_dir)
}

/// Run directory name (`NNN-slug`) of a started job: the key of its first-safe-point hold files.
fn hold_key(started: &Value) -> String {
    Path::new(started["run_dir"].as_str().unwrap())
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string()
}

/// Wait until the job's solver is running and parked at its first safe point.
fn wait_first_safe_point(hold_dir: &Path, started: &Value, root: &Path) {
    let ready = hold_dir.join(format!("{}.first_safe_point.ready", hold_key(started)));
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        if ready.exists() {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!(
        "timed out waiting for {}\n{}",
        ready.display(),
        dump_workspace_diagnostics(root)
    );
}

/// Let a held job run on without a control (it may also be written before the solver starts).
fn release_first_safe_point(hold_dir: &Path, started: &Value) {
    let go = hold_dir.join(format!("{}.first_safe_point.go", hold_key(started)));
    fs::write(go, b"go\n").unwrap();
}

fn plan_and_start(
    stdin: &mut impl Write,
    stdout: &mut BufReader<impl Read>,
    id_base: i64,
    name: &str,
    toml: &str,
    depends_on: &[&str],
) -> Value {
    let plan = rpc_call(
        stdin,
        stdout,
        json!({
            "jsonrpc": "2.0", "id": id_base, "method": "tools/call",
            "params": {
                "name": "plan_job",
                "arguments": {
                    "name": name,
                    "input_toml": toml,
                    "depends_on": depends_on,
                    "include_preview": false
                }
            }
        }),
    );
    assert_eq!(plan["result"]["isError"], json!(false), "{plan}");
    let pjson: Value =
        serde_json::from_str(plan["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(pjson["valid"], json!(true), "{pjson}");
    let plan_id = pjson["plan_id"].as_str().unwrap();

    let started = rpc_call(
        stdin,
        stdout,
        json!({
            "jsonrpc": "2.0", "id": id_base + 1, "method": "tools/call",
            "params": {"name": "start_job", "arguments": {"plan_id": plan_id}}
        }),
    );
    assert_eq!(started["result"]["isError"], json!(false), "{started}");
    serde_json::from_str(started["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

fn poll_job_status(
    stdin: &mut impl Write,
    stdout: &mut BufReader<impl Read>,
    job_id: &str,
) -> Value {
    let resp = rpc_call(
        stdin,
        stdout,
        json!({
            "jsonrpc": "2.0", "id": 99, "method": "tools/call",
            "params": {"name": "get_job_status", "arguments": {"job_id": job_id, "include_plot": false}}
        }),
    );
    assert_eq!(resp["result"]["isError"], json!(false), "{resp}");
    serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

/// Regression 1 (PR #149 review item 1):
/// Cancelling a running reference SCF reports distinct terminal `cancelled` state (not `failed`),
/// writes applied audit, writes no scientific `results.json`, and exits its worker cleanly.
#[test]
fn regression_pr149_cancel_running_reference_scf_reports_cancelled() {
    let root = WorkspaceGuard::new("reg-cancel-ref");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout, hold_dir) = spawn_stdio_mcp_held(&root);
    let toml = multi_map_si_toml(&upf, "mixing_beta = 0.05\n");
    let started = plan_and_start(&mut stdin, &mut stdout, 10, "cancel-ref", &toml, &[]);
    let job_id = started["job_id"].as_str().unwrap().to_string();
    let worker_pid = started["pid"].as_u64().unwrap() as u32;
    let out_dir = root.join(started["output_dir"].as_str().unwrap());

    // The solver is parked at its first safe point until the cancel is queued, so the
    // cancellation is guaranteed to land mid-run (no race with the fast fixture SCF).
    wait_first_safe_point(&hold_dir, &started, &root);
    let ctrl = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 20, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": job_id, "action": "cancel", "reason": "regression test cancel"}}
        }),
    );
    assert_eq!(ctrl["result"]["isError"], json!(false), "{ctrl}");

    // Wait for terminal status and worker exit.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut terminal = Value::Null;
    while Instant::now() < deadline {
        let st = poll_job_status(&mut stdin, &mut stdout, &job_id);
        let s = st["job"]["status"].as_str().unwrap_or("");
        if matches!(s, "cancelled" | "failed" | "completed" | "not_converged") {
            terminal = st;
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        terminal["job"]["status"], "cancelled",
        "expected distinct terminal 'cancelled' state, got: {terminal}"
    );
    assert!(
        !out_dir.join("results.json").exists(),
        "cancelled SCF must not write scientific results.json"
    );
    let audit = steer::read_audit(&out_dir);
    assert!(
        audit.iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("cancel")
        }),
        "expected applied cancel audit entry, got: {audit:?}"
    );

    // Confirm progress.jsonl end record also carries `cancelled`.
    let prog = fs::read_to_string(out_dir.join(dft_cli::progress::FILE)).unwrap();
    let parsed_prog = dft_cli::monitor::State::parse(&prog);
    assert_eq!(
        parsed_prog.end.as_ref().and_then(|e| e["status"].as_str()),
        Some("cancelled")
    );

    // Wait briefly for worker process to release its slot.
    let exit_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < exit_deadline && dft_cli::progress::pid_alive(worker_pid) {
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        !dft_cli::progress::pid_alive(worker_pid),
        "cancelled worker pid {worker_pid} should have exited"
    );

    // Control on terminal cancelled job must be rejected immediately.
    let after = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 21, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": job_id, "action": "cancel", "reason": "duplicate"}}
        }),
    );
    assert_eq!(after["result"]["isError"], json!(true), "{after}");

    drop(stdin);
    let _ = child.wait();
}

/// Regression 2 (PR #149 review item 2):
/// Non-steerable strict oracle rejects controls immediately (no bogus "Queued for next safe point",
/// no audit entry), terminal jobs reject controls, and `apply_policy_change` rechecks liveness.
#[test]
fn regression_pr149_strict_oracle_terminal_and_stale_plan_rejected() {
    let root = WorkspaceGuard::new("reg-strict");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout, hold_dir) = spawn_stdio_mcp_held(&root);

    // 2a. Strict oracle job via `[performance] reference_strict = true`
    let strict_toml = multi_map_si_toml(&upf, "\n[performance]\nreference_strict = true\n");
    let strict_started =
        plan_and_start(&mut stdin, &mut stdout, 30, "strict-run", &strict_toml, &[]);
    // The strict oracle is not steerable and never parks; release it anyway so the test does
    // not depend on which driver honours the hold.
    release_first_safe_point(&hold_dir, &strict_started);
    let strict_id = strict_started["job_id"].as_str().unwrap().to_string();
    let strict_out = root.join(strict_started["output_dir"].as_str().unwrap());

    let strict_cancel = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 35, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": strict_id, "action": "cancel", "reason": "try cancel strict"}}
        }),
    );
    assert_eq!(
        strict_cancel["result"]["isError"],
        json!(true),
        "strict oracle cancel must be rejected immediately: {strict_cancel}"
    );
    let strict_pol = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 36, "method": "tools/call",
            "params": {"name": "plan_policy_change", "arguments": {"job_id": strict_id, "mixing_beta": 0.2, "reason": "try steer strict"}}
        }),
    );
    assert_eq!(
        strict_pol["result"]["isError"],
        json!(true),
        "strict oracle policy plan must be rejected immediately: {strict_pol}"
    );
    assert!(!strict_out.join(steer::STEER_FILE).exists());

    // Wait for strict oracle to finish cleanly.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut strict_final = String::new();
    while Instant::now() < deadline {
        let st = poll_job_status(&mut stdin, &mut stdout, &strict_id);
        strict_final = st["job"]["status"].as_str().unwrap_or("").to_string();
        if matches!(
            strict_final.as_str(),
            "completed" | "not_converged" | "failed"
        ) {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(strict_final, "completed");
    assert!(steer::read_audit(&strict_out).is_empty());

    // 2b. Pending policy plan created while running (paused) must be rejected if applied after completion.
    let ref_toml = multi_map_si_toml(&upf, "mixing_beta = 0.2\n");
    let ref_started = plan_and_start(&mut stdin, &mut stdout, 40, "ref-stale", &ref_toml, &[]);
    let ref_id = ref_started["job_id"].as_str().unwrap().to_string();
    let ref_out = root.join(ref_started["output_dir"].as_str().unwrap());

    // Pause while running so we can deterministically create a pending policy plan.
    wait_first_safe_point(&hold_dir, &ref_started, &root);
    let pause = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 45, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": ref_id, "action": "pause", "reason": "hold for stale plan"}}
        }),
    );
    assert_eq!(pause["result"]["isError"], json!(false), "{pause}");

    // Wait until pause is recorded in audit (ensuring job is paused & alive).
    let p_deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < p_deadline {
        if steer::read_audit(&ref_out).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("pause")
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }

    let pol = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 46, "method": "tools/call",
            "params": {"name": "plan_policy_change", "arguments": {"job_id": ref_id, "mixing_beta": 0.15, "reason": "will become stale"}}
        }),
    );
    assert_eq!(pol["result"]["isError"], json!(false), "{pol}");
    let pol_json: Value =
        serde_json::from_str(pol["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let stale_plan_id = pol_json["plan_id"].as_str().unwrap().to_string();

    // Resume and wait for job to reach terminal `completed`.
    let resume = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 47, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": ref_id, "action": "resume", "reason": "let finish"}}
        }),
    );
    assert_eq!(resume["result"]["isError"], json!(false), "{resume}");

    let r_deadline = Instant::now() + Duration::from_secs(60);
    let mut ref_final = String::new();
    while Instant::now() < r_deadline {
        let st = poll_job_status(&mut stdin, &mut stdout, &ref_id);
        ref_final = st["job"]["status"].as_str().unwrap_or("").to_string();
        if matches!(ref_final.as_str(), "completed" | "not_converged" | "failed") {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(ref_final, "completed");

    // Now applying the stale pending policy plan MUST fail on liveness recheck!
    let stale_apply = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 48, "method": "tools/call",
            "params": {"name": "apply_policy_change", "arguments": {"plan_id": stale_plan_id}}
        }),
    );
    assert_eq!(
        stale_apply["result"]["isError"],
        json!(true),
        "applying policy plan after job completion must be rejected: {stale_apply}"
    );

    // Control on terminal completed job must also be rejected!
    let term_ctrl = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 49, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": ref_id, "action": "cancel", "reason": "too late"}}
        }),
    );
    assert_eq!(term_ctrl["result"]["isError"], json!(true), "{term_ctrl}");

    drop(stdin);
    let _ = child.wait();
}

/// Regression 3 (PR #149 review item 3):
/// In queued dependency chain A -> B -> C, cancelling B while waiting on A persists B as `cancelled`
/// with a cancellation audit entry, transitions C to `blocked` naming B, releases both worker slots,
/// and remains consistent after reconnecting MCP and letting A finish.
#[test]
fn regression_pr149_cancel_queued_dependency_chain_persists_and_blocks_downstream() {
    let root = WorkspaceGuard::new("reg-dep-chain");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child1, mut stdin1, mut stdout1, hold_dir) = spawn_stdio_mcp_held(&root);
    let toml_a = multi_map_si_toml(&upf, "mixing_beta = 0.2\n");
    let toml_bc = synthetic_scf_toml(&upf);

    let job_a = plan_and_start(&mut stdin1, &mut stdout1, 10, "chain-a", &toml_a, &[]);
    let id_a = job_a["job_id"].as_str().unwrap().to_string();
    let out_a = root.join(job_a["output_dir"].as_str().unwrap());

    // Pause A so B and C deterministically stay queued waiting on A (A is parked at its
    // first safe point until the pause is queued, so it cannot finish first).
    wait_first_safe_point(&hold_dir, &job_a, &root);
    let pause_a = rpc_call(
        &mut stdin1,
        &mut stdout1,
        json!({
            "jsonrpc": "2.0", "id": 15, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_a, "action": "pause", "reason": "hold A"}}
        }),
    );
    assert_eq!(pause_a["result"]["isError"], json!(false), "{pause_a}");
    let p_deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < p_deadline {
        if steer::read_audit(&out_a).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("pause")
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }

    let job_b = plan_and_start(&mut stdin1, &mut stdout1, 20, "chain-b", &toml_bc, &[&id_a]);
    let id_b = job_b["job_id"].as_str().unwrap().to_string();
    let pid_b = job_b["pid"].as_u64().unwrap() as u32;
    let out_b = root.join(job_b["output_dir"].as_str().unwrap());

    let job_c = plan_and_start(&mut stdin1, &mut stdout1, 30, "chain-c", &toml_bc, &[&id_b]);
    let id_c = job_c["job_id"].as_str().unwrap().to_string();
    let pid_c = job_c["pid"].as_u64().unwrap() as u32;
    let out_c = root.join(job_c["output_dir"].as_str().unwrap());

    assert_eq!(
        poll_job_status(&mut stdin1, &mut stdout1, &id_b)["job"]["status"],
        "queued"
    );
    assert_eq!(
        poll_job_status(&mut stdin1, &mut stdout1, &id_c)["job"]["status"],
        "queued"
    );

    // Cancel B while queued on A.
    let cancel_b = rpc_call(
        &mut stdin1,
        &mut stdout1,
        json!({
            "jsonrpc": "2.0", "id": 40, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_b, "action": "cancel", "reason": "drop B"}}
        }),
    );
    assert_eq!(cancel_b["result"]["isError"], json!(false), "{cancel_b}");

    // Wait for C to cascade to blocked and both B and C worker slots to be released.
    let c_deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < c_deadline {
        let st_c = poll_job_status(&mut stdin1, &mut stdout1, &id_c);
        if st_c["job"]["status"] == "blocked"
            && !dft_cli::progress::pid_alive(pid_b)
            && !dft_cli::progress::pid_alive(pid_c)
        {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    // Disconnect MCP completely and reconnect with a brand-new stdio MCP process.
    drop(stdin1);
    let _ = child1.wait();

    let (mut child2, mut stdin2, mut stdout2) = spawn_stdio_mcp(&root);

    // Resume A and wait for A to complete.
    let resume_a = rpc_call(
        &mut stdin2,
        &mut stdout2,
        json!({
            "jsonrpc": "2.0", "id": 50, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_a, "action": "resume", "reason": "finish A"}}
        }),
    );
    assert_eq!(resume_a["result"]["isError"], json!(false), "{resume_a}");

    let a_deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < a_deadline {
        let st = poll_job_status(&mut stdin2, &mut stdout2, &id_a);
        if matches!(
            st["job"]["status"].as_str(),
            Some("completed" | "not_converged" | "failed" | "cancelled")
        ) {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    let final_a = poll_job_status(&mut stdin2, &mut stdout2, &id_a);
    let final_b = poll_job_status(&mut stdin2, &mut stdout2, &id_b);
    let final_c = poll_job_status(&mut stdin2, &mut stdout2, &id_c);

    assert_eq!(final_a["job"]["status"], "completed");
    assert_eq!(final_b["job"]["status"], "cancelled", "{final_b}");
    assert_eq!(final_c["job"]["status"], "blocked", "{final_c}");
    assert!(
        final_c["job"]["detail"]
            .as_str()
            .unwrap_or("")
            .contains(&id_b),
        "C blocked detail must identify B ({id_b}): {final_c}"
    );
    assert!(
        !dft_cli::progress::pid_alive(pid_b),
        "B worker slot not released"
    );
    assert!(
        !dft_cli::progress::pid_alive(pid_c),
        "C worker slot not released"
    );
    assert!(!out_b.join("results.json").exists());
    assert!(!out_c.join("results.json").exists());

    let audit_b = steer::read_audit(&out_b);
    assert!(
        audit_b.iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("cancel")
        }),
        "B must have durable cancellation audit entry: {audit_b:?}"
    );

    drop(stdin2);
    let _ = child2.wait();
    let _ = fs::remove_dir_all(&root);
}

/// Regression 4 (PR #149 review item 4):
/// Disabling verification mid-run preserves initial policy (`fixed_point`) for provenance
/// while recording effective final policy (`off`) in `results.json` and exposing both in MCP results.
#[test]
fn regression_pr149_mid_run_verification_off_updates_effective_policy_provenance() {
    let root = WorkspaceGuard::new("reg-verify-prov");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout, hold_dir) = spawn_stdio_mcp_held(&root);
    let toml = multi_map_si_toml(&upf, "mixing_beta = 0.2\n");
    let started = plan_and_start(&mut stdin, &mut stdout, 10, "verify-off", &toml, &[]);
    let job_id = started["job_id"].as_str().unwrap().to_string();
    let out_dir = root.join(started["output_dir"].as_str().unwrap());

    // Pause deterministically mid-run so verification=false applies before convergence
    // (the solver is parked at its first safe point until the pause is queued).
    wait_first_safe_point(&hold_dir, &started, &root);
    let pause = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 20, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": job_id, "action": "pause", "reason": "pause for verification toggle"}}
        }),
    );
    assert_eq!(pause["result"]["isError"], json!(false), "{pause}");

    let p_deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < p_deadline {
        if steer::read_audit(&out_dir).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("pause")
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }

    let plan_pol = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 21, "method": "tools/call",
            "params": {"name": "plan_policy_change", "arguments": {"job_id": job_id, "verification": false, "reason": "disable verification mid-run"}}
        }),
    );
    assert_eq!(plan_pol["result"]["isError"], json!(false), "{plan_pol}");
    let pol_json: Value =
        serde_json::from_str(plan_pol["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let pol_id = pol_json["plan_id"].as_str().unwrap().to_string();

    let apply_pol = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 22, "method": "tools/call",
            "params": {"name": "apply_policy_change", "arguments": {"plan_id": pol_id}}
        }),
    );
    assert_eq!(apply_pol["result"]["isError"], json!(false), "{apply_pol}");

    // Wait until policy change is recorded as applied in control-audit.jsonl, then resume.
    let a_deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < a_deadline {
        if steer::read_audit(&out_dir).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("policy")
                && e["action"]["verification"] == json!(false)
        }) {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }

    let resume = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 23, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": job_id, "action": "resume", "reason": "continue without verification"}}
        }),
    );
    assert_eq!(resume["result"]["isError"], json!(false), "{resume}");

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut final_st = Value::Null;
    while Instant::now() < deadline {
        final_st = poll_job_status(&mut stdin, &mut stdout, &job_id);
        if matches!(
            final_st["job"]["status"].as_str(),
            Some("completed" | "not_converged" | "failed" | "cancelled")
        ) {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(final_st["job"]["status"], "completed", "{final_st}");

    // Inspect results.json on disk.
    let results_disk: Value =
        serde_json::from_slice(&fs::read(out_dir.join("results.json")).unwrap()).unwrap();
    assert!(
        results_disk["verification"].is_null(),
        "verification certificate must be absent when disabled mid-run"
    );
    assert_eq!(results_disk["execution"]["verification"], "off");
    assert_eq!(results_disk["single_path"]["verification"], "off");
    assert_eq!(
        results_disk["execution"]["initial_verification"],
        "fixed_point"
    );
    assert_eq!(
        results_disk["single_path"]["initial_verification"],
        "fixed_point"
    );
    assert_eq!(
        results_disk["steering"]["initial_policy"]["verification"],
        "fixed_point"
    );
    assert_eq!(
        results_disk["steering"]["effective_policy"]["verification"],
        "off"
    );
    assert_eq!(results_disk["steering"]["policy_revision"], json!(1));

    // Inspect MCP get_job_results exposure.
    let mcp_res = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 24, "method": "tools/call",
            "params": {"name": "get_job_results", "arguments": {"job_id": job_id, "include_plots": false}}
        }),
    );
    assert_eq!(mcp_res["result"]["isError"], json!(false), "{mcp_res}");
    let mcp_json: Value =
        serde_json::from_str(mcp_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        mcp_json["policy_provenance"]["initial_policy"]["verification"],
        "fixed_point"
    );
    assert_eq!(
        mcp_json["policy_provenance"]["effective_policy"]["verification"],
        "off"
    );
    assert_eq!(mcp_json["policy_provenance"]["policy_revision"], json!(1));

    drop(stdin);
    let _ = child.wait();
}

#[test]
fn localhost_http_mcp_enforces_bearer_token_and_serves_tools() {
    let root = scratch_dir("http");
    let mut srv = McpServer::new(Some(root.clone()), false);

    let mut send_raw = |req: &str| -> String {
        let mut out = Vec::new();
        srv.handle_http_exchange(Cursor::new(req.as_bytes()), &mut out, "tok-secret-42")
            .unwrap();
        String::from_utf8(out).unwrap()
    };

    // Unauthenticated /health succeeds
    let health = send_raw("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(health.starts_with("HTTP/1.1 200 OK"), "{health}");

    // Unauthenticated POST /mcp is rejected with 401
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let unauth = send_raw(&format!(
        "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ));
    assert!(unauth.starts_with("HTTP/1.1 401"), "{unauth}");

    // Authenticated POST /mcp succeeds
    let auth = send_raw(&format!(
        "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok-secret-42\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ));
    assert!(auth.starts_with("HTTP/1.1 200 OK"), "{auth}");
    assert!(auth.contains(r#""result":{}"#), "{auth}");

    // CORS preflight OPTIONS succeeds
    let opt = send_raw("OPTIONS /mcp HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(opt.starts_with("HTTP/1.1 204"), "{opt}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn follow_active_switches_workspace_via_baandi_hi_attach() {
    let cfg_dir = scratch_dir("cfg");
    let ws_a = scratch_dir("ws-a");
    let ws_b = scratch_dir("ws-b");
    fs::write(ws_a.join("POSCAR"), "A\n1.0\n").unwrap();
    fs::write(ws_b.join("molecule.xyz"), "1\nH\nH 0 0 0\n").unwrap();

    // Run `baandi hi --attach` against ws_a
    let out_a = Command::new(baandi_bin())
        .args(["hi", "--attach", "--workspace"])
        .arg(&ws_a)
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .output()
        .unwrap();
    assert!(
        out_a.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out_a.stderr)
    );

    // Spawn a single `--follow-active` MCP server and inspect ws_a, then switch to ws_b without restarting!
    let mut child = Command::new(baandi_bin())
        .args(["mcp", "--follow-active"])
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let r1 = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"inspect_workspace","arguments":{}}}),
    );
    let j1: Value =
        serde_json::from_str(r1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(j1["structures"], json!(["POSCAR"]));

    // Switch active workspace to ws_b while the SAME MCP server stays alive!
    let out_b = Command::new(baandi_bin())
        .args(["hi", "--attach", "--workspace"])
        .arg(&ws_b)
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .output()
        .unwrap();
    assert!(out_b.status.success());

    let r2 = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"inspect_workspace","arguments":{}}}),
    );
    let j2: Value =
        serde_json::from_str(r2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(j2["structures"], json!(["molecule.xyz"]));

    drop(stdin);
    let _ = child.wait();
    let _ = fs::remove_dir_all(&cfg_dir);
    let _ = fs::remove_dir_all(&ws_a);
    let _ = fs::remove_dir_all(&ws_b);
}

#[test]
fn steer_receiver_applies_valid_policy_and_audits_rejected_relaxation() {
    use dft_engine::{
        GammaReal, ScfOptions, SpeciesPotential, Verification,
        input::{Atom, Cell, parse_upf},
        refscf::{driver, profile::Profile, runtime::Runtime},
        refstart::StartInput,
    };

    let dir = scratch_dir("steer");
    let steer_path = dir.join(steer::STEER_FILE);
    let audit_path = dir.join(steer::AUDIT_FILE);

    let cell =
        Cell::from_user_rows_bohr([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
    let atoms = [Atom::new("Xx", [0.13, 0.21, 0.32])];
    let pp = parse_upf(&common::fixture()).unwrap();
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let options = ScfOptions {
        cutoff_hartree: 1.5,
        bands: Some(4),
        gamma_real: GammaReal::On,
        max_iterations: 40,
        verification: Verification::Off,
        ..Default::default()
    };
    let profile = Profile {
        threshold_ry: 1e-6,
        ..Profile::default()
    };
    dft_mpi::simulate(1, |comm| {
        let input = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &options,
        };
        let mut runtime = Runtime::new(driver::stepper_with(input, profile, comm));
        runtime.initialize().unwrap();
        while !runtime.snapshot().state.terminal() {
            runtime.step().unwrap();
            if runtime.snapshot().safe_point {
                break;
            }
        }
        assert!(runtime.snapshot().safe_point, "expected a live safe point");

        // Enqueue one valid beta change and one forbidden threshold relaxation (1e-2 > 1e-6)
        steer::enqueue(
            &dir,
            &steer::new_command(
                "c1".into(),
                Some("p1".into()),
                "tester",
                "dampen mixing",
                SteerAction::Policy {
                    mixing_beta: Some(0.15),
                    mixing_history: None,
                    threshold_ry: None,
                    verification: None,
                },
            ),
        )
        .unwrap();
        steer::enqueue(
            &dir,
            &steer::new_command(
                "c2".into(),
                Some("p2".into()),
                "tester",
                "illegal relaxation or duplicate patch on same map",
                SteerAction::Policy {
                    mixing_beta: None,
                    mixing_history: None,
                    threshold_ry: Some(1e-2),
                    verification: None,
                },
            ),
        )
        .unwrap();

        let mut rx = SteerReceiver::new(steer_path.clone(), audit_path.clone());
        let mut events = Vec::new();
        rx.apply_pending(&mut runtime, |ev, val| events.push((ev.to_string(), val)));

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "policy_applied");
        assert_eq!(events[0].1["mixing_beta"], json!(0.15));

        let audit = steer::read_audit(&dir);
        assert_eq!(audit.len(), 2);
        assert_eq!(audit[0]["outcome"], "applied");
        assert_eq!(audit[1]["outcome"], "rejected");
    });

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_session_rename_select_and_os_user_access_control() {
    let cfg_dir = scratch_dir("ms-cfg");
    let ws1 = scratch_dir("ms-ws1");
    let ws2 = scratch_dir("ms-ws2");
    fs::write(ws1.join("POSCAR"), "WS1\n1.0\n").unwrap();
    fs::write(ws2.join("slab.vasp"), "WS2\n1.0\n").unwrap();

    // Register two sessions under the same OS user on the same server
    let s1 = Command::new(baandi_bin())
        .args(["hi", "--attach", "--name", "pt-water", "--workspace"])
        .arg(&ws1)
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .output()
        .unwrap();
    assert!(
        s1.status.success(),
        "{:?}",
        String::from_utf8_lossy(&s1.stderr)
    );

    let s2 = Command::new(baandi_bin())
        .args(["hi", "--attach", "--name", "nio-afm", "--workspace"])
        .arg(&ws2)
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .output()
        .unwrap();
    assert!(
        s2.status.success(),
        "{:?}",
        String::from_utf8_lossy(&s2.stderr)
    );

    // CLI `--list` shows both sessions
    let listed = Command::new(baandi_bin())
        .args(["hi", "--list"])
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .output()
        .unwrap();
    assert!(listed.status.success());
    let list_out = String::from_utf8_lossy(&listed.stdout);
    assert!(
        list_out.contains("pt-water") && list_out.contains("nio-afm"),
        "{list_out}"
    );

    // Spawn MCP server and verify prompts/get("rename"), rename_session, select_session, and path-escape denial
    let mut child = Command::new(baandi_bin())
        .args(["mcp", "--follow-active"])
        .env(workspace::ACTIVE_WORKSPACE_ENV, &cfg_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // Native MCP prompt `/rename`
    let pr = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":1,"method":"prompts/get","params":{"name":"rename","arguments":{"name":"nio-afm-u5"}}}),
    );
    assert!(
        pr["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .contains("nio-afm-u5")
    );

    // Execute rename_session tool
    let ren = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rename_session","arguments":{"name":"nio-afm-u5"}}}),
    );
    assert_eq!(ren["result"]["isError"], json!(false));
    let ren_json: Value =
        serde_json::from_str(ren["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ren_json["renamed"]["name"], "nio-afm-u5");

    // Select first session by name and verify inspect_workspace switches cleanly
    let sel = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"select_session","arguments":{"session":"pt-water"}}}),
    );
    assert_eq!(sel["result"]["isError"], json!(false));

    let insp = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"inspect_workspace","arguments":{}}}),
    );
    let insp_json: Value =
        serde_json::from_str(insp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(insp_json["structures"], json!(["POSCAR"]));

    // Path traversal outside workspace is rejected (targeting sibling workspace's real file)
    let sibling_file = ws2.join("slab.vasp").display().to_string();
    let escape = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"validate_input","arguments":{"path": sibling_file}}}),
    );
    assert_eq!(escape["result"]["isError"], json!(true));
    assert!(
        escape["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("escapes workspace root"),
        "{escape}"
    );

    // Unsafe 0644 session file is ignored by OS-user access control
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let bogus = cfg_dir.join("sessions/s-forged.json");
        fs::write(
            &bogus,
            r#"{"schema":"baandi-session-1","session_id":"s-forged","name":"forged","workspace":"/tmp","owner_uid":0,"owner_user":"root","host":"x","pid":null,"transport":"attached","started_unix":0,"updated_unix":0}"#,
        )
        .unwrap();
        fs::set_permissions(&bogus, fs::Permissions::from_mode(0o644)).unwrap();

        let ls = rpc_call(
            &mut stdin,
            &mut stdout,
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"list_sessions","arguments":{}}}),
        );
        let ls_json: Value =
            serde_json::from_str(ls["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let names: Vec<_> = ls_json["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["name"].as_str().unwrap())
            .collect();
        assert!(
            !names.contains(&"forged"),
            "unsafe/foreign session must be rejected"
        );
        assert!(names.contains(&"pt-water") && names.contains(&"nio-afm-u5"));
    }

    drop(stdin);
    let _ = child.wait();
    let _ = fs::remove_dir_all(&cfg_dir);
    let _ = fs::remove_dir_all(&ws1);
    let _ = fs::remove_dir_all(&ws2);
}

/// Regression 5 (PR #149 follow-up item 1 & 2):
/// Rapid back-to-back multi-job launches must never suffer truncated `.baandi/jobs.json`
/// reads or spurious `"job not found"` worker failures across repeated rounds.
#[test]
fn regression_pr149_repeatable_rapid_multi_job_startup() {
    let root = WorkspaceGuard::new("reg-rapid-startup");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout) = spawn_stdio_mcp(&root);
    let toml = synthetic_scf_toml(&upf);

    let mut id_counter = 100i64;
    for round in 0..2 {
        let mut launched = Vec::new();
        for i in 0..4 {
            let name = format!("rapid-r{round}-j{i}");
            let started = plan_and_start(&mut stdin, &mut stdout, id_counter, &name, &toml, &[]);
            id_counter += 10;
            launched.push((
                started["job_id"].as_str().unwrap().to_string(),
                root.join(started["output_dir"].as_str().unwrap()),
            ));
        }

        let deadline = Instant::now() + Duration::from_secs(60);
        for (job_id, out_dir) in &launched {
            let mut terminal = Value::Null;
            while Instant::now() < deadline {
                let st = poll_job_status(&mut stdin, &mut stdout, job_id);
                let s = st["job"]["status"].as_str().unwrap_or("");
                if matches!(s, "completed" | "not_converged" | "failed" | "cancelled") {
                    terminal = st;
                    break;
                }
                thread::sleep(Duration::from_millis(40));
            }
            assert_eq!(
                terminal["job"]["status"],
                "completed",
                "round {round} job {job_id} did not complete: {terminal}\n{}",
                dump_workspace_diagnostics(&root)
            );
            assert!(
                out_dir.join("results.json").is_file(),
                "round {round} job {job_id} missing results.json\n{}",
                dump_workspace_diagnostics(&root)
            );
            let wlog = fs::read_to_string(out_dir.join("worker.log")).unwrap_or_default();
            assert!(
                !wlog.contains("not found") && !wlog.contains("decode"),
                "unexpected worker.log error for {job_id}: {wlog}"
            );
        }
    }

    drop(stdin);
    let _ = child.wait();
}

/// Regression 6 (PR #149 follow-up item 3):
/// Cancelling across the `queued -> running` handoff boundary must ensure any spawned solver
/// child exits cleanly (no orphan solver) and never record `"applied"` in `control-audit.jsonl`
/// unless cancellation actually took effect.
#[test]
fn regression_pr149_cancel_at_queued_to_running_handoff() {
    let root = WorkspaceGuard::new("reg-handoff-cancel");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout, hold_dir) = spawn_stdio_mcp_held(&root);
    let toml_a = multi_map_si_toml(&upf, "mixing_beta = 0.05\n");
    let toml_b = multi_map_si_toml(&upf, "mixing_beta = 0.05\n");

    let mut id_counter = 200i64;
    for (trial, offset_ms) in [0u64, 30, 90].into_iter().enumerate() {
        let job_a = plan_and_start(
            &mut stdin,
            &mut stdout,
            id_counter,
            &format!("handoff-a-{trial}"),
            &toml_a,
            &[],
        );
        id_counter += 10;
        let id_a = job_a["job_id"].as_str().unwrap().to_string();
        let out_a = root.join(job_a["output_dir"].as_str().unwrap());

        // Pause A so B deterministically starts queued (A is parked at its first safe point
        // until the pause is queued).
        wait_first_safe_point(&hold_dir, &job_a, &root);
        let pause_a = rpc_call(
            &mut stdin,
            &mut stdout,
            json!({
                "jsonrpc": "2.0", "id": id_counter, "method": "tools/call",
                "params": {"name": "control_job", "arguments": {"job_id": id_a, "action": "pause", "reason": "hold A for handoff"}}
            }),
        );
        id_counter += 1;
        assert_eq!(pause_a["result"]["isError"], json!(false), "{pause_a}");
        let p_deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < p_deadline {
            if steer::read_audit(&out_a).iter().any(|e| {
                e["outcome"].as_str() == Some("applied")
                    && e["action"]["kind"].as_str() == Some("pause")
            }) {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }

        let job_b = plan_and_start(
            &mut stdin,
            &mut stdout,
            id_counter,
            &format!("handoff-b-{trial}"),
            &toml_b,
            &[&id_a],
        );
        id_counter += 10;
        let id_b = job_b["job_id"].as_str().unwrap().to_string();
        let pid_b = job_b["pid"].as_u64().unwrap() as u32;
        let run_b = root.join(job_b["run_dir"].as_str().unwrap());
        let out_b = root.join(job_b["output_dir"].as_str().unwrap());

        assert_eq!(
            poll_job_status(&mut stdin, &mut stdout, &id_b)["job"]["status"],
            "queued",
            "trial {trial}: B must start queued\n{}",
            dump_workspace_diagnostics(&root)
        );

        // Resume A and fire cancel(B) right across the A-completion / B-handoff boundary.
        let resume_a = rpc_call(
            &mut stdin,
            &mut stdout,
            json!({
                "jsonrpc": "2.0", "id": id_counter, "method": "tools/call",
                "params": {"name": "control_job", "arguments": {"job_id": id_a, "action": "resume", "reason": "trigger handoff"}}
            }),
        );
        id_counter += 1;
        assert_eq!(resume_a["result"]["isError"], json!(false), "{resume_a}");

        let a_deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < a_deadline {
            let st_a = poll_job_status(&mut stdin, &mut stdout, &id_a);
            if st_a["job"]["status"] == "completed" {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        if offset_ms > 0 {
            thread::sleep(Duration::from_millis(offset_ms));
        }

        let cancel_b = rpc_call(
            &mut stdin,
            &mut stdout,
            json!({
                "jsonrpc": "2.0", "id": id_counter, "method": "tools/call",
                "params": {"name": "control_job", "arguments": {"job_id": id_b, "action": "cancel", "reason": format!("handoff cancel trial {trial}")}}
            }),
        );
        id_counter += 1;

        // Wait for B to reach terminal status and for both worker and any solver child to exit.
        let b_deadline = Instant::now() + Duration::from_secs(60);
        let mut final_b = Value::Null;
        while Instant::now() < b_deadline {
            let st_b = poll_job_status(&mut stdin, &mut stdout, &id_b);
            let s = st_b["job"]["status"].as_str().unwrap_or("");
            if matches!(s, "cancelled" | "completed" | "not_converged" | "failed") {
                final_b = st_b;
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }

        // Wait briefly for worker + solver processes to finish exiting.
        let exit_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < exit_deadline {
            let ws_b: Option<workspace::WorkerState> = fs::read(run_b.join("worker-state.json"))
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok());
            let solver_alive = ws_b
                .as_ref()
                .and_then(|w| w.solver_pid)
                .is_some_and(dft_cli::progress::pid_alive)
                || dft_cli::progress::read_lock(&out_b).is_some_and(|l| {
                    matches!(
                        dft_cli::progress::liveness(&l),
                        dft_cli::progress::Liveness::Alive
                    )
                });
            if !dft_cli::progress::pid_alive(pid_b) && !solver_alive {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }

        let ws_b: Option<workspace::WorkerState> = fs::read(run_b.join("worker-state.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        assert!(
            !dft_cli::progress::pid_alive(pid_b),
            "trial {trial}: B worker pid {pid_b} still alive\n{}",
            dump_workspace_diagnostics(&root)
        );
        if let Some(spid) = ws_b.as_ref().and_then(|w| w.solver_pid) {
            assert!(
                !dft_cli::progress::pid_alive(spid),
                "trial {trial}: B solver pid {spid} still alive (orphan solver!)\n{}",
                dump_workspace_diagnostics(&root)
            );
        }
        assert!(
            !dft_cli::progress::read_lock(&out_b).is_some_and(|l| {
                matches!(
                    dft_cli::progress::liveness(&l),
                    dft_cli::progress::Liveness::Alive
                )
            }),
            "trial {trial}: B baandi.lock still alive (orphan solver!)\n{}",
            dump_workspace_diagnostics(&root)
        );

        let b_status = final_b["job"]["status"].as_str().unwrap_or("");
        let has_applied_cancel = steer::read_audit(&out_b).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("cancel")
        });
        match b_status {
            "cancelled" => {
                assert!(
                    !out_b.join("results.json").exists(),
                    "trial {trial}: cancelled job must not write results.json\n{}",
                    dump_workspace_diagnostics(&root)
                );
                assert!(
                    has_applied_cancel,
                    "trial {trial}: cancelled job must record applied cancel audit\n{}",
                    dump_workspace_diagnostics(&root)
                );
            }
            "completed" => {
                assert!(
                    !has_applied_cancel,
                    "trial {trial}: completed job must NEVER have an 'applied' cancel audit entry!\n{}",
                    dump_workspace_diagnostics(&root)
                );
                if cancel_b["result"]["isError"] == json!(false) {
                    let body: Value = serde_json::from_str(
                        cancel_b["result"]["content"][0]["text"].as_str().unwrap(),
                    )
                    .unwrap();
                    assert_ne!(
                        body["status"], "cancelled",
                        "trial {trial}: cancel must not claim immediate cancelled when job completed: {body}"
                    );
                }
            }
            other => {
                panic!(
                    "trial {trial}: unexpected terminal status {other:?} for B: {final_b}\n{}",
                    dump_workspace_diagnostics(&root)
                );
            }
        }
    }

    // Explicit active-solver handoff check: let B genuinely transition queued -> running with a live solver,
    // then cancel B and verify the real solver child exits as `cancelled` with zero orphans.
    let fast_a = plan_and_start(
        &mut stdin,
        &mut stdout,
        id_counter,
        "handoff-fast-a",
        &synthetic_scf_toml(&upf),
        &[],
    );
    id_counter += 10;
    // A receives no control: let it run to completion.
    release_first_safe_point(&hold_dir, &fast_a);
    let id_fast_a = fast_a["job_id"].as_str().unwrap().to_string();
    let upf_escaped = upf.display().to_string().replace('\\', "\\\\");
    let slow_toml_b = format!(
        r#"[task]
type = "scf"

[system]
name = "si-slow-handoff"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "Si"
fractional = [0.13, 0.21, 0.32]

[pseudopotentials]
Si = "{upf_escaped}"

[basis]
ecutwfc_ry = 30.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 80
mixing_beta = 0.02
mixing_history = 1
threads = 1
"#
    );
    let slow_b = plan_and_start(
        &mut stdin,
        &mut stdout,
        id_counter,
        "handoff-live-b",
        &slow_toml_b,
        &[&id_fast_a],
    );
    id_counter += 10;
    let id_slow_b = slow_b["job_id"].as_str().unwrap().to_string();
    let pid_slow_b = slow_b["pid"].as_u64().unwrap() as u32;
    let run_slow_b = root.join(slow_b["run_dir"].as_str().unwrap());
    let out_slow_b = root.join(slow_b["output_dir"].as_str().unwrap());

    // Wait until B transitions to `running` and has a live solver (solver_pid or baandi.lock).
    let run_deadline = Instant::now() + Duration::from_secs(30);
    let mut observed_solver_pid: Option<u32> = None;
    while Instant::now() < run_deadline {
        let ws_b: Option<workspace::WorkerState> = fs::read(run_slow_b.join("worker-state.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        if let Some(spid) = ws_b.as_ref().and_then(|w| w.solver_pid) {
            observed_solver_pid = Some(spid);
            break;
        }
        if let Some(lock) = dft_cli::progress::read_lock(&out_slow_b) {
            observed_solver_pid = Some(lock.pid);
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        observed_solver_pid.is_some(),
        "expected B to transition from queued to running with a live solver\n{}",
        dump_workspace_diagnostics(&root)
    );
    // B's solver is parked at its first safe point until the cancel is queued.
    wait_first_safe_point(&hold_dir, &slow_b, &root);

    let cancel_live = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": id_counter, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_slow_b, "action": "cancel", "reason": "cancel active solver after handoff"}}
        }),
    );
    assert_eq!(
        cancel_live["result"]["isError"],
        json!(false),
        "{cancel_live}"
    );

    let live_deadline = Instant::now() + Duration::from_secs(60);
    let mut final_live = Value::Null;
    while Instant::now() < live_deadline {
        let st = poll_job_status(&mut stdin, &mut stdout, &id_slow_b);
        let s = st["job"]["status"].as_str().unwrap_or("");
        if matches!(s, "cancelled" | "completed" | "not_converged" | "failed") {
            final_live = st;
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }
    assert_eq!(
        final_live["job"]["status"],
        "cancelled",
        "expected B to cancel cleanly after queued->running handoff: {final_live}\n{}",
        dump_workspace_diagnostics(&root)
    );
    let exit_deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < exit_deadline
        && (dft_cli::progress::pid_alive(pid_slow_b)
            || observed_solver_pid.is_some_and(dft_cli::progress::pid_alive))
    {
        thread::sleep(Duration::from_millis(30));
    }
    assert!(!dft_cli::progress::pid_alive(pid_slow_b));
    assert!(!observed_solver_pid.is_some_and(dft_cli::progress::pid_alive));
    assert!(!out_slow_b.join("results.json").exists());
    assert!(steer::read_audit(&out_slow_b).iter().any(|e| {
        e["outcome"].as_str() == Some("applied") && e["action"]["kind"].as_str() == Some("cancel")
    }));

    drop(stdin);
    let _ = child.wait();
}

/// Regression 7 (host readiness / overload guard):
/// MCP exposes `check_host_health` (and embeds `host_health` in `inspect_workspace` and `plan_job`)
/// and refuses `start_job` when the host is overloaded unless `force=true` is explicitly passed.
#[test]
fn regression_host_health_check_and_overloaded_block() {
    let root = WorkspaceGuard::new("reg-host-health");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();
    let toml = synthetic_scf_toml(&upf);

    // 1. Normal host health probe via check_host_health & inspect_workspace.
    let (mut child1, mut stdin1, mut stdout1) = spawn_stdio_mcp(&root);
    let hc = rpc_call(
        &mut stdin1,
        &mut stdout1,
        json!({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "check_host_health", "arguments": {"requested_cores": 1, "estimated_min_ram_mib": 16}}
        }),
    );
    assert_eq!(hc["result"]["isError"], json!(false), "{hc}");
    let hc_json: Value =
        serde_json::from_str(hc["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        hc_json["metrics"]["cpu_cores"].as_u64().unwrap_or(0) >= 1,
        "{hc_json}"
    );
    assert!(
        matches!(
            hc_json["status"].as_str(),
            Some("healthy" | "degraded" | "overloaded")
        ),
        "{hc_json}"
    );

    let insp = rpc_call(
        &mut stdin1,
        &mut stdout1,
        json!({
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "inspect_workspace", "arguments": {}}
        }),
    );
    assert_eq!(insp["result"]["isError"], json!(false), "{insp}");
    let insp_json: Value =
        serde_json::from_str(insp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        insp_json["host_health"]["metrics"]["cpu_cores"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "{insp_json}"
    );

    drop(stdin1);
    let _ = child1.wait();

    // 2. Simulated low-RAM overload via BAANDI_MIN_FREE_RAM_MIB=999999999:
    //    plan_job warns (`can_launch=false`), start_job blocks without force, and start_job(force=true) runs.
    let (mut child2, mut stdin2, mut stdout2) =
        spawn_stdio_mcp_with_env(&root, &[("BAANDI_MIN_FREE_RAM_MIB", "999999999")]);

    let hc_over = rpc_call(
        &mut stdin2,
        &mut stdout2,
        json!({
            "jsonrpc": "2.0", "id": 20, "method": "tools/call",
            "params": {"name": "check_host_health", "arguments": {}}
        }),
    );
    assert_eq!(hc_over["result"]["isError"], json!(false), "{hc_over}");
    let hc_over_json: Value =
        serde_json::from_str(hc_over["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(hc_over_json["status"], "overloaded", "{hc_over_json}");
    assert_eq!(hc_over_json["can_launch"], json!(false), "{hc_over_json}");
    assert!(
        !hc_over_json["blockers"].as_array().unwrap().is_empty(),
        "{hc_over_json}"
    );

    let plan = rpc_call(
        &mut stdin2,
        &mut stdout2,
        json!({
            "jsonrpc": "2.0", "id": 21, "method": "tools/call",
            "params": {
                "name": "plan_job",
                "arguments": {"name": "health-guard-test", "input_toml": toml, "include_preview": false}
            }
        }),
    );
    assert_eq!(plan["result"]["isError"], json!(false), "{plan}");
    let plan_json: Value =
        serde_json::from_str(plan["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(plan_json["valid"], json!(true), "{plan_json}");
    assert_eq!(
        plan_json["host_health"]["status"], "overloaded",
        "{plan_json}"
    );
    assert_eq!(
        plan_json["host_health"]["can_launch"],
        json!(false),
        "{plan_json}"
    );
    assert!(
        plan_json["resources"]["estimated_min_ram_mib"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "{plan_json}"
    );
    let plan_id = plan_json["plan_id"].as_str().unwrap().to_string();

    // start_job without force MUST refuse to launch and create no run directory.
    let blocked = rpc_call(
        &mut stdin2,
        &mut stdout2,
        json!({
            "jsonrpc": "2.0", "id": 22, "method": "tools/call",
            "params": {"name": "start_job", "arguments": {"plan_id": plan_id}}
        }),
    );
    assert_eq!(blocked["result"]["isError"], json!(true), "{blocked}");
    let err_text = blocked["result"]["content"][0]["text"].as_str().unwrap();
    assert!(err_text.contains("overloaded"), "{err_text}");
    assert!(
        !root.join("runs").exists(),
        "blocked launch must not materialize runs/"
    );

    // Explicit force=true overrides the health guard and completes the job.
    let forced = rpc_call(
        &mut stdin2,
        &mut stdout2,
        json!({
            "jsonrpc": "2.0", "id": 23, "method": "tools/call",
            "params": {"name": "start_job", "arguments": {"plan_id": plan_id, "force": true}}
        }),
    );
    assert_eq!(forced["result"]["isError"], json!(false), "{forced}");
    let forced_json: Value =
        serde_json::from_str(forced["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let job_id = forced_json["job_id"].as_str().unwrap().to_string();

    let deadline = Instant::now() + Duration::from_secs(60);
    let mut final_st = Value::Null;
    while Instant::now() < deadline {
        let st = poll_job_status(&mut stdin2, &mut stdout2, &job_id);
        let s = st["job"]["status"].as_str().unwrap_or("");
        if matches!(s, "completed" | "not_converged" | "failed" | "cancelled") {
            final_st = st;
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }
    assert_eq!(
        final_st["job"]["status"],
        "completed",
        "{final_st}\n{}",
        dump_workspace_diagnostics(&root)
    );

    drop(stdin2);
    let _ = child2.wait();
}

/// Regression 8 (PR #149 review item 1 — queued launch host readiness recheck):
/// A job queued on a healthy host that becomes overloaded while waiting on dependencies
/// must block at dependency release without spawning the solver, while a job submitted
/// with an explicit `force=true` override is authorized to proceed.
#[test]
fn regression_pr149_queued_job_rechecks_host_health_at_dependency_release() {
    let root = WorkspaceGuard::new("reg-queued-overload");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout, hold_dir) = spawn_stdio_mcp_held(&root);
    let toml_a = multi_map_si_toml(&upf, "mixing_beta = 0.05\n");
    let toml_bc = synthetic_scf_toml(&upf);

    // 1. Host is healthy at submission: start A and pause A deterministically (A is parked at
    // its first safe point until the pause is queued).
    let job_a = plan_and_start(&mut stdin, &mut stdout, 10, "health-dep-a", &toml_a, &[]);
    let id_a = job_a["job_id"].as_str().unwrap().to_string();
    let out_a = root.join(job_a["output_dir"].as_str().unwrap());
    wait_first_safe_point(&hold_dir, &job_a, &root);

    let pause_a = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 15, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_a, "action": "pause", "reason": "hold A while host becomes overloaded"}}
        }),
    );
    assert_eq!(pause_a["result"]["isError"], json!(false), "{pause_a}");
    let p_deadline = Instant::now() + Duration::from_secs(30);
    let mut paused_a = false;
    while Instant::now() < p_deadline {
        if steer::read_audit(&out_a).iter().any(|e| {
            e["outcome"].as_str() == Some("applied")
                && e["action"]["kind"].as_str() == Some("pause")
        }) {
            paused_a = true;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(paused_a, "expected pause to apply to A before queueing B/C");

    // 2. Submit queued B (no override) and queued C (explicit force=true override) while host is healthy.
    let job_b = plan_and_start(
        &mut stdin,
        &mut stdout,
        20,
        "queued-normal-b",
        &toml_bc,
        &[&id_a],
    );
    let id_b = job_b["job_id"].as_str().unwrap().to_string();
    let pid_b = job_b["pid"].as_u64().unwrap() as u32;
    let out_b = root.join(job_b["output_dir"].as_str().unwrap());

    let plan_c = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 30, "method": "tools/call",
            "params": {
                "name": "plan_job",
                "arguments": {
                    "name": "queued-forced-c",
                    "input_toml": toml_bc,
                    "depends_on": [id_a],
                    "include_preview": false
                }
            }
        }),
    );
    assert_eq!(plan_c["result"]["isError"], json!(false), "{plan_c}");
    let plan_c_json: Value =
        serde_json::from_str(plan_c["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let plan_c_id = plan_c_json["plan_id"].as_str().unwrap().to_string();
    let start_c = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 31, "method": "tools/call",
            "params": {"name": "start_job", "arguments": {"plan_id": plan_c_id, "force": true}}
        }),
    );
    assert_eq!(start_c["result"]["isError"], json!(false), "{start_c}");
    let job_c: Value =
        serde_json::from_str(start_c["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let id_c = job_c["job_id"].as_str().unwrap().to_string();
    let out_c = root.join(job_c["output_dir"].as_str().unwrap());
    // C receives no control: let it run to completion once it launches.
    release_first_safe_point(&hold_dir, &job_c);

    assert_eq!(
        poll_job_status(&mut stdin, &mut stdout, &id_b)["job"]["status"],
        "queued"
    );
    assert_eq!(
        poll_job_status(&mut stdin, &mut stdout, &id_c)["job"]["status"],
        "queued"
    );

    // 3. Host becomes overloaded while B and C are waiting on A (atomic live workspace health policy).
    workspace::atomic_write(
        &root.join(".baandi/health-policy.json"),
        br#"{"min_free_ram_mib": 999999999}"#,
    )
    .unwrap();
    let hc_check = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 35, "method": "tools/call",
            "params": {"name": "check_host_health", "arguments": {}}
        }),
    );
    assert_eq!(hc_check["result"]["isError"], json!(false), "{hc_check}");
    let hc_json: Value =
        serde_json::from_str(hc_check["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(hc_json["status"], "overloaded", "{hc_json}");

    // 4. Resume A and wait for A, B, and C to settle.
    let resume_a = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 40, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_a, "action": "resume", "reason": "release queued jobs under overload"}}
        }),
    );
    assert_eq!(resume_a["result"]["isError"], json!(false), "{resume_a}");

    let deadline = Instant::now() + Duration::from_secs(60);
    let mut final_b = Value::Null;
    let mut final_c = Value::Null;
    while Instant::now() < deadline {
        let st_b = poll_job_status(&mut stdin, &mut stdout, &id_b);
        let st_c = poll_job_status(&mut stdin, &mut stdout, &id_c);
        let sb = st_b["job"]["status"].as_str().unwrap_or("");
        let sc = st_c["job"]["status"].as_str().unwrap_or("");
        let b_done = matches!(sb, "blocked" | "completed" | "failed" | "cancelled");
        let c_done = matches!(sc, "blocked" | "completed" | "failed" | "cancelled");
        if b_done && c_done {
            final_b = st_b;
            final_c = st_c;
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }

    assert_eq!(
        final_b["job"]["status"],
        "blocked",
        "queued B without override must block on overloaded host at launch: {final_b}\n{}",
        dump_workspace_diagnostics(&root)
    );
    assert!(
        final_b["job"]["detail"]
            .as_str()
            .unwrap_or("")
            .contains("overloaded"),
        "B blocked detail must explain host overload: {final_b}"
    );
    assert!(
        !out_b.join("results.json").exists() && !out_b.join(dft_cli::progress::FILE).exists(),
        "blocked B must never have spawned the solver\n{}",
        dump_workspace_diagnostics(&root)
    );
    let exit_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < exit_deadline && dft_cli::progress::pid_alive(pid_b) {
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        !dft_cli::progress::pid_alive(pid_b),
        "blocked B worker pid {pid_b} must exit and release its slot"
    );

    // Authorized override C must have launched and completed cleanly.
    assert_eq!(
        final_c["job"]["status"],
        "completed",
        "queued C with force=true override should complete: {final_c}\n{}",
        dump_workspace_diagnostics(&root)
    );
    assert!(out_c.join("results.json").is_file());

    drop(stdin);
    let _ = child.wait();
}

/// Regression 9 (PR #149 review item 2 — deterministic mutually exclusive handoff):
/// Uses synchronized barriers (`BAANDI_TEST_HANDOFF_DIR`) around `<run_dir>/launch.claim`
/// (`O_CREAT | O_EXCL`) to deterministically exercise both sides of the `queued -> running`
/// boundary without relying on sleep timing offsets:
/// - Case A: Cancel wins `launch.claim` right before worker claims launch -> worker never spawns
///   a solver and exits cooperatively as `cancelled` with `applied` audit.
/// - Case B: Worker wins `launch.claim` right before `worker-state.json` flips to `running` ->
///   canceller does NOT kill worker and does NOT write premature `applied` audit; solver starts,
///   consumes `Cancel` from `steer.jsonl`, and exits cleanly as `cancelled` with zero orphans.
/// - Case C: Worker wins `launch.claim` on a non-steerable `strict_oracle` job -> canceller
///   rejects immediately, worker completes normally, and `applied` is never recorded.
#[test]
fn regression_pr149_deterministic_exclusive_handoff_cancel() {
    let root = WorkspaceGuard::new("reg-det-handoff");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();
    let barrier_dir = root.join(".baandi/test-barriers");
    fs::create_dir_all(&barrier_dir).unwrap();
    let barrier_env = barrier_dir.display().to_string();

    let wait_ready = |job_id: &str, stage: &str| {
        let p = barrier_dir.join(format!("{job_id}.{stage}.ready"));
        let dl = Instant::now() + Duration::from_secs(20);
        while Instant::now() < dl {
            if p.exists() {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        panic!(
            "timed out waiting for barrier {job_id}.{stage}.ready\n{}",
            dump_workspace_diagnostics(&root)
        );
    };
    let release = |job_id: &str, stage: &str| {
        let p = barrier_dir.join(format!("{job_id}.{stage}.go"));
        fs::write(&p, b"go\n").unwrap();
    };

    let (mut child, mut stdin, mut stdout) =
        spawn_stdio_mcp_with_env(&root, &[("BAANDI_TEST_HANDOFF_DIR", &barrier_env)]);

    let fast_toml = synthetic_scf_toml(&upf);
    let upf_escaped = upf.display().to_string().replace('\\', "\\\\");
    let slow_toml = format!(
        r#"[task]
type = "scf"

[system]
name = "si-det-slow"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]

[[system.atoms]]
species = "Si"
fractional = [0.13, 0.21, 0.32]

[pseudopotentials]
Si = "{upf_escaped}"

[basis]
ecutwfc_ry = 30.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[scf]
max_iterations = 80
mixing_beta = 0.02
mixing_history = 1
threads = 1
"#
    );

    // --- Case A: Canceller wins atomic `launch.claim` right at `before_claim` ---
    let a1 = plan_and_start(&mut stdin, &mut stdout, 10, "det-a1", &fast_toml, &[]);
    let id_a1 = a1["job_id"].as_str().unwrap().to_string();
    let b1 = plan_and_start(&mut stdin, &mut stdout, 20, "det-b1", &slow_toml, &[&id_a1]);
    let id_b1 = b1["job_id"].as_str().unwrap().to_string();
    let pid_b1 = b1["pid"].as_u64().unwrap() as u32;
    let run_b1 = root.join(b1["run_dir"].as_str().unwrap());
    let out_b1 = root.join(b1["output_dir"].as_str().unwrap());

    // Let A1 complete; hold B1 deterministically right BEFORE `try_claim_launch_gate`.
    release(&id_a1, "before_claim");
    release(&id_a1, "after_claim");
    wait_ready(&id_b1, "before_claim");

    // Release B1's `before_claim` gate ONLY AFTER `launch.claim` is created by `control_job(cancel)`.
    let claim_path_b1 = run_b1.join(workspace::LAUNCH_CLAIM_FILE);
    let go_path_b1 = barrier_dir.join(format!("{id_b1}.before_claim.go"));
    let releaser = thread::spawn(move || {
        let dl = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dl && !claim_path_b1.exists() {
            thread::sleep(Duration::from_millis(5));
        }
        let _ = fs::write(&go_path_b1, b"go\n");
    });

    let cancel_b1 = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 30, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_b1, "action": "cancel", "reason": "case A cancel wins claim"}}
        }),
    );
    releaser.join().unwrap();
    assert_eq!(cancel_b1["result"]["isError"], json!(false), "{cancel_b1}");

    let claim_b1 = workspace::read_launch_claim(&run_b1).expect("launch.claim must exist");
    assert_eq!(claim_b1.winner, "cancel");
    assert!(!dft_cli::progress::pid_alive(pid_b1));
    assert!(
        !out_b1.join(dft_cli::progress::FILE).exists() && !out_b1.join("results.json").exists(),
        "Case A: B1 must NEVER spawn the solver when cancel won launch.claim\n{}",
        dump_workspace_diagnostics(&root)
    );
    assert_eq!(
        poll_job_status(&mut stdin, &mut stdout, &id_b1)["job"]["status"],
        "cancelled"
    );
    assert!(steer::read_audit(&out_b1).iter().any(|e| {
        e["outcome"].as_str() == Some("applied") && e["action"]["kind"].as_str() == Some("cancel")
    }));

    // --- Case B: Worker wins `launch.claim` right at `after_claim` (before `running` & spawn) ---
    let a2 = plan_and_start(&mut stdin, &mut stdout, 40, "det-a2", &fast_toml, &[]);
    let id_a2 = a2["job_id"].as_str().unwrap().to_string();
    let b2 = plan_and_start(&mut stdin, &mut stdout, 50, "det-b2", &slow_toml, &[&id_a2]);
    let id_b2 = b2["job_id"].as_str().unwrap().to_string();
    let pid_b2 = b2["pid"].as_u64().unwrap() as u32;
    let run_b2 = root.join(b2["run_dir"].as_str().unwrap());
    let out_b2 = root.join(b2["output_dir"].as_str().unwrap());

    release(&id_a2, "before_claim");
    release(&id_a2, "after_claim");
    release(&id_b2, "before_claim");
    // Hold B2 right AFTER winning `launch.claim`, while worker-state.json is still `queued` and no solver exists!
    wait_ready(&id_b2, "after_claim");

    let claim_b2 = workspace::read_launch_claim(&run_b2).expect("B2 launch.claim must exist");
    assert_eq!(claim_b2.winner, "launch");

    let cancel_b2 = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 60, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_b2, "action": "cancel", "reason": "case B launch won claim"}}
        }),
    );
    assert_eq!(cancel_b2["result"]["isError"], json!(false), "{cancel_b2}");
    let cancel_b2_json: Value =
        serde_json::from_str(cancel_b2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        cancel_b2_json["status"], "cancel_queued_for_safe_point",
        "{cancel_b2_json}"
    );
    // CRITICAL INVARIANT: Before releasing B2 to spawn its solver, B2 worker MUST still be alive
    // and control-audit.jsonl MUST NOT have recorded `applied` prematurely!
    assert!(
        dft_cli::progress::pid_alive(pid_b2),
        "Case B: canceller must NOT kill worker after worker won launch.claim"
    );
    assert!(
        steer::read_audit(&out_b2).is_empty(),
        "Case B: 'applied' must NEVER be recorded before solver actually cancels: {:?}",
        steer::read_audit(&out_b2)
    );

    // Release B2 -> solver spawns, consumes `Cancel` from steer.jsonl, exits cleanly with zero orphans.
    release(&id_b2, "after_claim");
    let dl_b2 = Instant::now() + Duration::from_secs(60);
    let mut final_b2 = Value::Null;
    while Instant::now() < dl_b2 {
        let st = poll_job_status(&mut stdin, &mut stdout, &id_b2);
        let s = st["job"]["status"].as_str().unwrap_or("");
        if matches!(s, "cancelled" | "completed" | "not_converged" | "failed") {
            final_b2 = st;
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }
    assert_eq!(
        final_b2["job"]["status"],
        "cancelled",
        "Case B: solver must cancel cleanly at safe point: {final_b2}\n{}",
        dump_workspace_diagnostics(&root)
    );
    let ex_b2 = Instant::now() + Duration::from_secs(10);
    while Instant::now() < ex_b2 && dft_cli::progress::pid_alive(pid_b2) {
        thread::sleep(Duration::from_millis(25));
    }
    let ws_b2: Option<workspace::WorkerState> = fs::read(run_b2.join("worker-state.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    assert!(!dft_cli::progress::pid_alive(pid_b2));
    assert!(
        !ws_b2
            .as_ref()
            .and_then(|w| w.solver_pid)
            .is_some_and(dft_cli::progress::pid_alive)
    );
    assert!(!dft_cli::progress::read_lock(&out_b2).is_some_and(|l| {
        matches!(
            dft_cli::progress::liveness(&l),
            dft_cli::progress::Liveness::Alive
        )
    }));
    assert!(!out_b2.join("results.json").exists());
    assert!(steer::read_audit(&out_b2).iter().any(|e| {
        e["outcome"].as_str() == Some("applied") && e["action"]["kind"].as_str() == Some("cancel")
    }));

    // --- Case C: Worker wins `launch.claim` on non-steerable strict_oracle -> cancel rejects, no `applied` ---
    let strict_toml = format!("{fast_toml}\n[performance]\nreference_strict = true\n");
    let a3 = plan_and_start(&mut stdin, &mut stdout, 70, "det-a3", &fast_toml, &[]);
    let id_a3 = a3["job_id"].as_str().unwrap().to_string();
    let b3 = plan_and_start(
        &mut stdin,
        &mut stdout,
        80,
        "det-b3-strict",
        &strict_toml,
        &[&id_a3],
    );
    let id_b3 = b3["job_id"].as_str().unwrap().to_string();
    let out_b3 = root.join(b3["output_dir"].as_str().unwrap());

    release(&id_a3, "before_claim");
    release(&id_a3, "after_claim");
    release(&id_b3, "before_claim");
    wait_ready(&id_b3, "after_claim");

    let cancel_b3 = rpc_call(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0", "id": 90, "method": "tools/call",
            "params": {"name": "control_job", "arguments": {"job_id": id_b3, "action": "cancel", "reason": "case C strict oracle after launch claim"}}
        }),
    );
    assert_eq!(
        cancel_b3["result"]["isError"],
        json!(true),
        "Case C: strict_oracle after launch claim must reject cancel: {cancel_b3}"
    );
    release(&id_b3, "after_claim");

    let dl_b3 = Instant::now() + Duration::from_secs(60);
    let mut final_b3 = Value::Null;
    while Instant::now() < dl_b3 {
        let st = poll_job_status(&mut stdin, &mut stdout, &id_b3);
        let s = st["job"]["status"].as_str().unwrap_or("");
        if matches!(s, "cancelled" | "completed" | "not_converged" | "failed") {
            final_b3 = st;
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }
    assert_eq!(
        final_b3["job"]["status"],
        "completed",
        "Case C: strict_oracle job must complete cleanly: {final_b3}\n{}",
        dump_workspace_diagnostics(&root)
    );
    assert!(out_b3.join("results.json").is_file());
    assert!(
        steer::read_audit(&out_b3).is_empty(),
        "Case C: 'applied' must NEVER be recorded when cancellation did not take effect: {:?}",
        steer::read_audit(&out_b3)
    );

    drop(stdin);
    let _ = child.wait();
}
