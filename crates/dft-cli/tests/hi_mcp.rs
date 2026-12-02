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
    let root = scratch_dir("e2e");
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
    assert_eq!(status2, "completed");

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
    let _ = fs::remove_dir_all(&root);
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
ecutwfc_ry = 6.0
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

fn spawn_stdio_mcp(
    root: &Path,
) -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
) {
    let mut child = Command::new(baandi_bin())
        .args(["mcp", "--workspace"])
        .arg(root)
        .env("BAANDI_NO_NOTIFY", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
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
    let root = scratch_dir("reg-cancel-ref");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout) = spawn_stdio_mcp(&root);
    let toml = multi_map_si_toml(&upf, "mixing_beta = 0.05\n");
    let started = plan_and_start(&mut stdin, &mut stdout, 10, "cancel-ref", &toml, &[]);
    let job_id = started["job_id"].as_str().unwrap().to_string();
    let worker_pid = started["pid"].as_u64().unwrap() as u32;
    let out_dir = root.join(started["output_dir"].as_str().unwrap());

    // Pause first (or cancel immediately while SCF is running) so cancellation is guaranteed mid-run.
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
    let _ = fs::remove_dir_all(&root);
}

/// Regression 2 (PR #149 review item 2):
/// Non-steerable strict oracle rejects controls immediately (no bogus "Queued for next safe point",
/// no audit entry), terminal jobs reject controls, and `apply_policy_change` rechecks liveness.
#[test]
fn regression_pr149_strict_oracle_terminal_and_stale_plan_rejected() {
    let root = scratch_dir("reg-strict");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout) = spawn_stdio_mcp(&root);

    // 2a. Strict oracle job via `[performance] reference_strict = true`
    let strict_toml = multi_map_si_toml(&upf, "\n[performance]\nreference_strict = true\n");
    let strict_started =
        plan_and_start(&mut stdin, &mut stdout, 30, "strict-run", &strict_toml, &[]);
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
    let _ = fs::remove_dir_all(&root);
}

/// Regression 3 (PR #149 review item 3):
/// In queued dependency chain A -> B -> C, cancelling B while waiting on A persists B as `cancelled`
/// with a cancellation audit entry, transitions C to `blocked` naming B, releases both worker slots,
/// and remains consistent after reconnecting MCP and letting A finish.
#[test]
fn regression_pr149_cancel_queued_dependency_chain_persists_and_blocks_downstream() {
    let root = scratch_dir("reg-dep-chain");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child1, mut stdin1, mut stdout1) = spawn_stdio_mcp(&root);
    let toml_a = multi_map_si_toml(&upf, "mixing_beta = 0.2\n");
    let toml_bc = synthetic_scf_toml(&upf);

    let job_a = plan_and_start(&mut stdin1, &mut stdout1, 10, "chain-a", &toml_a, &[]);
    let id_a = job_a["job_id"].as_str().unwrap().to_string();
    let out_a = root.join(job_a["output_dir"].as_str().unwrap());

    // Pause A so B and C deterministically stay queued waiting on A.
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
    let root = scratch_dir("reg-verify-prov");
    let upf = root.join("Si.upf");
    fs::write(
        &upf,
        common::fixture().replace("element=\"Xx\"", "element=\"Si\""),
    )
    .unwrap();

    let (mut child, mut stdin, mut stdout) = spawn_stdio_mcp(&root);
    let toml = multi_map_si_toml(&upf, "mixing_beta = 0.2\n");
    let started = plan_and_start(&mut stdin, &mut stdout, 10, "verify-off", &toml, &[]);
    let job_id = started["job_id"].as_str().unwrap().to_string();
    let out_dir = root.join(started["output_dir"].as_str().unwrap());

    // Pause deterministically mid-run so verification=false applies before convergence.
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
    let _ = fs::remove_dir_all(&root);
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
