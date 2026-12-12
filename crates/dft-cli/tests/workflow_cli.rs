//! End-to-end tests for shared TOML workflows, `baandi FILE.toml` positional alias,
//! certified SCF artifact sharing/caching, explicit named samples, fail-closed
//! cache corruption & unsupported combination guards, and TOML/CLI plan parity.
#[allow(dead_code)]
mod common;

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static SERIAL: AtomicUsize = AtomicUsize::new(0);

fn atomic_upf(z: f64) -> String {
    let mut pp = common::gaussian_with(z, 1.5, true, 101)
        .replace("SLA PZ", "SLA PW")
        .replace("element=\"Xx\"", "element=\"Si\"");
    let p = dft_upf::parse_upf(&pp).unwrap();
    let array = |f: &dyn Fn(f64) -> f64| {
        p.mesh()
            .r()
            .iter()
            .map(|&r| format!("{:.17e}", f(r)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let rho = array(&|r| {
        4. * z
            * std::f64::consts::PI
            * r
            * r
            * (1. / (2.25 * std::f64::consts::PI)).powf(1.5)
            * (-r * r / 2.25).exp()
    });
    let start = pp.find("<PP_RHOATOM>").unwrap() + "<PP_RHOATOM>".len();
    let end = pp.find("</PP_RHOATOM>").unwrap();
    pp.replace_range(start..end, &rho);
    pp.replace("number_of_wfc=\"0\"", "number_of_wfc=\"2\"")
        .replace(
            "</UPF>",
            &format!(
                "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC></UPF>",
                array(&|r| r * (-0.6 * r * r).exp()),
                array(&|r| r * r * (-0.5 * r * r).exp())
            ),
        )
}

struct Workspace(PathBuf);

impl Workspace {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "baandi-wf-{tag}-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ion.upf"), atomic_upf(2.0)).unwrap();
        Self(dir)
    }

    fn base_toml(&self) -> String {
        "[system]\n\
         name = 'workflow fixture'\n\
         lattice_unit = 'bohr'\n\
         lattice_vectors = [[7.0, 0.0, 0.0], [0.2, 7.0, 0.0], [0.0, 0.1, 7.0]]\n\
         [[system.atoms]]\n\
         species = 'Si'\n\
         fractional = [0.0, 0.0, 0.0]\n\
         [pseudopotentials]\n\
         Si = 'ion.upf'\n\
         [basis]\n\
         ecutwfc_ry = 4.0\n\
         kpoints = [[0.0, 0.0, 0.0]]\n\
         [xc]\n\
         functional = 'lda-pw'\n\
         [scf]\n\
         max_iterations = 150\n\
         [bands]\n\
         nbands = 6\n\
         points_per_segment = 2\n\
         points = [{label = 'Gamma', fractional = [0.0, 0.0, 0.0]}, {label = 'A', fractional = [0.1, 0.0, 0.0]}]\n\
         [dos]\n\
         nbands = 6\n\
         dos_kgrid = [2, 1, 1]\n\
         sigma_ev = 0.2\n\
         spacing_ev = 0.05\n"
            .to_owned()
    }

    fn baandi(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        cmd.current_dir(&self.0)
            .env("BAANDI_BINARY_HASH_CACHE", "off");
        for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            if k != "BAANDI_TEST_TMP" {
                cmd.env_remove(k);
            }
        }
        cmd
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_code(out: &Output, expected: i32, ctx: &str) {
    assert_eq!(
        out.status.code(),
        Some(expected),
        "{ctx}: expected exit {expected}, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .unwrap()
}

fn max_band_diff(a: &Value, b: &Value) -> f64 {
    let ea = a["band_data"]["eigenvalues_ha"][0].as_array().unwrap();
    let eb = b["band_data"]["eigenvalues_ha"][0].as_array().unwrap();
    assert_eq!(ea.len(), eb.len());
    let mut max = 0.0_f64;
    for (ka, kb) in ea.iter().zip(eb) {
        let (ka, kb) = (ka.as_array().unwrap(), kb.as_array().unwrap());
        assert_eq!(ka.len(), kb.len());
        for (va, vb) in ka.iter().zip(kb) {
            max = max.max((va.as_f64().unwrap() - vb.as_f64().unwrap()).abs());
        }
    }
    max
}

/// 1. Positional `baandi FILE.toml` alias, `-i FILE`, bare `input.toml`, legacy
///    `[task] type = "bands"/"dos"`, and fail-closed CLI ambiguity guards.
#[test]
fn positional_toml_alias_legacy_tasks_and_cli_guards() {
    let ws = Workspace::new("alias");
    let base = ws.base_toml();

    // Legacy [task] type = "bands" via positional `baandi legacy_bands.toml` and `baandi -i`
    fs::write(
        ws.0.join("legacy_bands.toml"),
        format!("{base}[task]\ntype = 'bands'\n[output]\ndirectory = 'out_pos_bands'\n"),
    )
    .unwrap();
    let out_pos = ws
        .baandi()
        .args(["legacy_bands.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_pos, 0, "baandi legacy_bands.toml");

    fs::write(
        ws.0.join("legacy_bands_flag.toml"),
        format!("{base}[task]\ntype = 'bands'\n[output]\ndirectory = 'out_flag_bands'\n"),
    )
    .unwrap();
    let out_flag = ws
        .baandi()
        .args(["-i", "legacy_bands_flag.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_flag, 0, "baandi -i legacy_bands_flag.toml");

    let j_pos = read_json(&ws.0.join("out_pos_bands/bands.json"));
    let j_flag = read_json(&ws.0.join("out_flag_bands/bands.json"));
    assert_eq!(j_pos["scf_density_sha256"], j_flag["scf_density_sha256"]);
    assert_eq!(max_band_diff(&j_pos, &j_flag), 0.0);

    // Legacy [task] type = "dos" via no-arg `baandi` (input.toml)
    fs::write(
        ws.0.join("input.toml"),
        format!("{base}[task]\ntype = 'dos'\n[output]\ndirectory = 'out_bare_dos'\n"),
    )
    .unwrap();
    let out_bare = ws.baandi().arg("--no-progress").output().unwrap();
    assert_code(&out_bare, 0, "bare baandi on input.toml (dos)");
    assert!(ws.0.join("out_bare_dos/dos.csv").is_file());

    // Fail-closed CLI guards
    let both = ws
        .baandi()
        .args(["-i", "legacy_bands.toml", "legacy_bands_flag.toml"])
        .output()
        .unwrap();
    assert_code(&both, 1, "both -i and positional");
    assert!(String::from_utf8_lossy(&both.stderr).contains("cannot supply both"));

    let typo = ws.baandi().arg("unknownsubcmd").output().unwrap();
    assert_code(&typo, 1, "unknown non-toml subcommand typo");
    assert!(String::from_utf8_lossy(&typo.stderr).contains("unrecognized subcommand"));

    let missing = ws.baandi().arg("does_not_exist.toml").output().unwrap();
    assert_code(&missing, 1, "missing .toml positional");
    assert!(String::from_utf8_lossy(&missing.stderr).contains("does_not_exist.toml"));
}

/// 2. Workflow SCF -> Bands + DOS: one certified SCF shared by both stages,
///    exact parity with standalone `baandi bands` and `baandi dos`, TOML vs CLI
///    plan/result parity, zero-compute validate/plan-only, and cross-run cache reuse.
#[test]
fn workflow_single_scf_shared_bands_dos_parity_and_cache_reuse() {
    let ws = Workspace::new("shared");
    let base = ws.base_toml();

    let plain_path = ws.0.join("plain.toml");
    fs::write(&plain_path, &base).unwrap();

    let wf_toml = format!(
        "{base}\
         [task]\n\
         type = 'workflow'\n\
         [output]\n\
         directory = 'out_wf_toml'\n\
         [workflow]\n\
         cache = 'reuse'\n\
         [[workflow.stages]]\n\
         id = 'scf'\n\
         kind = 'scf'\n\
         [[workflow.stages]]\n\
         id = 'bands'\n\
         kind = 'bands'\n\
         depends_on = 'scf'\n\
         [[workflow.stages]]\n\
         id = 'dos'\n\
         kind = 'dos'\n\
         depends_on = 'scf'\n"
    );
    let wf_path = ws.0.join("workflow.toml");
    fs::write(&wf_path, &wf_toml).unwrap();

    // Zero-compute `baandi validate workflow.toml --json`
    let val = ws
        .baandi()
        .args(["validate", "workflow.toml", "--json"])
        .output()
        .unwrap();
    assert_code(&val, 0, "baandi validate workflow.toml --json");
    assert!(
        !ws.0.join("out_wf_toml").exists(),
        "validate must not create outputs or run compute"
    );
    let val_json: Value = serde_json::from_slice(&val.stdout).unwrap();
    assert_eq!(val_json["valid"], true);
    let val_plan = &val_json["workflow_plan"];

    // Zero-compute CLI `--stages scf,bands,dos --plan-only --json` on plain.toml
    let cli_plan_out = ws
        .baandi()
        .args([
            "workflow",
            "plain.toml",
            "--stages",
            "scf,bands,dos",
            "--output-dir",
            "out_wf_cli",
            "--plan-only",
            "--json",
        ])
        .output()
        .unwrap();
    assert_code(&cli_plan_out, 0, "baandi workflow --stages --plan-only");
    assert!(!ws.0.join("out_wf_cli").exists());
    let cli_plan: Value = serde_json::from_slice(&cli_plan_out.stdout).unwrap();

    // TOML and CLI produce the EXACT same deterministic plan_id, plan_sha256, and scf_id!
    assert_eq!(val_plan["plan_id"], cli_plan["plan_id"]);
    assert_eq!(val_plan["plan_sha256"], cli_plan["plan_sha256"]);
    assert_eq!(val_plan["unique_scf_ids"], cli_plan["unique_scf_ids"]);
    assert_eq!(val_plan["unique_scf_ids"].as_array().unwrap().len(), 1);
    assert_eq!(val_plan["stages"], cli_plan["stages"]);

    // Run workflow via positional `baandi workflow.toml`
    let run_wf = ws
        .baandi()
        .args(["workflow.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&run_wf, 0, "baandi workflow.toml");
    let wf_res = read_json(&ws.0.join("out_wf_toml/workflow_result.json"));
    assert_eq!(wf_res["converged"], true);
    assert_eq!(wf_res["scf_executions_count"], 1, "SCF must run once");
    assert_eq!(wf_res["scf_reused_in_run_count"], 0);
    assert_eq!(wf_res["scf_reused_from_cache_count"], 0);
    assert_eq!(wf_res["plan_id"], val_plan["plan_id"]);

    // Standalone `baandi bands` and `baandi dos` on plain.toml for exact parity check
    let st_bands = ws
        .baandi()
        .args([
            "bands",
            "plain.toml",
            "--output-dir",
            "out_standalone_bands",
            "--no-progress",
        ])
        .output()
        .unwrap();
    assert_code(&st_bands, 0, "standalone baandi bands");
    let st_dos = ws
        .baandi()
        .args([
            "dos",
            "plain.toml",
            "--output-dir",
            "out_standalone_dos",
            "--no-progress",
        ])
        .output()
        .unwrap();
    assert_code(&st_dos, 0, "standalone baandi dos");

    let wf_bands_json = read_json(&ws.0.join("out_wf_toml/stages/bands/bands.json"));
    let st_bands_json = read_json(&ws.0.join("out_standalone_bands/bands.json"));
    assert_eq!(
        wf_bands_json["scf_density_sha256"],
        st_bands_json["scf_density_sha256"]
    );
    assert_eq!(max_band_diff(&wf_bands_json, &st_bands_json), 0.0);

    let wf_dos_json = read_json(&ws.0.join("out_wf_toml/stages/dos/dos.json"));
    let st_dos_json = read_json(&ws.0.join("out_standalone_dos/dos.json"));
    assert_eq!(
        wf_dos_json["scf_density_sha256"],
        st_dos_json["scf_density_sha256"]
    );
    assert_eq!(max_band_diff(&wf_dos_json, &st_dos_json), 0.0);
    assert_eq!(
        fs::read_to_string(ws.0.join("out_wf_toml/stages/dos/dos.csv")).unwrap(),
        fs::read_to_string(ws.0.join("out_standalone_dos/dos.csv")).unwrap(),
        "workflow DOS CSV must match standalone DOS CSV byte-for-byte"
    );

    // Run via explicit CLI `baandi workflow plain.toml --stages scf,bands,dos` reusing the exact cache dir!
    let run_cli = ws
        .baandi()
        .args([
            "workflow",
            "plain.toml",
            "--stages",
            "scf,bands,dos",
            "--output-dir",
            "out_wf_cli",
            "--cache-dir",
            "out_wf_toml/.workflow-cache",
            "--no-progress",
        ])
        .output()
        .unwrap();
    assert_code(&run_cli, 0, "baandi workflow CLI reusing cache");
    let cli_res = read_json(&ws.0.join("out_wf_cli/workflow_result.json"));
    assert_eq!(cli_res["plan_id"], wf_res["plan_id"]);
    assert_eq!(cli_res["scf_executions_count"], 0, "must reuse cached SCF");
    assert_eq!(cli_res["scf_reused_from_cache_count"], 1);
    assert_eq!(
        fs::read_to_string(ws.0.join("out_wf_cli/stages/dos/dos.csv")).unwrap(),
        fs::read_to_string(ws.0.join("out_wf_toml/stages/dos/dos.csv")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(ws.0.join("out_wf_cli/stages/bands/bands.csv")).unwrap(),
        fs::read_to_string(ws.0.join("out_wf_toml/stages/bands/bands.csv")).unwrap()
    );
}

/// 3. Explicit named samples: shares SCF across post-SCF overrides (dos_sigma_ev),
///    invalidates SCF cache on physics changes (ecutwfc_ry, kgrid, UPF), no implicit
///    Cartesian product, and distinct immutable outputs.
#[test]
fn workflow_named_samples_sharing_invalidation_and_no_cartesian() {
    let ws = Workspace::new("samples");
    let base = ws.base_toml();
    let sweep_toml = format!(
        "{base}\
         [task]\n\
         type = 'workflow'\n\
         [output]\n\
         directory = 'out_sweep'\n\
         [workflow]\n\
         cache = 'reuse'\n\
         [[workflow.stages]]\n\
         id = 'gs'\n\
         kind = 'scf'\n\
         [[workflow.stages]]\n\
         id = 'dos_stage'\n\
         kind = 'dos'\n\
         depends_on = 'gs'\n\
         [[workflow.samples]]\n\
         id = 'sigma_010'\n\
         dos_sigma_ev = 0.10\n\
         [[workflow.samples]]\n\
         id = 'sigma_020'\n\
         dos_sigma_ev = 0.20\n\
         [[workflow.samples]]\n\
         id = 'ecut_4p5'\n\
         ecutwfc_ry = 4.5\n\
         dos_sigma_ev = 0.10\n"
    );
    fs::write(ws.0.join("sweep.toml"), &sweep_toml).unwrap();

    let out = ws
        .baandi()
        .args(["sweep.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out, 0, "baandi sweep.toml");
    let res = read_json(&ws.0.join("out_sweep/workflow_result.json"));
    // Exactly 3 named samples * 2 stages = 6 stage instances (NO Cartesian product!)
    assert_eq!(res["stages"].as_array().unwrap().len(), 6);
    assert_eq!(res["unique_scf_ids"].as_array().unwrap().len(), 2);
    assert_eq!(res["scf_executions_count"], 2);
    assert_eq!(res["scf_reused_in_run_count"], 1);

    let d1 = read_json(
        &ws.0
            .join("out_sweep/samples/sigma_010/stages/dos_stage/dos.json"),
    );
    let d2 = read_json(
        &ws.0
            .join("out_sweep/samples/sigma_020/stages/dos_stage/dos.json"),
    );
    let d3 = read_json(
        &ws.0
            .join("out_sweep/samples/ecut_4p5/stages/dos_stage/dos.json"),
    );
    assert_eq!(d1["scf_density_sha256"], d2["scf_density_sha256"]);
    assert_ne!(
        d1["scf_density_sha256"], d3["scf_density_sha256"],
        "differing ecutwfc_ry must produce a distinct certified SCF state"
    );
    assert_ne!(
        fs::read_to_string(ws.0.join("out_sweep/samples/sigma_010/stages/dos_stage/dos.csv"))
            .unwrap(),
        fs::read_to_string(ws.0.join("out_sweep/samples/sigma_020/stages/dos_stage/dos.csv"))
            .unwrap()
    );

    // Changing kgrid or UPF must produce distinct scf_id in zero-compute plan
    let plan_base: Value = serde_json::from_slice(
        &ws.baandi()
            .args(["workflow", "sweep.toml", "--plan-only", "--json"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let scf_id_orig = plan_base["stages"][0]["scf_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // 1) Differing k-SCF grid
    let kgrid_toml = sweep_toml.replace("kpoints = [[0.0, 0.0, 0.0]]", "kgrid = [2, 1, 1]");
    fs::write(ws.0.join("sweep_kgrid.toml"), &kgrid_toml).unwrap();
    let plan_kgrid: Value = serde_json::from_slice(
        &ws.baandi()
            .args(["workflow", "sweep_kgrid.toml", "--plan-only", "--json"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert_ne!(
        plan_kgrid["stages"][0]["scf_id"].as_str().unwrap(),
        scf_id_orig,
        "differing k-SCF must invalidate scf_id"
    );

    // 2) Differing UPF bytes
    fs::write(
        ws.0.join("ion_alt.upf"),
        atomic_upf(2.0) + "\n<!-- alt -->\n",
    )
    .unwrap();
    let upf_toml = sweep_toml.replace("Si = 'ion.upf'", "Si = 'ion_alt.upf'");
    fs::write(ws.0.join("sweep_upf.toml"), &upf_toml).unwrap();
    let plan_upf: Value = serde_json::from_slice(
        &ws.baandi()
            .args(["workflow", "sweep_upf.toml", "--plan-only", "--json"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert_ne!(
        plan_upf["stages"][0]["scf_id"].as_str().unwrap(),
        scf_id_orig,
        "differing UPF must invalidate scf_id"
    );
}

/// 4. Cache corruption & unsupported combinations fail closed (never silently recompute
///    or claim unsupported spin / active-U / FD / embedding / invalid DAGs).
#[test]
fn workflow_cache_corruption_and_unsupported_combinations_fail_closed() {
    let ws = Workspace::new("guards");
    let base = ws.base_toml();
    let wf_toml = format!(
        "{base}\
         [task]\n\
         type = 'workflow'\n\
         [output]\n\
         directory = 'out_guard'\n\
         [workflow]\n\
         cache = 'reuse'\n\
         [[workflow.stages]]\n\
         id = 'scf'\n\
         kind = 'scf'\n\
         [[workflow.stages]]\n\
         id = 'dos'\n\
         kind = 'dos'\n\
         depends_on = 'scf'\n"
    );
    fs::write(ws.0.join("wf.toml"), &wf_toml).unwrap();

    // Populate clean cache
    let run1 = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&run1, 0, "initial clean workflow run");
    let res1 = read_json(&ws.0.join("out_guard/workflow_result.json"));
    let scf_id = res1["unique_scf_ids"][0].as_str().unwrap().to_owned();
    let cache_entry = ws.0.join("out_guard/.workflow-cache").join(&scf_id);
    let dens_path = cache_entry.join("density.bin");
    let orig_dens = fs::read(&dens_path).unwrap();

    // 4a. Single bit flip in density.bin -> fail closed exit 5
    let mut flipped = orig_dens.clone();
    flipped[0] ^= 0x01;
    fs::write(&dens_path, &flipped).unwrap();
    let bad_hash = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&bad_hash, 5, "corrupted density.bin bit flip");
    assert!(String::from_utf8_lossy(&bad_hash.stderr).contains("SHA-256 mismatch"));

    // 4b. Truncated density.bin -> fail closed exit 5
    fs::write(&dens_path, &orig_dens[..8]).unwrap();
    let bad_len = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&bad_len, 5, "truncated density.bin");
    assert!(String::from_utf8_lossy(&bad_len.stderr).contains("expected"));

    // Restore density.bin and tamper with manifest certified=false
    fs::write(&dens_path, &orig_dens).unwrap();
    let meta_path = cache_entry.join("scf_state.json");
    let meta_orig = fs::read_to_string(&meta_path).unwrap();
    fs::write(
        &meta_path,
        meta_orig.replace("\"certified\": true", "\"certified\": false"),
    )
    .unwrap();
    let bad_cert = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&bad_cert, 5, "uncertified manifest");
    assert!(String::from_utf8_lossy(&bad_cert.stderr).contains("uncertified"));

    // 4c. Unsupported physics & invalid DAG/overrides fail closed in `baandi validate`
    let scf_only_wf = "[system]\n\
         name = 'scf only workflow guard'\n\
         lattice_unit = 'bohr'\n\
         lattice_vectors = [[7.0, 0.0, 0.0], [0.2, 7.0, 0.0], [0.0, 0.1, 7.0]]\n\
         [[system.atoms]]\n\
         species = 'Si'\n\
         fractional = [0.0, 0.0, 0.0]\n\
         [pseudopotentials]\n\
         Si = 'ion.upf'\n\
         [basis]\n\
         ecutwfc_ry = 4.0\n\
         kpoints = [[0.0, 0.0, 0.0]]\n\
         [xc]\n\
         functional = 'lda-pw'\n\
         [scf]\n\
         max_iterations = 150\n\
         [task]\n\
         type = 'workflow'\n\
         [workflow]\n\
         cache = 'reuse'\n\
         [[workflow.stages]]\n\
         id = 'scf'\n\
         kind = 'scf'\n";
    let bad_cases = [
        (
            "spin_with_dos",
            format!("{wf_toml}[spin]\nmode = 'collinear'\nn_up = 1\nn_down = 1\n"),
            "spin.outputs",
        ),
        (
            "spin_scf_only",
            format!("{scf_only_wf}[spin]\nmode = 'collinear'\nn_up = 1\nn_down = 1\n"),
            "collinear spin",
        ),
        (
            "hubbard_scf_only",
            format!(
                "{scf_only_wf}[occupations]\nmode = 'fermi_dirac'\nsmearing_ev = 0.05\n[hubbard]\n[[hubbard.site]]\nspecies = 'Si'\nl = 1\nu_ev = 2.0\n"
            ),
            "[hubbard]",
        ),
        (
            "verify_off",
            wf_toml.replace(
                "max_iterations = 150",
                "max_iterations = 150\nverify = 'off'",
            ),
            "fixed_point",
        ),
        (
            "orphan_workflow_bands",
            wf_toml.replace("type = 'workflow'", "type = 'bands'"),
            "remove [workflow]",
        ),
        (
            "overlapping_cache_dir",
            wf_toml.replace(
                "cache = 'reuse'",
                "cache = 'reuse'\ncache_dir = 'out_guard/./stages/dos'",
            ),
            "disjoint",
        ),
        (
            "fermi_dirac",
            format!("{scf_only_wf}[occupations]\nmode = 'fermi_dirac'\nsmearing_ev = 0.05\n"),
            "Fermi-Dirac",
        ),
        (
            "bad_dep",
            wf_toml.replace("depends_on = 'scf'", "depends_on = 'missing'"),
            "unknown stage",
        ),
        (
            "bad_override_kind",
            format!("{wf_toml}bands_nbands = 8\n"),
            "bands_* overrides",
        ),
        (
            "escape_subdir",
            format!("{wf_toml}output_subdir = '../escape'\n"),
            "must not contain",
        ),
    ];
    for (name, text, needle) in bad_cases {
        let p = ws.0.join(format!("bad_{name}.toml"));
        fs::write(&p, text).unwrap();
        let o = ws
            .baandi()
            .args(["validate", p.to_str().unwrap(), "--json"])
            .output()
            .unwrap();
        assert_code(&o, 1, &format!("validate rejects {name}"));
        let stdout = String::from_utf8_lossy(&o.stdout);
        assert!(
            stdout.contains(needle),
            "bad_{name} missing {needle:?} in stdout:\n{stdout}"
        );
    }

    // 4d. Reject combining --stages with existing [workflow] table
    let conflict = ws
        .baandi()
        .args(["workflow", "wf.toml", "--stages", "scf,dos"])
        .output()
        .unwrap();
    assert_code(&conflict, 1, "--stages with existing [workflow]");
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("cannot combine CLI --stages"));

    // 4e. Reject BAANDI_REFERENCE_STRICT=on fail-closed
    let strict = ws
        .baandi()
        .env("BAANDI_REFERENCE_STRICT", "on")
        .args(["workflow", "wf.toml", "--plan-only"])
        .output()
        .unwrap();
    assert_code(&strict, 1, "workflow rejects strict_oracle");
    assert!(String::from_utf8_lossy(&strict.stderr).contains("reference SCF driver"));

    // 4f. --cache off runs without reading or writing cache_dir
    let cache_off = ws
        .baandi()
        .args([
            "workflow",
            "wf.toml",
            "--output-dir",
            "out_cache_off",
            "--cache",
            "off",
            "--no-progress",
        ])
        .output()
        .unwrap();
    assert_code(&cache_off, 0, "workflow --cache off");
    assert!(
        !ws.0.join("out_cache_off/.workflow-cache").exists(),
        "--cache off must not create cache_dir"
    );
    let off_res = read_json(&ws.0.join("out_cache_off/workflow_result.json"));
    assert_eq!(off_res["scf_executions_count"], 1);
    assert_eq!(off_res["scf_reused_from_cache_count"], 0);

    // 4g. Distinct explicit band k-paths with identical vertex count yield distinct stage_fingerprint & plan_id
    let bands_wf_a = wf_toml.replace("kind = 'dos'", "kind = 'bands'");
    let bands_wf_b = bands_wf_a.replace("[0.1, 0.0, 0.0]", "[0.2, 0.0, 0.0]");
    fs::write(ws.0.join("kpath_a.toml"), &bands_wf_a).unwrap();
    fs::write(ws.0.join("kpath_b.toml"), &bands_wf_b).unwrap();
    let pa: Value = serde_json::from_slice(
        &ws.baandi()
            .args(["workflow", "kpath_a.toml", "--plan-only", "--json"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    let pb: Value = serde_json::from_slice(
        &ws.baandi()
            .args(["workflow", "kpath_b.toml", "--plan-only", "--json"])
            .output()
            .unwrap()
            .stdout,
    )
    .unwrap();
    assert_eq!(pa["stages"][0]["scf_id"], pb["stages"][0]["scf_id"]);
    assert_ne!(
        pa["stages"][1]["stage_fingerprint_sha256"], pb["stages"][1]["stage_fingerprint_sha256"],
        "differing explicit k-paths with same vertex count must not collide"
    );
    assert_ne!(pa["plan_id"], pb["plan_id"]);
}

/// 5. Producer identity enforcement: stamps strict build identity (not semver alone),
///    requires same-build reuse, and fails closed (exit 5) on legacy v1 code_version-only,
///    unknown, or tampered producer manifests (even when producer_fingerprint_sha256 is recomputed).
#[test]
fn workflow_producer_identity_rejects_legacy_unknown_and_tampered_manifests() {
    let ws = Workspace::new("producer");
    let base = ws.base_toml();
    let wf_toml = format!(
        "{base}\
         [task]\n\
         type = 'workflow'\n\
         [output]\n\
         directory = 'out_prod'\n\
         [workflow]\n\
         cache = 'reuse'\n\
         [[workflow.stages]]\n\
         id = 'scf'\n\
         kind = 'scf'\n\
         [[workflow.stages]]\n\
         id = 'dos'\n\
         kind = 'dos'\n\
         depends_on = 'scf'\n"
    );
    fs::write(ws.0.join("wf.toml"), &wf_toml).unwrap();

    // 1. Run clean workflow and inspect stamped producer identity
    let run1 = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&run1, 0, "initial workflow run");

    let exe_bytes = fs::read(env!("CARGO_BIN_EXE_baandi")).unwrap();
    let expected_exe_sha = format!("{:x}", Sha256::digest(&exe_bytes));

    let res1 = read_json(&ws.0.join("out_prod/workflow_result.json"));
    let plan1 = read_json(&ws.0.join("out_prod/workflow_plan.json"));
    let scf_id = res1["unique_scf_ids"][0].as_str().unwrap().to_owned();
    let cache_meta_path =
        ws.0.join("out_prod/.workflow-cache")
            .join(&scf_id)
            .join("scf_state.json");
    let meta1 = read_json(&cache_meta_path);

    assert_eq!(meta1["schema_version"], 2);
    assert_eq!(meta1["kind"], "baandi_workflow_scf_state_v2");
    assert_eq!(meta1["producer"], res1["producer"]);
    assert_eq!(meta1["producer"], plan1["producer"]);
    assert_eq!(
        meta1["producer"]["executable_sha256"].as_str().unwrap(),
        expected_exe_sha
    );
    let commit = meta1["producer"]["git_commit"].as_str().unwrap();
    assert_eq!(commit.len(), 40);
    assert!(
        matches!(
            meta1["producer"]["source_tree_state"].as_str().unwrap(),
            "clean" | "dirty"
        ),
        "cache-eligible build must record clean or dirty git state"
    );

    // 2. Same binary reuses its own cached SCF cleanly
    let run_reuse = ws
        .baandi()
        .args([
            "workflow",
            "wf.toml",
            "--output-dir",
            "out_reuse",
            "--cache-dir",
            "out_prod/.workflow-cache",
            "--no-progress",
        ])
        .output()
        .unwrap();
    assert_code(&run_reuse, 0, "same-build reuse");
    let res_reuse = read_json(&ws.0.join("out_reuse/workflow_result.json"));
    assert_eq!(res_reuse["scf_executions_count"], 0);
    assert_eq!(res_reuse["scf_reused_from_cache_count"], 1);

    let orig_meta_bytes = fs::read(&cache_meta_path).unwrap();

    // Helper: write mutated producer JSON with recomputed producer_fingerprint_sha256
    let write_mutated_producer = |mutate: &dyn Fn(&mut dft_cli::workflow::ProducerIdentity)| {
        let mut m: Value = serde_json::from_slice(&orig_meta_bytes).unwrap();
        let mut prod: dft_cli::workflow::ProducerIdentity =
            serde_json::from_value(m["producer"].clone()).unwrap();
        mutate(&mut prod);
        m["producer"] = serde_json::to_value(&prod).unwrap();
        m["producer_fingerprint_sha256"] = json!(prod.fingerprint_sha256().unwrap());
        fs::write(&cache_meta_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    };

    // 3. Reject legacy v1 code_version-only manifest fail-closed (exit 5)
    let legacy_v1 = json!({
        "schema_version": 1,
        "kind": "baandi_workflow_scf_state_v1",
        "scf_id": meta1["scf_id"],
        "scf_fingerprint_sha256": meta1["scf_fingerprint_sha256"],
        "code_version": env!("CARGO_PKG_VERSION"),
        "grid_dims": meta1["grid_dims"],
        "channels": meta1["channels"],
        "occupied": meta1["occupied"],
        "energy_hartree": meta1["energy_hartree"],
        "iterations": meta1["iterations"],
        "certified": true,
        "scf_path": meta1["scf_path"],
        "density_sha256": meta1["density_sha256"],
        "density_byte_len": meta1["density_byte_len"],
    });
    fs::write(
        &cache_meta_path,
        serde_json::to_vec_pretty(&legacy_v1).unwrap(),
    )
    .unwrap();
    let out_legacy = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_legacy, 5, "legacy v1 code_version-only manifest");
    assert!(String::from_utf8_lossy(&out_legacy.stderr).contains("code_version-only"));

    // 4. Reject tampered producer field without updating producer_fingerprint_sha256
    let mut raw_tamper: Value = serde_json::from_slice(&orig_meta_bytes).unwrap();
    raw_tamper["producer"]["git_commit"] = json!("0".repeat(40));
    fs::write(
        &cache_meta_path,
        serde_json::to_vec_pretty(&raw_tamper).unwrap(),
    )
    .unwrap();
    let out_raw_tamper = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_raw_tamper, 5, "tampered producer without rehash");
    assert!(String::from_utf8_lossy(&out_raw_tamper.stderr).contains("tampered"));

    // 5. Reject tampered executable_sha256 even with recomputed producer_fingerprint_sha256
    write_mutated_producer(&|p| {
        p.executable_sha256 = "f".repeat(64);
    });
    let out_exe = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_exe, 5, "mismatched executable_sha256");
    assert!(String::from_utf8_lossy(&out_exe.stderr).contains("executable_sha256"));

    // 6. Reject flipped clean/dirty state even with recomputed producer_fingerprint_sha256
    write_mutated_producer(&|p| {
        p.source_tree_state = match p.source_tree_state {
            dft_cli::workflow::SourceTreeState::Clean => dft_cli::workflow::SourceTreeState::Dirty,
            _ => dft_cli::workflow::SourceTreeState::Clean,
        };
    });
    let out_state = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_state, 5, "flipped clean/dirty source_tree_state");
    assert!(String::from_utf8_lossy(&out_state.stderr).contains("source_tree_state"));

    // 7. Reject altered feature set even with recomputed producer_fingerprint_sha256
    write_mutated_producer(&|p| {
        if p.features.iter().any(|f| f == "dftd3") {
            p.features.retain(|f| f != "dftd3");
        } else {
            p.features.push("dftd3".to_owned());
            p.features.sort();
        }
    });
    let out_feat = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_feat, 5, "altered features");
    assert!(String::from_utf8_lossy(&out_feat.stderr).contains("features"));

    // 7b. Reject pre-existing manifest declaring unverified external MKL runtime
    write_mutated_producer(&|p| {
        p.backend = "mkl".to_owned();
        if !p.features.iter().any(|f| f == "mkl") {
            p.features.push("mkl".to_owned());
            p.features.sort();
        }
    });
    let out_mkl = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_mkl, 5, "pre-existing MKL runtime manifest");
    assert!(String::from_utf8_lossy(&out_mkl.stderr).contains("unverified external"));

    // 7c. Reject pre-existing manifest declaring unverified external MPI runtime
    write_mutated_producer(&|p| {
        if !p.features.iter().any(|f| f == "mpi") {
            p.features.push("mpi".to_owned());
            p.features.sort();
        }
    });
    let out_mpi = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_mpi, 5, "pre-existing MPI runtime manifest");
    assert!(String::from_utf8_lossy(&out_mpi.stderr).contains("unverified external"));

    // 8. Reject unknown producer provenance even with recomputed producer_fingerprint_sha256
    write_mutated_producer(&|p| {
        p.git_commit = "unknown".to_owned();
        p.source_tree_state = dft_cli::workflow::SourceTreeState::Unknown;
    });
    let out_unk = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_unk, 5, "unknown producer provenance");
    assert!(String::from_utf8_lossy(&out_unk.stderr).contains("invalid/unknown"));

    // 9. Reject extra unknown field inside producer (deny_unknown_fields)
    let mut extra_field: Value = serde_json::from_slice(&orig_meta_bytes).unwrap();
    extra_field["producer"]["spoofed"] = json!(true);
    fs::write(
        &cache_meta_path,
        serde_json::to_vec_pretty(&extra_field).unwrap(),
    )
    .unwrap();
    let out_extra = ws
        .baandi()
        .args(["wf.toml", "--no-progress"])
        .output()
        .unwrap();
    assert_code(&out_extra, 5, "extra unknown field inside producer");

    // 10. Restore original manifest -> same-build reuse succeeds again
    fs::write(&cache_meta_path, &orig_meta_bytes).unwrap();
    let out_ok = ws
        .baandi()
        .args([
            "workflow",
            "wf.toml",
            "--output-dir",
            "out_reuse_restored",
            "--cache-dir",
            "out_prod/.workflow-cache",
            "--no-progress",
        ])
        .output()
        .unwrap();
    assert_code(&out_ok, 0, "restored original manifest same-build reuse");
    let res_ok = read_json(&ws.0.join("out_reuse_restored/workflow_result.json"));
    assert_eq!(res_ok["scf_executions_count"], 0);
    assert_eq!(res_ok["scf_reused_from_cache_count"], 1);
}
