#[allow(dead_code)]
#[path = "../../dft-engine/tests/common/checkpoint.rs"]
mod checkpoint_fixture;
#[allow(dead_code)]
#[path = "common/mod.rs"]
mod cli_common;
#[allow(dead_code)]
#[path = "../../dft-engine/tests/common/mod.rs"]
mod common;
use dft_engine::{
    Functional, LocalMesh as L, RadialEvenRule as R, ScfOptions, ScfProblem, SpeciesPotential,
};
use dft_geometry::{Atom, Cell};
use std::{fs, process::Command};

#[test]
fn config_rejects_unknown_conventions() {
    let dir = std::env::temp_dir().join(format!("p27d-config-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("syn.xml"),
        cli_common::gaussian_with(2., 1., false, 401)
            .replace("SLA PZ", "PBE")
            .replace("element=\"Xx\"", "element=\"He\""),
    )
    .unwrap();
    let base = "[system]\nname='radial'\nlattice_unit='bohr'\nlattice_vectors=[[5.0,0.0,0.0],[0.0,5.0,0.0],[0.0,0.0,5.0]]\n[[system.atoms]]\nspecies='He'\nfractional=[0.0,0.0,0.0]\n[pseudopotentials]\nHe='syn.xml'\n[basis]\necutwfc_ry=3.0\nkpoints=[[0.0,0.0,0.0]]\n[xc]\nfunctional='pbe'\n";
    for (extra, ok) in [
        ("", true),
        (
            "[pseudo]\nlocal_mesh='baandi'\nradial_even_rule='simpson_3_8'",
            true,
        ),
        (
            "[pseudo]\nlocal_mesh='qe_like'\nradial_even_rule='simpson_quadratic_end'",
            true,
        ),
        ("[pseudo]\nlocal_mesh='invalid'", false),
        ("[pseudo]\nradial_even_rule='invalid'", false),
        ("[pseudo]\nunknown='baandi'", false),
    ] {
        fs::write(dir.join("in.toml"), format!("{base}{extra}")).unwrap();
        let r = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&dir)
            .args(["validate", "in.toml"])
            .output()
            .unwrap();
        assert_eq!(
            r.status.success(),
            ok,
            "{extra}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn preflight_and_run_reject_research_pseudo_with_analytic_derivatives_before_scf() {
    let dir = std::env::temp_dir().join(format!("wp2-def-baandi-001-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("syn.xml"),
        cli_common::gaussian_with(2., 1., false, 401)
            .replace("SLA PZ", "PBE")
            .replace("element=\"Xx\"", "element=\"He\""),
    )
    .unwrap();
    let base = "[system]\nname='def-baandi-001'\nlattice_unit='bohr'\n\
lattice_vectors=[[5.0,0.0,0.0],[0.0,5.0,0.0],[0.0,0.0,5.0]]\n\
[[system.atoms]]\nspecies='He'\nfractional=[0.13,0.21,0.32]\n\
[pseudopotentials]\nHe='syn.xml'\n\
[basis]\necutwfc_ry=3.0\nkpoints=[[0.0,0.0,0.0]]\n\
[xc]\nfunctional='pbe'\n";

    // Four required invalid combinations: {local_mesh, radial_even_rule} x {forces, stress},
    // plus qe_like_g0 coverage. Every combination must fail BEFORE SCF starts.
    let invalid_cases = [
        (
            "local_mesh_forces",
            "[pseudo]\nlocal_mesh='qe_like'\n[output]\nforces=true\n",
            "pseudo.local_mesh=qe_like",
            "output.forces",
        ),
        (
            "local_mesh_stress",
            "[pseudo]\nlocal_mesh='qe_like'\n[output]\nstress=true\n",
            "pseudo.local_mesh=qe_like",
            "output.stress",
        ),
        (
            "radial_rule_forces",
            "[pseudo]\nradial_even_rule='simpson_quadratic_end'\n[output]\nforces=true\n",
            "pseudo.radial_even_rule=simpson_quadratic_end",
            "output.forces",
        ),
        (
            "radial_rule_stress",
            "[pseudo]\nradial_even_rule='simpson_quadratic_end'\n[output]\nstress=true\n",
            "pseudo.radial_even_rule=simpson_quadratic_end",
            "output.stress",
        ),
        (
            "local_mesh_g0_forces",
            "[pseudo]\nlocal_mesh='qe_like_g0'\n[output]\nforces=true\n",
            "pseudo.local_mesh=qe_like_g0",
            "output.forces",
        ),
    ];

    for (tag, extra, expected_pseudo, expected_deriv) in invalid_cases {
        let input = dir.join(format!("{tag}.toml"));
        let out_dir = dir.join(format!("out_{tag}"));
        fs::write(&input, format!("{base}{extra}")).unwrap();

        // 1. `validate` (preflight) rejects immediately with concrete error.
        let val = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&dir)
            .args(["validate", input.to_str().unwrap()])
            .output()
            .unwrap();
        assert_eq!(val.status.code(), Some(1), "validate {tag}: {val:?}");
        let val_err = String::from_utf8_lossy(&val.stderr);
        assert!(
            val_err.contains("research pseudo conventions")
                && val_err.contains(expected_pseudo)
                && val_err.contains(expected_deriv),
            "validate {tag} stderr missing specifics: {val_err}"
        );

        // 2. `run` rejects before SCF starts (no SCF output, no results.json).
        let run = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&dir)
            .args([
                "--no-progress",
                "run",
                input.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(run.status.code(), Some(1), "run {tag}: {run:?}");
        let run_out = String::from_utf8_lossy(&run.stdout);
        let run_err = String::from_utf8_lossy(&run.stderr);
        assert!(
            !run_out.contains("SCF converged:") && !run_err.contains("SCF driver:"),
            "run {tag} must fail before SCF starts:\nstdout={run_out}\nstderr={run_err}"
        );
        assert!(
            run_err.contains("research pseudo conventions")
                && run_err.contains(expected_pseudo)
                && run_err.contains(expected_deriv),
            "run {tag} stderr missing specifics: {run_err}"
        );
        assert!(!out_dir.join("results.json").exists());
    }

    // `[relax]` combined with a research pseudo option must also be rejected
    // early before SCF starts when invoked via `baandi relax`.
    let relax_input = dir.join("local_mesh_relax.toml");
    let relax_out = dir.join("out_local_mesh_relax");
    fs::write(
        &relax_input,
        format!(
            "{base}[pseudo]\nlocal_mesh='qe_like'\n[relax]\nmax_steps=2\nforce_tol_ha_bohr=1e-3\n"
        ),
    )
    .unwrap();
    let relax_val = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args(["validate", relax_input.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(
        relax_val.status.code(),
        Some(1),
        "validate relax: {relax_val:?}"
    );
    let relax_val_err = String::from_utf8_lossy(&relax_val.stderr);
    assert!(
        relax_val_err.contains("research pseudo conventions")
            && relax_val_err.contains("pseudo.local_mesh=qe_like")
            && relax_val_err.contains("analytic derivatives (relax)"),
        "validate relax stderr missing specifics: {relax_val_err}"
    );
    let relax_run = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "relax",
            relax_input.to_str().unwrap(),
            "--output-dir",
            relax_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(relax_run.status.code(), Some(1), "relax: {relax_run:?}");
    let relax_out_stdout = String::from_utf8_lossy(&relax_run.stdout);
    let relax_out_stderr = String::from_utf8_lossy(&relax_run.stderr);
    assert!(
        !relax_out_stdout.contains("SCF converged:") && !relax_out_stderr.contains("SCF driver:"),
        "relax must fail before SCF starts:\nstdout={relax_out_stdout}\nstderr={relax_out_stderr}"
    );
    assert!(
        relax_out_stderr.contains("research pseudo conventions")
            && relax_out_stderr.contains("pseudo.local_mesh=qe_like")
            && relax_out_stderr.contains("analytic derivatives (relax)"),
        "relax stderr missing specifics: {relax_out_stderr}"
    );
    assert!(!relax_out.join("results.json").exists());
    assert!(!relax_out.join("relax.json").exists());

    // Valid control 1: default pseudo conventions with both forces and stress enabled.
    let ctrl_deriv = dir.join("control_default_forces_stress.toml");
    let out_ctrl_deriv = dir.join("out_control_default_forces_stress");
    fs::write(
        &ctrl_deriv,
        format!(
            "{base}[pseudo]\nlocal_mesh='baandi'\nradial_even_rule='simpson_3_8'\n\
             [output]\nforces=true\nstress=true\n"
        ),
    )
    .unwrap();
    let val_ctrl = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args(["validate", ctrl_deriv.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        val_ctrl.status.success(),
        "control validate failed: {}",
        String::from_utf8_lossy(&val_ctrl.stderr)
    );
    let run_ctrl = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "run",
            ctrl_deriv.to_str().unwrap(),
            "--output-dir",
            out_ctrl_deriv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run_ctrl.status.success(),
        "control run failed: {}",
        String::from_utf8_lossy(&run_ctrl.stderr)
    );
    let res: serde_json::Value =
        serde_json::from_slice(&fs::read(out_ctrl_deriv.join("results.json")).unwrap()).unwrap();
    assert_eq!(res["forces"]["status"], "available");
    assert_eq!(res["stress"]["status"], "available");

    // Valid control 2: research pseudo conventions without forces/stress still pass.
    let ctrl_research = dir.join("control_research_energy_only.toml");
    let out_ctrl_research = dir.join("out_control_research_energy_only");
    fs::write(
        &ctrl_research,
        format!("{base}[pseudo]\nlocal_mesh='qe_like'\nradial_even_rule='simpson_quadratic_end'\n"),
    )
    .unwrap();
    let run_res = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "run",
            ctrl_research.to_str().unwrap(),
            "--output-dir",
            out_ctrl_research.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run_res.status.success(),
        "research energy-only control failed: {}",
        String::from_utf8_lossy(&run_res.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

fn small_problem(a: (L, R)) -> ScfProblem {
    let cell = Cell::from_user_rows_bohr([[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]]).unwrap();
    let p = common::potential_with_functional(2., 1., false, 401, "PBE");
    ScfProblem::new(
        &cell,
        &[Atom::new("Xx", [0.13, 0.21, 0.32])],
        &[SpeciesPotential {
            label: "Xx",
            potential: &p,
        }],
        ScfOptions {
            functional: Functional::Pbe,
            local_mesh: a.0,
            radial_even_rule: a.1,
            cutoff_hartree: 1.5,
            ..ScfOptions::strict_reference()
        },
    )
    .unwrap()
}

#[test]
fn exact_restart_rejects_both_directions_and_warm_start_is_explicit() {
    use dft_engine::{CompletionMode, ExecutionConfig, ScfSession, checkpoint::*};
    let (mut model, exec) = checkpoint_fixture::identity(0, 1);
    model.cutoff_hartree = 1.5;
    model.xc = "pbe".into();
    for (source, target) in [
        ((L::Baandi, R::Simpson3_8), (L::QeLike, R::Simpson3_8)),
        ((L::QeLike, R::Simpson3_8), (L::Baandi, R::Simpson3_8)),
        (
            (L::Baandi, R::Simpson3_8),
            (L::Baandi, R::SimpsonQuadraticEnd),
        ),
        (
            (L::Baandi, R::SimpsonQuadraticEnd),
            (L::Baandi, R::Simpson3_8),
        ),
    ] {
        let mut s = ScfSession::new(
            small_problem(source),
            CompletionMode::Strict,
            ExecutionConfig::default(),
        )
        .unwrap();
        s.initialize().unwrap();
        s.step().unwrap();
        let exact = s
            .checkpoint(
                CheckpointKind::ExactContinuation,
                model.clone(),
                exec.clone(),
            )
            .unwrap();
        assert_eq!(
            ScfSession::restore_exact(small_problem(target), &exact, &model, &exec)
                .err()
                .unwrap(),
            Rejection::Options
        );
        ScfSession::restore_exact(small_problem(source), &exact, &model, &exec).unwrap();
        let warm = s
            .checkpoint(CheckpointKind::WarmStart, model.clone(), exec.clone())
            .unwrap();
        ScfSession::warm_start(
            small_problem(target),
            &warm,
            &model,
            &exec,
            CompletionMode::Strict,
            ExecutionConfig {
                calc_id: "radial-warm-run".into(),
                ..Default::default()
            },
        )
        .unwrap();
    }
}
