//! Lane C3 CLI end-to-end tests for qualified nonmagnetic NC Fermi-Dirac PW+AO
//! DFT+U forces, frozen-Miller stress, relaxation (`ions`, `cell`, `both`),
//! `--resume` restart parity, and exhaustive fail-closed rejection of every
//! unsupported combination (pure-PW `+U` derivatives pending `#78/#208`,
//! collinear spin, `symmetry=auto`, `md`/`phonon`, `scf.verify="off"`,
//! `stress_pulay_assessment=true`, `BAANDI_REFERENCE_STRICT=on`).
//!
//! Fast gate: `cargo test -p dft-cli --test pwao_hubbard_relax`

use serde_json::Value;
use std::{
    f64::consts::PI,
    fs,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Command, Stdio},
};

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_upf(
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> String {
    let points = 301;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|r| {
            if *r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * dft_physics::data::erf(r / rc) / r
            }
        })
        .collect();
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.; betas.len() * betas.len()];
    for (i, (l, w, d)) in betas.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(*l as i32 + 1) * (-r * r / (w * w)).exp())
            .collect();
        beta.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{n}>",
            array(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = *d;
    }
    let text = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                array(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC Lane C3 CLI test.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="H" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            betas.len(),
            array(&r),
            array(&rab),
            array(&local),
            array(&dij),
            array(&rho)
        )
    };
    let raw: Vec<Vec<f64>> = chis
        .iter()
        .map(|(_, l, _, a)| {
            r.iter()
                .map(|r| r.powi(*l as i32 + 1) * (-a * r * r).exp())
                .collect()
        })
        .collect();
    let pp = dft_upf::parse_upf(&text(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    text(&normalized)
}

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new(tag: &str) -> Self {
        let root =
            std::env::var_os("BAANDI_TEST_TMP").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = root.join(format!("pwao-u-relax-cli-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("metal.upf"),
            synthetic_upf(
                4.0,
                1.08,
                &[(0, 1.05, 1.8), (2, 1.25, -5.5)],
                &[("4S", 0, 0.0, 0.55), ("3D", 2, 4.0, 1.05)],
            ),
        )
        .unwrap();
        fs::write(
            dir.join("anion.upf"),
            synthetic_upf(
                2.0,
                0.98,
                &[(0, 0.95, -9.0)],
                &[("2S", 0, 2.0, 0.85), ("2P", 1, 0.0, 0.78)],
            ),
        )
        .unwrap();
        Self(dir)
    }

    fn base_toml(&self, projector: &str, with_mixed_basis: bool, extra: &str) -> String {
        let mb = if with_mixed_basis {
            "[mixed_basis]\necutaug_ry = 9.0\nenrichment = 'pswfc'\n"
        } else {
            ""
        };
        format!(
            "[system]\nname = 'Lane C3 PW+AO +U synthetic'\nlattice_unit = 'bohr'\n\
lattice_vectors = [[6.3, 0.25, -0.10], [0.15, 6.1, 0.20], [-0.08, 0.12, 6.4]]\n\
[[system.atoms]]\nspecies = 'M'\nfractional = [0.08, 0.10, 0.06]\n\
[[system.atoms]]\nspecies = 'O'\nfractional = [0.56, 0.46, 0.52]\n\
[pseudopotentials]\nM = {{ path = 'metal.upf', element = 'H' }}\nO = {{ path = 'anion.upf', element = 'H' }}\n\
[basis]\necutwfc_ry = 4.0\nkpoints = [[0.125, -0.175, 0.075, 1.0]]\n\
[xc]\nfunctional = 'lda-pw'\n\
[occupations]\nmode = 'fermi_dirac'\nsmearing_ha = 0.015\nband_cap = 8\n\
[scf]\nmax_iterations = 200\nstandard_threshold_ha = 1e-10\nmixing_beta = 0.35\n\
[hubbard]\nprojector = '{projector}'\n\
[[hubbard.site]]\nspecies = 'M'\nshell = '3D'\nu_ev = 4.0\n\
{mb}{extra}\n"
        )
    }

    fn write_toml(&self, name: &str, content: &str) -> PathBuf {
        let p = self.0.join(name);
        fs::write(&p, content).unwrap();
        p
    }
}

#[test]
fn pwao_hubbard_cli_run_forces_and_stress_atomic_and_ortho() {
    let case = Case::new("run-deriv");
    for projector in ["atomic", "ortho-atomic"] {
        let toml = case.base_toml(projector, true, "[output]\nforces = true\nstress = true\n");
        let in_name = format!("run_{projector}.toml");
        let out_name = format!("out_{projector}");
        case.write_toml(&in_name, &toml);

        let out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&case.0)
            .args(["run", &in_name, "--output-dir", &out_name])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "projector={projector} baandi run failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let res: Value =
            serde_json::from_slice(&fs::read(case.0.join(&out_name).join("results.json")).unwrap())
                .unwrap();
        assert_eq!(res["forces"]["status"], "available", "{projector} forces");
        assert!(
            res["forces"]["per_term"].get("pulay").is_some(),
            "{projector} missing forces.per_term.pulay"
        );
        assert!(
            res["forces"]["per_term"].get("hubbard").is_some(),
            "{projector} missing forces.per_term.hubbard"
        );
        assert_eq!(res["stress"]["status"], "available", "{projector} stress");
        assert!(
            res["stress"]["per_term"].get("pulay").is_some(),
            "{projector} missing stress.per_term.pulay"
        );
        assert!(
            res["stress"]["per_term"].get("hubbard").is_some(),
            "{projector} missing stress.per_term.hubbard"
        );
        assert!(res.get("hubbard").is_some());
        assert!(res.get("mixed_basis").is_some());
    }
}

#[test]
fn pwao_hubbard_cli_relax_ions_descent_and_resume_parity() {
    let case = Case::new("relax-ions-resume");
    let toml = case.base_toml(
        "ortho-atomic",
        true,
        "[relax]\nmode = 'ions'\nmax_steps = 3\nforce_tol_ha_bohr = 1e-8\nfixed = [{ atom = 0 }]\n",
    );
    case.write_toml("input.toml", &toml);

    // Run uninterrupted while capturing restart.json right after step 1 completes.
    let mut child = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&case.0)
        .args(["relax", "input.toml", "--output-dir", "full"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let reader = BufReader::new(child.stdout.take().unwrap());
    let mut saw_step1 = false;
    let mut lines_iter = reader.lines();
    for line in lines_iter.by_ref() {
        let line = line.unwrap();
        if line.starts_with("step 1 ") {
            saw_step1 = true;
            break;
        }
    }
    assert!(saw_step1, "expected step 1 output line");
    fs::create_dir_all(case.0.join("resumed")).unwrap();
    fs::copy(
        case.0.join("full/restart.json"),
        case.0.join("resumed/restart.json"),
    )
    .unwrap();
    for line in lines_iter {
        let _ = line.unwrap();
    }
    let full_status = child.wait_with_output().unwrap();
    assert!(
        matches!(full_status.status.code(), Some(0) | Some(3)),
        "full relax exited {:?}: {}",
        full_status.status.code(),
        String::from_utf8_lossy(&full_status.stderr)
    );

    let resumed_out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&case.0)
        .args(["relax", "input.toml", "--output-dir", "resumed", "--resume"])
        .output()
        .unwrap();
    assert_eq!(
        resumed_out.status.code(),
        full_status.status.code(),
        "resumed exit mismatch: {}",
        String::from_utf8_lossy(&resumed_out.stderr)
    );

    let full_res: Value =
        serde_json::from_slice(&fs::read(case.0.join("full/results.json")).unwrap()).unwrap();
    let res_res: Value =
        serde_json::from_slice(&fs::read(case.0.join("resumed/results.json")).unwrap()).unwrap();
    let frames_full = full_res["relaxation"]["frames"].as_array().unwrap();
    let frames_res = res_res["relaxation"]["frames"].as_array().unwrap();
    assert!(frames_full.len() >= 3, "expected at least 3 frames");
    assert_eq!(
        frames_full, frames_res,
        "resumed frames must match uninterrupted frames bit-for-bit"
    );

    // Every step must have passed BOTH SCF fixed-point AND Hubbard fixed-point verification.
    for (idx, frame) in frames_full.iter().enumerate() {
        assert_eq!(
            frame["verification"]["passed"], true,
            "step {idx} SCF verification must pass"
        );
        assert_eq!(
            frame["verification"]["hubbard_active"], true,
            "step {idx} Hubbard must remain active"
        );
        assert_eq!(
            frame["verification"]["hubbard_passed"], true,
            "step {idx} Hubbard verification must pass"
        );
    }

    // Mermin free energy must strictly decrease from initial displaced geometry.
    let e0 = frames_full[0]["energy_ha"].as_f64().unwrap();
    let e_last = frames_full.last().unwrap()["energy_ha"].as_f64().unwrap();
    assert!(
        e_last < e0,
        "expected free-energy descent in ions relax: e0={e0:.12e}, e_last={e_last:.12e}"
    );
}

#[test]
fn pwao_hubbard_cli_relax_cell_and_ions_cell_descent() {
    let case = Case::new("relax-cell-both");
    for (mode, projector) in [("cell", "atomic"), ("ions_cell", "ortho-atomic")] {
        let toml = case.base_toml(
            projector,
            true,
            &format!(
                "[relax]\nmode = '{mode}'\nmax_steps = 2\nforce_tol_ha_bohr = 1e-8\nstress_tol_ha_bohr3 = 1e-8\n"
            ),
        );
        let in_name = format!("relax_{mode}.toml");
        let out_name = format!("out_{mode}");
        case.write_toml(&in_name, &toml);

        let out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&case.0)
            .args(["relax", &in_name, "--output-dir", &out_name])
            .output()
            .unwrap();
        assert!(
            matches!(out.status.code(), Some(0) | Some(3)),
            "mode={mode} projector={projector} failed ({:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let res: Value =
            serde_json::from_slice(&fs::read(case.0.join(&out_name).join("results.json")).unwrap())
                .unwrap();
        let frames = res["relaxation"]["frames"].as_array().unwrap();
        assert!(frames.len() >= 2, "{mode}: expected >= 2 frames");
        for (idx, frame) in frames.iter().enumerate() {
            assert!(
                frame["stress_ha_bohr3"].is_array(),
                "{mode} step {idx} missing stress_ha_bohr3"
            );
            assert!(
                frame["cell_columns_bohr"].is_array(),
                "{mode} step {idx} missing cell_columns_bohr"
            );
            assert_eq!(frame["verification"]["passed"], true);
            assert_eq!(frame["verification"]["hubbard_active"], true);
            assert_eq!(frame["verification"]["hubbard_passed"], true);
        }
        let e0 = frames[0]["energy_ha"].as_f64().unwrap();
        let e_last = frames.last().unwrap()["energy_ha"].as_f64().unwrap();
        assert!(
            e_last < e0,
            "{mode} ({projector}): expected enthalpy/free-energy descent (e0={e0:.12e}, e_last={e_last:.12e})"
        );
    }
}

#[test]
fn pwao_hubbard_cli_unsupported_matrix_fails_closed() {
    let case = Case::new("reject-matrix");

    let run_expect_fail = |tag: &str, toml: &str, args: &[&str], env_strict: bool| -> String {
        let fname = format!("{tag}.toml");
        case.write_toml(&fname, toml);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        cmd.current_dir(&case.0).args(args);
        if env_strict {
            cmd.env("BAANDI_REFERENCE_STRICT", "on");
        }
        let out = cmd.output().unwrap();
        assert!(
            !out.status.success(),
            "case '{tag}' unexpectedly succeeded! stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        )
        .to_lowercase()
    };

    // 1. Pure-PW (no [mixed_basis]) active-U forces, stress, relax MUST remain fail-closed (#78/#208).
    let err = run_expect_fail(
        "purepw_forces",
        &case.base_toml("ortho-atomic", false, "[output]\nforces = true\n"),
        &["run", "purepw_forces.toml", "--output-dir", "o_pw_f"],
        false,
    );
    assert!(err.contains("hubbard"), "purepw_forces: {err}");

    let err = run_expect_fail(
        "purepw_stress",
        &case.base_toml("ortho-atomic", false, "[output]\nstress = true\n"),
        &["run", "purepw_stress.toml", "--output-dir", "o_pw_s"],
        false,
    );
    assert!(err.contains("hubbard"), "purepw_stress: {err}");

    let err = run_expect_fail(
        "purepw_relax",
        &case.base_toml("ortho-atomic", false, "[relax]\nmax_steps = 1\n"),
        &["relax", "purepw_relax.toml", "--output-dir", "o_pw_r"],
        false,
    );
    assert!(err.contains("hubbard"), "purepw_relax: {err}");

    // 2. Collinear spin + PW+AO + Hubbard + forces/stress/relax MUST fail closed.
    let err = run_expect_fail(
        "spin_forces",
        &case.base_toml(
            "ortho-atomic",
            true,
            "[spin]\nmode = 'collinear'\ntotal_moment = 0.0\n[output]\nforces = true\n",
        ),
        &["run", "spin_forces.toml", "--output-dir", "o_spin_f"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("spin"),
        "spin_forces: {err}"
    );

    let err = run_expect_fail(
        "spin_relax",
        &case.base_toml(
            "ortho-atomic",
            true,
            "[spin]\nmode = 'collinear'\ntotal_moment = 0.0\n[relax]\nmax_steps = 1\n",
        ),
        &["relax", "spin_relax.toml", "--output-dir", "o_spin_r"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("spin"),
        "spin_relax: {err}"
    );

    // 3. symmetry = auto + PW+AO + Hubbard + forces/stress/relax MUST fail closed.
    let err = run_expect_fail(
        "sym_relax",
        &case.base_toml(
            "ortho-atomic",
            true,
            "[symmetry]\nmode = 'auto'\n[relax]\nmax_steps = 1\n",
        ),
        &["relax", "sym_relax.toml", "--output-dir", "o_sym_r"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("symmetry"),
        "sym_relax: {err}"
    );

    // 4. scf.verify = "off" + PW+AO + Hubbard + forces/relax MUST fail closed.
    let err = run_expect_fail(
        "verify_off_forces",
        &case
            .base_toml("ortho-atomic", true, "[output]\nforces = true\n")
            .replace("[scf]\n", "[scf]\nverify = 'off'\n"),
        &["run", "verify_off_forces.toml", "--output-dir", "o_voff_f"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("verify"),
        "verify_off_forces: {err}"
    );

    let err = run_expect_fail(
        "verify_off_relax",
        &case
            .base_toml("ortho-atomic", true, "[relax]\nmax_steps = 1\n")
            .replace("[scf]\n", "[scf]\nverify = 'off'\n"),
        &["relax", "verify_off_relax.toml", "--output-dir", "o_voff_r"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("verify"),
        "verify_off_relax: {err}"
    );

    // 5. stress_pulay_assessment = true + PW+AO + Hubbard MUST fail closed.
    let err = run_expect_fail(
        "pulay_scan",
        &case.base_toml(
            "ortho-atomic",
            true,
            "[output]\nstress = true\nstress_pulay_assessment = true\n",
        ),
        &["run", "pulay_scan.toml", "--output-dir", "o_pscan"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("stress_pulay_assessment"),
        "pulay_scan: {err}"
    );

    // 6. MD / phonon + PW+AO + Hubbard MUST fail closed.
    let err = run_expect_fail(
        "md_hubbard",
        &case.base_toml("ortho-atomic", true, "[md.bomd]\n"),
        &["run", "md_hubbard.toml", "--output-dir", "o_md"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("md"),
        "md_hubbard: {err}"
    );

    let err = run_expect_fail(
        "phonon_hubbard",
        &case.base_toml("ortho-atomic", true, "[phonon]\n"),
        &["run", "phonon_hubbard.toml", "--output-dir", "o_ph"],
        false,
    );
    assert!(
        err.contains("hubbard") || err.contains("phonon"),
        "phonon_hubbard: {err}"
    );

    // 7. strict_oracle + PW+AO + Hubbard + relax MUST fail closed.
    let err = run_expect_fail(
        "strict_relax",
        &case.base_toml("ortho-atomic", true, "[relax]\nmax_steps = 1\n"),
        &["relax", "strict_relax.toml", "--output-dir", "o_strict"],
        true,
    );
    assert!(
        err.contains("strict") || err.contains("mixed_basis") || err.contains("hubbard"),
        "strict_relax: {err}"
    );
}
