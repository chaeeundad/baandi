//! DFTU-1 CLI gates (ADR 0066, design 7, 9.1, 11.1 item 16) on synthetic UPF
//! files (Gaussian ions with normalized atomic orbitals; never reference
//! evidence): an AFM `[hubbard]` run writes the model record, the state block
//! and `hubbard_occupations.csv` (read back by the independent Python reader
//! `tests/read_hubbard_outputs.py`); every out-of-scope input rejects naming
//! its key.
//!
//! Fast gate: `cargo test -p dft-cli --test hubbard`
use serde_json::Value;
use std::{f64::consts::PI, fs, path::PathBuf, process::Command};

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
/// Same synthetic construction as `crates/dft-engine/tests/hubbard_scf.rs`.
fn dataset(
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> String {
    let points = 401;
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC, no real data.</PP_INFO>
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
        let dir = root.join(format!("dftu1-cli-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("metal.upf"),
            dataset(
                5.,
                0.9,
                &[(0, 1.0, 2.0), (2, 1.3, -8.)],
                &[("4S", 0, 0., 0.5), ("3D", 2, 5., 1.1)],
            ),
        )
        .unwrap();
        fs::write(
            dir.join("anion.upf"),
            dataset(
                2.,
                0.8,
                &[(0, 1.0, -14.)],
                &[("2S", 0, 2., 0.9), ("2P", 1, 0., 0.8)],
            ),
        )
        .unwrap();
        Self(dir)
    }
    fn input(&self, extra: &str) -> PathBuf {
        let text = format!(
            "[system]\nname='DFTU-1 synthetic AFM'\nlattice_unit='bohr'\nlattice_vectors=[[7.6,0.0,0.0],[0.3,7.4,0.0],[0.2,0.1,7.9]]\n\
[[system.atoms]]\nspecies='M1'\nfractional=[0.0,0.0,0.0]\n[[system.atoms]]\nspecies='M2'\nfractional=[0.5,0.5,0.5]\n\
[[system.atoms]]\nspecies='O'\nfractional=[0.25,0.25,0.27]\n[[system.atoms]]\nspecies='O'\nfractional=[0.75,0.73,0.75]\n\
[pseudopotentials]\nM1={{path='metal.upf', element='H'}}\nM2={{path='metal.upf', element='H'}}\nO={{path='anion.upf', element='H'}}\n[basis]\necutwfc_ry=10.0\nkpoints=[[0.0,0.0,0.0]]\n[xc]\nfunctional='lda-pw'\n\
[scf]\nmax_iterations=120\n{extra}\n"
        );
        let path = self.0.join("input.toml");
        fs::write(&path, text).unwrap();
        path
    }
    fn run(&self, extra: &str) -> std::process::Output {
        let input = self.input(extra);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        for (key, _) in
            std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_") && k != "BAANDI_TEST_TMP")
        {
            cmd.env_remove(key);
        }
        cmd.current_dir(&self.0)
            .arg("run")
            .arg(&input)
            .arg("--output-dir")
            .arg(self.0.join("out"))
            .output()
            .unwrap()
    }
}
const SPIN: &str =
    "[spin]\nmode='collinear'\nn_up=7\nn_down=7\nstarting_magnetization={M1=0.5, M2=-0.5, O=0.0}\n";
const HUBBARD: &str = "[hubbard]\nprojector='ortho-atomic'\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_ev=8.0\n[[hubbard.site]]\nspecies='M2'\nl=2\nu_ev=8.0\nj_ev=0.0\n";

#[test]
fn afm_run_writes_model_state_and_csv() {
    let case = Case::new("afm");
    let o = case.run(&format!("{SPIN}{HUBBARD}"));
    assert!(
        o.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let out = case.0.join("out");
    let r: Value =
        serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap();
    assert_eq!(r["convergence"]["converged"], true);
    let model = &r["hubbard_model"];
    assert_eq!(model["form"], "dudarev");
    assert_eq!(model["projector"], "ortho-atomic");
    assert_eq!(model["sites"].as_array().unwrap().len(), 2);
    assert_eq!(model["ao_set"]["count"], 2 * 6 + 2 * 4);
    assert_eq!(model["projector_fingerprint"].as_str().unwrap().len(), 64);
    let u_ha = model["sites"][0]["u_eff_ha"].as_f64().unwrap();
    let u_ev = model["sites"][0]["u_eff_ev"].as_f64().unwrap();
    assert!((u_ev - 8.0).abs() < 1e-12 && u_ha > 0.29 && u_ha < 0.3);
    let state = &r["hubbard"];
    let moments: Vec<f64> = state["site_moments_mu_b"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(moments[0] > 1. && moments[1] < -1., "{moments:?}");
    assert!(state["energy_ha"].as_f64().unwrap() > 0.);
    let v = &state["verification"];
    assert_eq!(v["per_site_passed"], true);
    assert_eq!(v["budget_passed"], true);
    // Independent reader of the CSV (format specification test).
    let reader = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/read_hubbard_outputs.py");
    let check = Command::new("python3")
        .arg("-I")
        .arg(&reader)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );
    println!("{}", String::from_utf8_lossy(&check.stdout));
}

#[test]
fn out_of_scope_inputs_reject_naming_the_key() {
    let case = Case::new("reject");
    for (extra, key) in [
        (
            format!(
                "{SPIN}[hubbard]\nform='liechtenstein'\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_ev=4.0\n"
            ),
            "liechtenstein",
        ),
        (
            format!(
                "{SPIN}[hubbard]\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_ev=1.0\nj_ev=2.0\n"
            ),
            "U_eff",
        ),
        (
            format!(
                "{SPIN}[hubbard]\nallow_negative_u_eff=true\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_ev=1.0\n"
            ),
            "allow_negative_u_eff",
        ),
        (
            format!("{SPIN}[hubbard]\n[[hubbard.site]]\nspecies='Zz'\nshell='3D'\nu_ev=4.0\n"),
            "species",
        ),
        (
            format!("{SPIN}[hubbard]\n[[hubbard.site]]\nspecies='M1'\nshell='4F'\nu_ev=4.0\n"),
            "PP_CHI",
        ),
        (
            format!(
                "{SPIN}[hubbard]\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_ev=4.0\nu_ha=0.1\n"
            ),
            "u_ev or u_ha",
        ),
        (
            format!(
                "{SPIN}[hubbard]\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_source={{file='crpa.json', value='hubbard_static'}}\n"
            ),
            "u_source",
        ),
        (
            format!(
                "{SPIN}[hubbard]\nprojector='wannier'\n[[hubbard.site]]\nspecies='M1'\nshell='3D'\nu_ev=4.0\n"
            ),
            "hubbard.projector",
        ),
        (HUBBARD.to_string(), "hubbard: DFTU-1"),
        (format!("{SPIN}{HUBBARD}[output]\nforces=true\n"), "hubbard"),
        (format!("{SPIN}{HUBBARD}[bands]\npath='G-X'\n"), "bands"),
        (
            "[spin]\nmode='unpolarized'\nstarting_magnetization={M1=0.5}\n".to_string(),
            "starting_magnetization",
        ),
        (
            "[spin]\nmode='collinear'\nn_up=7\nn_down=7\nstarting_magnetization={M1=1.5}\n"
                .to_string(),
            "starting_magnetization",
        ),
    ] {
        let o = case.run(&extra);
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(!o.status.success(), "accepted: {extra}");
        assert!(text.contains(key), "message for {key}: {text}");
    }
}

/// The shipped example parses (its datasets are not shipped).
#[test]
fn example_input_parses() {
    let config =
        dft_cli::config::Config::parse(include_str!("../../../examples/nio_afm_dftu.toml"))
            .unwrap();
    let h = config.hubbard.as_ref().unwrap();
    assert_eq!(h.site.len(), 2);
    assert_eq!(config.starting_magnetization().unwrap().len(), 3);
}

/// A valid neutral, nonmagnetic FD request must fail for the model combination,
/// not for spin, charge, occupations, missing datasets, or an invalid cutoff.
#[test]
fn neutral_fd_model_composition_validate_and_run() {
    let case = Case::new("neutral-fd-composition");
    // Smooth local ion and a weak s projector: this is a capability fixture,
    // not the hard d-shell AFM accuracy fixture used above.
    fs::write(
        case.0.join("probe.upf"),
        dataset(2., 1.5, &[(0, 1., 0.1)], &[("1S", 0, 2., 0.5)]),
    )
    .unwrap();
    let base = "[system]\nname='neutral synthetic FD'\nlattice_unit='bohr'\n\
lattice_vectors=[[7.6,0.0,0.0],[0.0,7.6,0.0],[0.0,0.0,7.6]]\n\
[[system.atoms]]\nspecies='O'\nfractional=[0.13,0.21,0.32]\n\
[pseudopotentials]\nO={path='probe.upf',element='H'}\n\
[basis]\necutwfc_ry=10.0\nkpoints=[[0.0,0.0,0.0]]\n\
[xc]\nfunctional='lda-pw'\n[spin]\nmode='unpolarized'\n\
[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\nband_cap=8\n\
[scf]\nnbands=8\nmax_iterations=120\nverify='fixed_point'\n";
    let hubbard = "[hubbard]\n[[hubbard.site]]\nspecies='O'\nshell='1S'\nu_ha=0.05\n";
    let mixed = "[mixed_basis]\necutaug_ry=12.0\n";
    for (tag, h, m) in [
        ("both", true, true),
        ("hubbard", true, false),
        ("mixed", false, true),
    ] {
        let input = case.0.join(format!("{tag}.toml"));
        fs::write(
            &input,
            format!(
                "{base}{}{}",
                if h { hubbard } else { "" },
                if m { mixed } else { "" }
            ),
        )
        .unwrap();
        for verb in ["validate", "run"] {
            let out = case.0.join(format!("out-{tag}"));
            let mut command = Command::new(env!("CARGO_BIN_EXE_baandi"));
            for (key, _) in
                std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_") && k != "BAANDI_TEST_TMP")
            {
                command.env_remove(key);
            }
            command.current_dir(&case.0).arg(verb).arg(&input);
            if verb == "run" {
                command.arg("--output-dir").arg(&out);
            }
            let result = command.output().unwrap();
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(result.status.success(), "{tag} {verb}: {text}");
            if verb == "run" {
                let r: Value =
                    serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap())
                        .unwrap();
                assert_eq!(r["convergence"]["converged"], true, "{tag}");
                assert_eq!(r["spin"]["moment_mu_b"], 0.0);
                let electrons = r["spin"]["channel_electrons"].as_array().unwrap();
                assert_eq!(electrons.len(), 1);
                assert!((electrons[0].as_f64().unwrap() - 2.0).abs() < 1e-10);
                assert_eq!(r.get("hubbard").is_some(), h);
                assert_eq!(r.get("mixed_basis").is_some(), m);
                if h {
                    assert!(out.join("hubbard_occupations.csv").exists(), "{tag}");
                    let reader = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/read_hubbard_outputs.py");
                    let check = Command::new("python3")
                        .arg("-I")
                        .arg(&reader)
                        .arg(&out)
                        .output()
                        .unwrap();
                    assert!(
                        check.status.success(),
                        "{tag} reader failed: {}",
                        String::from_utf8_lossy(&check.stderr)
                    );
                }
            }
        }
    }
}

/// Active-U [mixed_basis] must fail closed for every workflow outside S3 scope:
/// post-SCF (`bands`, `dos`, `nscf`), v2 `checkpoint`, `forces`, `stress`, and `symmetry=auto`.
#[test]
fn active_u_mixed_basis_untested_workflows_fail_closed() {
    let case = Case::new("mb-hubbard-reject");
    let upf = dataset(2., 1.5, &[(0, 1., 0.1)], &[("1S", 0, 2., 0.5)]);
    let upf_sha = dft_cli::run::sha256(upf.as_bytes());
    fs::write(case.0.join("probe.upf"), &upf).unwrap();

    let base = "[system]\nname='active-U mixed-basis fail-closed'\nlattice_unit='bohr'\n\
lattice_vectors=[[7.6,0.0,0.0],[0.0,7.6,0.0],[0.0,0.0,7.6]]\n\
[[system.atoms]]\nspecies='O'\nfractional=[0.13,0.21,0.32]\n\
[pseudopotentials]\nO={path='probe.upf',element='H'}\n\
[basis]\necutwfc_ry=10.0\nkpoints=[[0.0,0.0,0.0]]\n\
[xc]\nfunctional='lda-pw'\n[spin]\nmode='unpolarized'\n\
[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\nband_cap=8\n\
[scf]\nnbands=8\nmax_iterations=80\nverify='fixed_point'\n\
[mixed_basis]\necutaug_ry=12.0\n\
[hubbard]\n[[hubbard.site]]\nspecies='O'\nshell='1S'\nu_ha=0.05\n";

    let run_verb = |name: &str, toml: &str, args: &[&str]| {
        let input = case.0.join(format!("{name}.toml"));
        fs::write(&input, toml).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        for (key, _) in
            std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_") && k != "BAANDI_TEST_TMP")
        {
            cmd.env_remove(key);
        }
        cmd.current_dir(&case.0).args(args);
        let out = cmd.output().unwrap();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "case '{name}' ({args:?}) unexpectedly succeeded!\n{combined}"
        );
        combined
    };

    // 1. bands
    let bands_toml = format!(
        "{base}\n[bands]\npoints=[['G',[0.0,0.0,0.0]],['X',[0.5,0.0,0.0]]]\npoints_per_segment=2\nnbands=8\n"
    );
    let err_bands = run_verb(
        "u_bands",
        &bands_toml,
        &["bands", "u_bands.toml", "--output-dir", "o_bands"],
    );
    assert!(
        err_bands.contains("hubbard") || err_bands.contains("bands") || err_bands.contains("fixed"),
        "unexpected bands rejection: {err_bands}"
    );

    // 2. dos
    let dos_toml = format!("{base}\n[dos]\ndos_kgrid=[2,2,2]\nnbands=8\n");
    let err_dos = run_verb(
        "u_dos",
        &dos_toml,
        &["dos", "u_dos.toml", "--output-dir", "o_dos"],
    );
    assert!(
        err_dos.contains("hubbard") || err_dos.contains("dos") || err_dos.contains("fixed"),
        "unexpected dos rejection: {err_dos}"
    );

    // 3. nscf
    let nscf_toml = format!("{base}\n[nscf]\nk_mesh=[1,1,1]\nbands=8\n");
    let err_nscf = run_verb(
        "u_nscf",
        &nscf_toml,
        &["nscf", "u_nscf.toml", "--output-dir", "o_nscf"],
    );
    assert!(
        err_nscf.contains("hubbard") || err_nscf.contains("nscf") || err_nscf.contains("fixed"),
        "unexpected nscf rejection: {err_nscf}"
    );

    // 4. checkpoint export (`--kind result` & `--kind exact`) AND restart from a real,
    //    compatible Hubbard-free PW+AO v2 checkpoint: both must fail specifically with
    //    `checkpoint.hubbard` (never a format error or generic `mixed_basis` error).
    let no_u_toml = "[system]\nname='compat-pwao-v2-checkpoint'\nlattice_unit='bohr'\n\
lattice_vectors=[[7.6,0.0,0.0],[0.0,7.6,0.0],[0.0,0.0,7.6]]\n\
[[system.atoms]]\nspecies='O'\nfractional=[0.13,0.21,0.32]\n\
[pseudopotentials]\nO={path='probe.upf',element='H'}\n\
[basis]\necutwfc_ry=10.0\nkpoints=[[0.0,0.0,0.0]]\n\
[xc]\nfunctional='lda-pw'\n[spin]\nmode='unpolarized'\n\
[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\nband_cap=8\n\
[scf]\nnbands=8\nmax_iterations=80\nverify='fixed_point'\n\
[mixed_basis]\necutaug_ry=12.0\n";
    let no_u_path = case.0.join("compat_no_u.toml");
    fs::write(&no_u_path, no_u_toml).unwrap();
    let mut mk_compat = Command::new(env!("CARGO_BIN_EXE_baandi"));
    for (key, _) in
        std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_") && k != "BAANDI_TEST_TMP")
    {
        mk_compat.env_remove(key);
    }
    let compat_out = mk_compat
        .current_dir(&case.0)
        .env("BAANDI_BINARY_HASH_CACHE", "off")
        .args([
            "checkpoint",
            "compat_no_u.toml",
            "compat_v2.ckpt",
            "--kind",
            "exact",
            "--iteration",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        compat_out.status.success(),
        "failed to create compatible PW+AO v2 checkpoint:\n{}{}",
        String::from_utf8_lossy(&compat_out.stdout),
        String::from_utf8_lossy(&compat_out.stderr)
    );
    let compat_ckpt_path = case.0.join("compat_v2.ckpt");
    let compat_ref = dft_cli::checkpoint_io::read_reference(&compat_ckpt_path)
        .expect("compat_v2.ckpt must parse cleanly as a valid v2 checkpoint");
    assert_eq!(compat_ref.iteration, 1);
    let compat_ckpt_sha = dft_cli::run::sha256(&fs::read(&compat_ckpt_path).unwrap());

    let err_ckpt_result = run_verb(
        "u_ckpt_result",
        base,
        &[
            "checkpoint",
            "u_ckpt_result.toml",
            "u_result.ckpt",
            "--kind",
            "result",
        ],
    );
    assert!(
        err_ckpt_result.contains("checkpoint.hubbard"),
        "expected checkpoint.hubbard rejection for export (--kind result), got: {err_ckpt_result}"
    );
    assert!(
        !err_ckpt_result.contains("checkpoint.mixed_basis"),
        "must not reject via generic mixed_basis error: {err_ckpt_result}"
    );

    let err_ckpt_exact = run_verb(
        "u_ckpt_exact",
        base,
        &[
            "checkpoint",
            "u_ckpt_exact.toml",
            "u_exact.ckpt",
            "--kind",
            "exact",
            "--iteration",
            "1",
        ],
    );
    assert!(
        err_ckpt_exact.contains("checkpoint.hubbard"),
        "expected checkpoint.hubbard rejection for export (--kind exact), got: {err_ckpt_exact}"
    );
    assert!(
        !err_ckpt_exact.contains("checkpoint.mixed_basis"),
        "must not reject via generic mixed_basis error: {err_ckpt_exact}"
    );

    let err_restart = run_verb(
        "u_restart",
        base,
        &[
            "restart",
            "u_restart.toml",
            "compat_v2.ckpt",
            "u_resumed.ckpt",
        ],
    );
    assert!(
        err_restart.contains("checkpoint.hubbard"),
        "expected checkpoint.hubbard rejection for restart from valid PW+AO v2 checkpoint, got: {err_restart}"
    );
    assert!(
        !err_restart.contains("checkpoint.mixed_basis"),
        "must not reject via generic mixed_basis error: {err_restart}"
    );
    eprintln!(
        "PR174-CKPT-REJECT compat_v2_sha256={compat_ckpt_sha} export_result_err={:?} export_exact_err={:?} restart_err={:?}",
        err_ckpt_result.trim(),
        err_ckpt_exact.trim(),
        err_restart.trim(),
    );

    // 5. stress_pulay_assessment = true (CutoffScan unsupported with active-U PW+AO)
    let scan_toml = format!("{base}\n[output]\nstress=true\nstress_pulay_assessment=true\n");
    let err_scan = run_verb(
        "u_stress_scan",
        &scan_toml,
        &["run", "u_stress_scan.toml", "--output-dir", "o_stress_scan"],
    );
    assert!(
        err_scan.contains("hubbard") || err_scan.contains("stress"),
        "unexpected stress_pulay_assessment rejection: {err_scan}"
    );

    // 6. symmetry = auto + forces = true (still fail-closed with active-U PW+AO)
    let sym_forces_toml = format!("{base}\n[symmetry]\nmode='auto'\n[output]\nforces=true\n");
    let err_sym_forces = run_verb(
        "u_sym_forces",
        &sym_forces_toml,
        &["run", "u_sym_forces.toml", "--output-dir", "o_sym_forces"],
    );
    assert!(
        err_sym_forces.contains("symmetry") || err_sym_forces.contains("hubbard"),
        "unexpected symmetry+forces rejection: {err_sym_forces}"
    );

    // 7. symmetry = auto
    let sym_toml = format!("{base}\n[symmetry]\nmode='auto'\n");
    let err_sym = run_verb(
        "u_sym",
        &sym_toml,
        &["run", "u_sym.toml", "--output-dir", "o_sym"],
    );
    assert!(
        err_sym.contains("symmetry") || err_sym.contains("hubbard"),
        "unexpected symmetry rejection: {err_sym}"
    );

    eprintln!(
        "PR174-REJECT-VERIFY upf_sha256={upf_sha} rejected=bands,dos,nscf,checkpoint_export(result+exact),checkpoint_restart(compat_v2),stress_pulay_assessment,symmetry+forces,symmetry:PASS"
    );
}
