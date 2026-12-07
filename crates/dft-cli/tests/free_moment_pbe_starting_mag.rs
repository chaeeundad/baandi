//! WP-1 (`DEF-BAANDI-002`) CLI regression:
//! Free-moment collinear PBE + Fermi-Dirac calculations with
//! `spin.starting_magnetization` and NO `[hubbard]` section must NOT abort with
//! the spurious `hubbard: DFTU-1` route error, must reflect `starting_magnetization`
//! in the first SCF state, and must keep the `[hubbard]` route guard intact when
//! `[hubbard]` IS present.

use serde_json::Value;
use std::{f64::consts::PI, fs, path::PathBuf, process::Command};

fn pbe_upf_with_rhoatom(element: &str, z: f64) -> String {
    let n = 401usize;
    let dr = 0.025_f64;
    let r: Vec<f64> = (0..n).map(|i| i as f64 * dr).collect();
    let rab = vec![dr; n];
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| -2.0 * z / (rv * rv + 1.0).sqrt())
        .collect();
    let beta: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv).exp()).collect();
    let sigma = 1.1_f64;
    let norm = 4.0 * z / (PI.sqrt() * sigma.powi(3));
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| norm * rv * rv * (-(rv / sigma).powi(2)).exp())
        .collect();
    let chi: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * rv * (-0.5 * rv * rv).exp())
        .collect();
    let fmt = |vals: &[f64]| -> String {
        vals.iter()
            .map(|v| format!("{v:.15e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC WP1 CLI TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="PBE"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0"
l_local="-1" mesh_size="{n}" number_of_wfc="1" number_of_proj="1"/>
<PP_MESH dx="{dr}" mesh="{n}" xmin="0" rmax="10" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL><PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="10" cutoff_radius_index="{n}">{}</PP_BETA.1><PP_DIJ>1.0</PP_DIJ></PP_NONLOCAL><PP_PSWFC><PP_CHI.1 index="1" l="2" label="3D" occupation="4.0">{}</PP_CHI.1></PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        fmt(&r),
        fmt(&rab),
        fmt(&local),
        fmt(&beta),
        fmt(&chi),
        fmt(&rhoatom),
    )
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wp1-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn free_moment_collinear_pbe_fd_without_hubbard_runs_and_reflects_starting_magnetization() {
    let dir = temp_dir("def-baandi-002");
    fs::write(dir.join("fe.upf"), pbe_upf_with_rhoatom("Fe", 4.0)).unwrap();

    let make_input = |mu: f64, max_iters: usize, extra: &str| {
        format!(
            "[system]\nname = \"def-baandi-002 repro\"\n\
lattice_unit = \"bohr\"\n\
lattice_vectors = [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]\n\
[[system.atoms]]\nspecies = \"Fe\"\nfractional = [0.0, 0.0, 0.0]\n\
[pseudopotentials]\nFe = \"fe.upf\"\n\
[basis]\necutwfc_ry = 8.0\nkpoints = [[0.0, 0.0, 0.0]]\n\
[xc]\nfunctional = \"pbe\"\n\
[spin]\nmode = \"collinear\"\nstarting_magnetization = {{ Fe = {mu} }}\n\
[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\nband_cap = 12\n\
[scf]\nmax_iterations = {max_iters}\n{extra}"
        )
    };

    // 1. Full free-moment collinear PBE + FD run WITHOUT [hubbard] must converge
    //    on strict_oracle (G4D) without emitting the spurious DFT+U error.
    let full_in = dir.join("full.toml");
    let full_out = dir.join("out_full");
    fs::write(&full_in, make_input(0.5, 80, "")).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "run",
            full_in.to_str().unwrap(),
            "--output-dir",
            full_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "free-moment PBE+FD without [hubbard] failed:\nstdout={}\nstderr={stderr}",
        String::from_utf8_lossy(&run.stdout)
    );
    assert!(
        !stderr.contains("hubbard: DFTU-1"),
        "spurious DFTU-1 error appeared: {stderr}"
    );
    assert!(
        stderr.contains("\"driver\":\"strict_oracle\""),
        "expected G4D strict_oracle route, got stderr: {stderr}"
    );
    let res: Value =
        serde_json::from_slice(&fs::read(full_out.join("results.json")).unwrap()).unwrap();
    assert_eq!(res["convergence"]["converged"], true);
    assert_eq!(res["spin"]["starting_magnetization"]["Fe"], 0.5);

    // 2. First-SCF-state regression through CLI: max_iterations = 1 with +0.5 vs -0.5
    //    must yield opposite-sign spin densities (not unpolarized uniform zero).
    let run_iter1 = |tag: &str, mu: f64| -> Vec<f64> {
        let inp = dir.join(format!("{tag}.toml"));
        let out = dir.join(format!("out_{tag}"));
        fs::write(&inp, make_input(mu, 1, "")).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
            .current_dir(&dir)
            .args([
                "--no-progress",
                "run",
                inp.to_str().unwrap(),
                "--output-dir",
                out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let iter_err = String::from_utf8_lossy(&o.stderr);
        assert!(
            !iter_err.contains("hubbard: DFTU-1"),
            "iter1 {tag} spurious DFTU-1: {iter_err}"
        );
        assert!(
            out.join("results.json").exists(),
            "iter1 {tag} missing results.json: {iter_err}"
        );
        let doc: Value =
            serde_json::from_slice(&fs::read(out.join("results.json")).unwrap()).unwrap();
        let up: Vec<f64> = doc["density"]["channel_values"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let dn: Vec<f64> = doc["density"]["channel_values"][1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        up.into_iter().zip(dn).map(|(u, d)| u - d).collect()
    };

    let m_pos = run_iter1("iter1_pos", 0.5);
    let m_neg = run_iter1("iter1_neg", -0.5);
    let l2_pos: f64 = m_pos.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sym_err: f64 = m_pos
        .iter()
        .zip(&m_neg)
        .map(|(a, b)| (a + b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        l2_pos > 1e-3,
        "iteration 1 spin density must be non-zero, got L2={l2_pos:.3e}"
    );
    assert!(
        sym_err < 1e-9,
        "opposite starting_magnetization must give opposite iteration-1 spin density: max |m+ + m-| = {sym_err:.3e}"
    );

    // 3. Guard preservation: adding [hubbard] to the same strict-oracle G4D route
    //    must STILL be rejected with the DFTU-1 route error.
    let hub_in = dir.join("with_hubbard.toml");
    let hub_out = dir.join("out_with_hubbard");
    fs::write(
        &hub_in,
        make_input(
            0.5,
            20,
            "[hubbard]\n[[hubbard.site]]\nspecies = \"Fe\"\nshell = \"3D\"\nu_ev = 4.0\n",
        ),
    )
    .unwrap();
    let hub_run = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(&dir)
        .args([
            "--no-progress",
            "run",
            hub_in.to_str().unwrap(),
            "--output-dir",
            hub_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(hub_run.status.code(), Some(1));
    let hub_err = String::from_utf8_lossy(&hub_run.stderr);
    assert!(
        hub_err.contains("hubbard: DFTU-1"),
        "expected DFTU-1 guard when [hubbard] IS present, got: {hub_err}"
    );

    let _ = fs::remove_dir_all(&dir);
}
