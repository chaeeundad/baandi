//! DFTU-2 pure-PW NC active-U CLI stress admission, fail-closed guards,
//! end-to-end JSON serialization, and U=0 bit-identity checks.
use dft_cli::config::Config;
use serde_json::Value;
use std::{f64::consts::PI, fs, path::PathBuf, process::Command};

const INPUT: &str = include_str!("../../../tests/reference/hubbard/cli-force-checkpoint/zno.toml");

#[test]
fn stress_admission_keeps_unqualified_routes_fail_closed() {
    for kind in ["atomic", "ortho-atomic"] {
        let base = INPUT
            .replace(" = ", "=")
            .replace("projector=\"atomic\"", &format!("projector=\"{kind}\""))
            .replace("forces=true", "stress=true");
        Config::parse(&base).expect("serial NC fixed-occupation pure PW stress configuration");

        for (suffix, key) in [
            ("\n[symmetry]\nmode='auto'\n", "symmetry"),
            ("\n[relax]\n", "relax"),
            ("\n[relax]\nmode='cell'\n", "relax"),
            ("\n[relax]\nmode='ions_cell'\n", "relax"),
            ("\n[mixed_basis]\necutaug_ry=100.0\n", "mixed_basis"),
            ("\n[solvation]\n", "solvation"),
            (
                "\n[embedding]\nmm_charges=[{charge_e=0.1,fractional=[0.1,0.2,0.3]}]\n",
                "embedding",
            ),
        ] {
            let error = Config::parse(&format!("{base}{suffix}"))
                .unwrap_err()
                .to_string();
            assert!(error.contains(key), "{kind} {suffix}: {error}");
        }

        let finite = format!("{base}\n[occupations]\nmode='fermi_dirac'\nsmearing_ha=0.01\n");
        let error = Config::parse(&finite).unwrap_err().to_string();
        assert!(error.contains("finite-temperature CLI"), "{error}");

        let unverified = base.replace("verify=\"fixed_point\"", "verify=\"off\"");
        let error = Config::parse(&unverified).unwrap_err().to_string();
        assert!(error.contains("fixed_point"), "{error}");

        let pulay = base.replace("stress=true", "stress=true\nstress_pulay_assessment=true");
        let error = Config::parse(&pulay).unwrap_err().to_string();
        assert!(error.contains("stress_pulay_assessment"), "{error}");
    }
}

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_upf(
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> String {
    let points = 301usize;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            if rv == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * dft_physics::data::erf(rv / rc) / rv
            }
        })
        .collect();
    let alpha = 1.0 / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|&rv| z * 4.0 * PI * rv * rv * (alpha / PI).powf(1.5) * (-alpha * rv * rv).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.0; betas.len() * betas.len()];
    for (i, (l, w, d)) in betas.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|&rv| rv.powi(*l as i32 + 1) * (-rv * rv / (w * w)).exp())
            .collect();
        beta.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{n}>",
            fmt_arr(&v),
            n = i + 1
        ));
        dij[i * betas.len() + i] = *d;
    }
    let render = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                fmt_arr(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="H" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            betas.len(),
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&local),
            fmt_arr(&dij),
            fmt_arr(&rho)
        )
    };
    let raw: Vec<Vec<f64>> = chis
        .iter()
        .map(|(_, l, _, a)| {
            r.iter()
                .map(|&rv| rv.powi(*l as i32 + 1) * (-a * rv * rv).exp())
                .collect()
        })
        .collect();
    let pp = dft_upf::parse_upf(&render(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    render(&normalized)
}

#[test]
fn cli_active_u_stress_emits_hubbard_term_and_u_zero_is_bit_identical() {
    let root = std::env::var_os("BAANDI_TEST_TMP").map_or_else(std::env::temp_dir, PathBuf::from);
    let dir = root.join(format!("dftu2-cli-stress-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("metal.upf"),
        synthetic_upf(
            4.0,
            1.05,
            &[(0, 1.0, 2.0), (2, 1.3, -4.0)],
            &[("4S", 0, 0.0, 0.6), ("3D", 2, 4.0, 1.1)],
        ),
    )
    .unwrap();
    fs::write(
        dir.join("anion.upf"),
        synthetic_upf(
            2.0,
            0.95,
            &[(0, 1.0, -6.0)],
            &[("2S", 0, 2.0, 0.9), ("2P", 1, 0.0, 0.85)],
        ),
    )
    .unwrap();

    let run_case = |tag: &str, hubbard_block: &str| -> Value {
        let toml = format!(
            "[system]\nname='DFTU2 CLI stress {tag}'\nlattice_unit='bohr'\n\
lattice_vectors=[[6.6,0.25,-0.10],[0.20,6.4,0.15],[0.12,-0.08,6.8]]\n\
[[system.atoms]]\nspecies='M'\nfractional=[0.05,0.07,0.03]\n\
[[system.atoms]]\nspecies='O'\nfractional=[0.51,0.47,0.54]\n\
[pseudopotentials]\nM={{path='metal.upf',element='H'}}\nO={{path='anion.upf',element='H'}}\n\
[basis]\necutwfc_ry=6.0\nkpoints=[[0.125,-0.20,0.15,1.0]]\n\
[xc]\nfunctional='lda-pw'\n\
[spin]\nmode='collinear'\nn_up=3\nn_down=3\n\
[scf]\nnbands=6\nmax_iterations=120\nstandard_threshold_ha=1e-13\nverify='fixed_point'\n\
[output]\nforces=true\nstress=true\n{hubbard_block}\n"
        );
        let input = dir.join(format!("{tag}.toml"));
        let out = dir.join(format!("out-{tag}"));
        fs::write(&input, toml).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        for (key, _) in
            std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_") && k != "BAANDI_TEST_TMP")
        {
            cmd.env_remove(key);
        }
        let status = cmd
            .current_dir(&dir)
            .args([
                "run",
                input.to_str().unwrap(),
                "--output-dir",
                out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            status.status.success(),
            "{tag} failed:\n{}\n{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
        serde_json::from_str(&fs::read_to_string(out.join("results.json")).unwrap()).unwrap()
    };

    let r_off = run_case("off", "");
    let r_u0 = run_case(
        "u0",
        "[hubbard]\nprojector='ortho-atomic'\n[[hubbard.site]]\nspecies='M'\nshell='3D'\nu_ha=0.0\n",
    );
    assert!(
        r_u0["stress"]["per_term"].get("hubbard").is_none(),
        "U=0 must omit stress.per_term.hubbard"
    );
    assert!(
        r_u0["forces"]["per_term"].get("hubbard").is_none(),
        "U=0 must omit forces.per_term.hubbard"
    );
    assert_eq!(r_u0["stress"]["values"], r_off["stress"]["values"]);
    assert_eq!(r_u0["forces"]["values"], r_off["forces"]["values"]);

    for kind in ["atomic", "ortho-atomic"] {
        let r = run_case(
            kind,
            &format!(
                "[hubbard]\nprojector='{kind}'\n[[hubbard.site]]\nspecies='M'\nshell='3D'\nu_ha=0.18\n"
            ),
        );
        assert_eq!(r["stress"]["status"], "available");
        assert!(
            r["stress"]["per_term"].get("hubbard").is_some(),
            "{kind}: active-U must emit stress.per_term.hubbard"
        );
        assert!(
            r["forces"]["per_term"].get("hubbard").is_some(),
            "{kind}: active-U must emit forces.per_term.hubbard"
        );
        let asym = r["stress"]["antisymmetric_norm_ha_bohr3"].as_f64().unwrap();
        assert!(asym <= 1e-12, "{kind}: antisymmetric_norm={asym:e} > 1e-12");
    }

    let _ = fs::remove_dir_all(&dir);
}
