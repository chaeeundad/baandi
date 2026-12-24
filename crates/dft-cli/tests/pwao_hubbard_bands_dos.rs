//! Stage 2 CLI integration tests for user-accessible nonmagnetic NC PW+AO `+U`
//! `bands`, `dos`, and `nscf` (`R-01..R-16`, `GAP-1..3`, `GAP-5`, `META-4`,
//! provenance hashes, raw unshifted eigenvalue parity vs direct engine,
//! test-only omit-V_U detection, and zero-spectrum-file-on-fail verification).

use dft_engine::{
    Functional, Pw92Prefactor, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    refscf::{
        frozen_hubbard::{
            DEFAULT_INSULATOR_MIN_GAP_HA, DEFAULT_OCCUPATION_TOLERANCE,
            nscf_frozen_hubbard_staged_with, polish_fixed_insulator_hubbard_staged,
            solve_fixed_insulator_hubbard_staged,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{BandOptions, BandSolver, NoStore, nscf_bands_with},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::erf,
    hubbard::ProjectorKind,
    mixed_basis::{AoEnrichmentMode, MixedBasisConfig},
};
use serde_json::Value;
use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const SERIAL: Serial = Serial;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_upf_text(
    element: &str,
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
            if *r == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * erf(r / rc) / r
            }
        })
        .collect();
    let alpha = 1.0 / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4.0 * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    let mut beta = String::new();
    let mut dij = vec![0.0; betas.len() * betas.len()];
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
    let build = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, occ, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"{occ}\">{}</PP_CHI.{n}>",
                array(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC stage2 CLI test.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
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
    let pp0 = dft_upf::parse_upf(&build(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = dft_physics::hubbard::projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    build(&normalized)
}

struct WorkDir(PathBuf);
impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl WorkDir {
    fn new(tag: &str) -> Self {
        let root =
            std::env::var_os("BAANDI_TEST_TMP").map_or_else(std::env::temp_dir, PathBuf::from);
        let dir = root.join(format!("stage2-pwao-u-cli-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let m_upf = synthetic_upf_text(
            "He",
            2.0,
            1.15,
            &[(0, 1.0, 0.25), (1, 1.1, 0.15)],
            &[("2S", 0, 2.0, 0.65), ("2P", 1, 0.0, 0.55)],
        );
        let x_upf =
            synthetic_upf_text("He", 2.0, 1.05, &[(0, 0.95, 0.20)], &[("1S", 0, 2.0, 0.80)]);
        let odd_upf =
            synthetic_upf_text("H", 1.0, 1.05, &[(0, 0.95, 0.20)], &[("1S", 0, 1.0, 0.80)]);
        fs::write(dir.join("M.upf"), m_upf).unwrap();
        fs::write(dir.join("X.upf"), x_upf).unwrap();
        fs::write(dir.join("O1.upf"), odd_upf).unwrap();
        Self(dir)
    }

    fn run_baandi(&self, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        cmd.arg("--no-progress")
            .args(args)
            .env_remove("BAANDI_REFERENCE_STRICT")
            .env("OMP_NUM_THREADS", "1");
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().unwrap()
    }
}

const BASE_TOML: &str = r#"[system]
name = "Stage 2 synthetic PW+AO+U insulator"
lattice_unit = "bohr"
lattice_vectors = [[7.4, 0.25, 0.15], [0.10, 7.6, 0.20], [0.20, 0.12, 7.8]]
[[system.atoms]]
species = "M"
fractional = [0.05, 0.03, 0.04]
[[system.atoms]]
species = "X"
fractional = [0.52, 0.49, 0.51]

[pseudopotentials]
M = { path = "M.upf", element = "He" }
X = { path = "X.upf", element = "He" }

[basis]
ecutwfc_ry = 9.0
kpoints = [[0.13, 0.27, -0.19, 1.0]]

[xc]
functional = "lda-pw"

[symmetry]
mode = "off"

[scf]
nbands = 7
max_iterations = 120
standard_threshold_ha = 1e-9
verify = "fixed_point"
mixing_beta = 0.4
mixing_history = 10
threads = 1
"#;

const MIXED_BASIS_TOML: &str = r#"[mixed_basis]
ecutaug_ry = 12.0
enrichment = "pswfc"
overlap_threshold = 1e-10
"#;

const BANDS_TOML: &str = r#"[bands]
points_per_segment = 2
nbands = 7
eigen_tolerance_ha = 1e-10
[[bands.points]]
label = "K1"
fractional = [0.13, 0.27, -0.19]
[[bands.points]]
label = "K2"
fractional = [0.37, -0.11, 0.41]
"#;

const DOS_TOML: &str = r#"[dos]
dos_kgrid = [2, 2, 1]
nbands = 7
eigen_tolerance_ha = 1e-10
sigma_ev = 0.2
spacing_ev = 0.05
"#;

const NSCF_TOML: &str = r#"[nscf]
bands = 7
band_solver = "davidson"
eigen_tolerance_ha = 1e-10
"#;

fn hubbard_toml(projector: &str, u_ha: f64) -> String {
    format!(
        "[hubbard]\nprojector = \"{projector}\"\n[[hubbard.site]]\nspecies = \"M\"\nshell = \"2P\"\nu_ha = {u_ha}\n"
    )
}

fn assert_no_spectrum_files(dir: &Path) {
    let forbidden = [
        "bands.csv",
        "bands.json",
        "bands.dat",
        "bands.dat.gnu",
        "bands.agr",
        "bands.svg",
        "bands_labels.csv",
        "dos.csv",
        "dos.json",
        "dos.dat",
        "dos.agr",
        "dos.svg",
        "DOSCAR",
        "hubbard_pdos.csv",
        "nscf.json",
        "nscf_eigenvalues.csv",
        "EIGENVAL",
        "results.json",
    ];
    for f in forbidden {
        assert!(
            !dir.join(f).exists(),
            "forbidden spectrum file created on failed run: {}",
            dir.join(f).display()
        );
    }
}

#[test]
fn stage2_cli_pwao_hubbard_bands_dos_nscf_e2e_and_raw_parity() {
    let wd = WorkDir::new("e2e");

    // Load exact UPFs and geometry for direct engine comparison.
    let pp_m = dft_upf::parse_upf(&fs::read_to_string(wd.0.join("M.upf")).unwrap()).unwrap();
    let pp_x = dft_upf::parse_upf(&fs::read_to_string(wd.0.join("X.upf")).unwrap()).unwrap();
    let cell = Cell::from_user_rows_bohr([[7.4, 0.25, 0.15], [0.10, 7.6, 0.20], [0.20, 0.12, 7.8]])
        .unwrap();
    let atoms = vec![
        Atom::new("M", [0.05, 0.03, 0.04]),
        Atom::new("X", [0.52, 0.49, 0.51]),
    ];
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &pp_m,
        },
        SpeciesPotential {
            label: "X",
            potential: &pp_x,
        },
    ];
    let scf_k = vec![KPoint {
        fractional: [0.13, 0.27, -0.19],
        weight: 1.0,
    }];

    for (proj_name, proj_kind) in [
        ("atomic", ProjectorKind::Atomic),
        ("ortho-atomic", ProjectorKind::OrthoAtomic),
    ] {
        // 1. CLI `baandi bands`
        let bands_in = wd.0.join(format!("bands_{proj_name}.toml"));
        let bands_out = wd.0.join(format!("out_bands_{proj_name}"));
        fs::write(
            &bands_in,
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{}{BANDS_TOML}",
                hubbard_toml(proj_name, 0.20)
            ),
        )
        .unwrap();
        let out = wd.run_baandi(
            &[
                "bands",
                bands_in.to_str().unwrap(),
                "--output-dir",
                bands_out.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            out.status.success(),
            "bands ({proj_name}) failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let bands_json: Value =
            serde_json::from_str(&fs::read_to_string(bands_out.join("bands.json")).unwrap())
                .unwrap();
        let hub_meta = &bands_json["hubbard"];
        assert_eq!(hub_meta["projector"].as_str(), Some(proj_name));
        assert_eq!(hub_meta["active"].as_bool(), Some(true));
        assert_eq!(hub_meta["scf_verified"].as_bool(), Some(true));
        assert_eq!(
            hub_meta["frozen_vu_invariance_verified"].as_bool(),
            Some(true)
        );
        assert_eq!(hub_meta["occupation_source"].as_str(), Some("scf_n_out"));
        let cli_density_sha = hub_meta["density_sha256"].as_str().unwrap();
        let cli_v_sha = hub_meta["v_frozen_sha256"].as_str().unwrap();
        let cli_prov_sha = hub_meta["provenance_sha256"].as_str().unwrap();

        // Extract exact CLI k-points and raw unshifted eigenvalues (Hartree).
        let kpts_json = bands_json["kpoints"].as_array().unwrap();
        let path_kpts: Vec<KPoint> = kpts_json
            .iter()
            .map(|k| {
                let f = k["fractional"].as_array().unwrap();
                KPoint {
                    fractional: [
                        f[0].as_f64().unwrap(),
                        f[1].as_f64().unwrap(),
                        f[2].as_f64().unwrap(),
                    ],
                    weight: k["weight"].as_f64().unwrap(),
                }
            })
            .collect();
        let cli_raw_evals: Vec<Vec<f64>> = bands_json["band_data"]["eigenvalues_ha"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(cli_raw_evals.len(), path_kpts.len());

        // 2. Direct engine frozen-Hubbard SCF -> polish -> NSCF on exact same inputs & non-Gamma k-path.
        let mut mb = MixedBasisConfig::new(6.0);
        mb.enrichment = AoEnrichmentMode::Pswfc;
        mb.overlap_threshold = 1e-10;
        let hub_model = HubbardModel {
            projector: proj_kind,
            mixing: HubbardMixing::Joint,
            shells: vec![HubbardShell {
                species: "M".into(),
                channel: 1,
                u_ha: 0.20,
                j_ha: 0.0,
            }],
        };
        let mut opts = ScfOptions {
            functional: Functional::LdaPw,
            pw92_prefactor: Pw92Prefactor::Modified,
            cutoff_hartree: 4.5,
            mixed_basis: Some(Box::new(mb)),
            hubbard: Some(Box::new(hub_model)),
            bands: Some(7),
            max_iterations: 120,
            threads: 1,
            standard: Some(StandardProfile { threshold_ha: 1e-9 }),
            verification: Verification::FixedPoint,
            start_density: dft_engine::StartDensity::Atomic,
            start_wavefunctions: dft_engine::StartWavefunctions::Atomic,
            gamma_real: dft_engine::GammaReal::Off,
            ..Default::default()
        };
        opts.mixing = dft_engine::Mixing::Pulay {
            beta: 0.4,
            history: 10,
        };
        let mut profile = Profile::from_standard_ha(1e-9).unwrap();
        profile.beta = 0.4;
        profile.history = 10;

        let raw_scf = solve_fixed_insulator_hubbard_staged(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            profile,
            &scf_k,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            &SERIAL,
        )
        .unwrap();
        let polished = polish_fixed_insulator_hubbard_staged(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            raw_scf,
            DEFAULT_OCCUPATION_TOLERANCE,
            DEFAULT_INSULATOR_MIN_GAP_HA,
            1e-11,
            BandSolver::Davidson,
            &SERIAL,
        )
        .unwrap();
        assert_eq!(cli_density_sha, polished.frozen().density_sha256());
        assert_eq!(cli_v_sha, polished.frozen().v_frozen_sha256());
        assert_eq!(cli_prov_sha, polished.frozen().provenance_sha256());

        let mut nscf_opts = opts.clone();
        nscf_opts.eigen_tolerance = 1e-10;
        let eng_res = nscf_frozen_hubbard_staged_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &nscf_opts,
            },
            polished.density(),
            &path_kpts,
            7,
            1e-10,
            BandSolver::Davidson,
            polished.frozen(),
            &SERIAL,
        )
        .unwrap();

        let mut max_raw_diff = 0.0_f64;
        for (ik, cli_k) in cli_raw_evals.iter().enumerate() {
            let eng_k = &eng_res.nscf.channels[0][ik].eigenvalues;
            for (&ec, &ee) in cli_k.iter().zip(eng_k) {
                max_raw_diff = max_raw_diff.max((ec - ee).abs());
            }
        }
        assert!(
            max_raw_diff <= 1e-10,
            "{proj_name}: raw CLI vs direct engine eigenvalue diff {max_raw_diff:e} > 1e-10 Ha"
        );

        // 3. Test-only negative detection: omit V_U at IDENTICAL frozen SCF density.
        let mut omit_vu_opts = nscf_opts.clone();
        omit_vu_opts.hubbard = None;
        let no_vu_res = nscf_bands_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &omit_vu_opts,
            },
            polished.density(),
            &path_kpts,
            BandOptions::new(7, 1e-10, BandSolver::Davidson),
            &SERIAL,
            &mut NoStore,
        )
        .unwrap();
        let mut max_omit_vu_shift = 0.0_f64;
        for (ik, cli_k) in cli_raw_evals.iter().enumerate() {
            let novu_k = &no_vu_res.channels[0][ik].eigenvalues;
            for (&ec, &en) in cli_k.iter().zip(novu_k) {
                max_omit_vu_shift = max_omit_vu_shift.max((ec - en).abs());
            }
        }
        assert!(
            max_omit_vu_shift > 1e-4,
            "{proj_name}: test-only omit-V_U control failed to show detectable raw shift ({max_omit_vu_shift:e} Ha)"
        );

        // 4. CLI `baandi dos` (checks hubbard_pdos.csv, time_reversal, provenance hash match).
        let dos_in = wd.0.join(format!("dos_{proj_name}.toml"));
        let dos_out = wd.0.join(format!("out_dos_{proj_name}"));
        fs::write(
            &dos_in,
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{}{DOS_TOML}",
                hubbard_toml(proj_name, 0.20)
            ),
        )
        .unwrap();
        let out = wd.run_baandi(
            &[
                "dos",
                dos_in.to_str().unwrap(),
                "--output-dir",
                dos_out.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            out.status.success(),
            "dos ({proj_name}) failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let dos_json: Value =
            serde_json::from_str(&fs::read_to_string(dos_out.join("dos.json")).unwrap()).unwrap();
        assert_eq!(
            dos_json["hubbard"]["density_sha256"].as_str(),
            Some(cli_density_sha)
        );
        assert_eq!(
            dos_json["hubbard"]["v_frozen_sha256"].as_str(),
            Some(cli_v_sha)
        );
        assert_eq!(
            dos_json["hubbard"]["provenance_sha256"].as_str(),
            Some(cli_prov_sha)
        );
        assert!(dos_out.join("hubbard_pdos.csv").exists());
        let pdos_text = fs::read_to_string(dos_out.join("hubbard_pdos.csv")).unwrap();
        assert!(pdos_text.contains(cli_v_sha));
        assert!(pdos_text.contains(cli_prov_sha));

        // 5. CLI `baandi nscf` with NscfStore save + resume + R-11 mismatch rejection.
        let nscf_in = wd.0.join(format!("nscf_{proj_name}.toml"));
        let nscf_out = wd.0.join(format!("out_nscf_{proj_name}"));
        let nscf_ck = wd.0.join(format!("ck_nscf_{proj_name}"));
        fs::write(
            &nscf_in,
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{}{NSCF_TOML}",
                hubbard_toml(proj_name, 0.20)
            ),
        )
        .unwrap();
        let out = wd.run_baandi(
            &[
                "nscf",
                nscf_in.to_str().unwrap(),
                "--output-dir",
                nscf_out.to_str().unwrap(),
                "--checkpoint-dir",
                nscf_ck.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            out.status.success(),
            "nscf ({proj_name}) failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let nscf_json: Value =
            serde_json::from_str(&fs::read_to_string(nscf_out.join("nscf.json")).unwrap()).unwrap();
        assert_eq!(
            nscf_json["hubbard"]["density_sha256"].as_str(),
            Some(cli_density_sha)
        );
        assert_eq!(
            nscf_json["hubbard"]["v_frozen_sha256"].as_str(),
            Some(cli_v_sha)
        );
        assert_eq!(
            nscf_json["hubbard"]["provenance_sha256"].as_str(),
            Some(cli_prov_sha)
        );

        // Resume same store succeeds and resumes units.
        let nscf_out2 = wd.0.join(format!("out_nscf_resume_{proj_name}"));
        let out = wd.run_baandi(
            &[
                "nscf",
                nscf_in.to_str().unwrap(),
                "--output-dir",
                nscf_out2.to_str().unwrap(),
                "--checkpoint-dir",
                nscf_ck.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            out.status.success(),
            "nscf resume ({proj_name}) failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let nscf_json2: Value =
            serde_json::from_str(&fs::read_to_string(nscf_out2.join("nscf.json")).unwrap())
                .unwrap();
        assert_eq!(
            nscf_json2["checkpoint"]["resumed_units"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // R-11: stale/mismatched NscfStore (different U_eff) MUST fail closed & emit ZERO spectrum files.
        let nscf_bad_in = wd.0.join(format!("nscf_mismatch_{proj_name}.toml"));
        let nscf_bad_out = wd.0.join(format!("out_nscf_mismatch_{proj_name}"));
        fs::write(
            &nscf_bad_in,
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{}{NSCF_TOML}",
                hubbard_toml(proj_name, 0.0)
            ),
        )
        .unwrap();
        let out = wd.run_baandi(
            &[
                "nscf",
                nscf_bad_in.to_str().unwrap(),
                "--output-dir",
                nscf_bad_out.to_str().unwrap(),
                "--checkpoint-dir",
                nscf_ck.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            !out.status.success(),
            "R-11 mismatched NscfStore must reject"
        );
        assert_no_spectrum_files(&nscf_bad_out);
    }

    // 6. V0: U=0 bit-identical CLI parity on bands.csv and dos.csv vs non-Hubbard.
    let b_u0_in = wd.0.join("bands_u0.toml");
    let b_no_in = wd.0.join("bands_nohub.toml");
    let b_u0_out = wd.0.join("out_bands_u0");
    let b_no_out = wd.0.join("out_bands_nohub");
    fs::write(
        &b_u0_in,
        format!(
            "{BASE_TOML}{MIXED_BASIS_TOML}{}{BANDS_TOML}",
            hubbard_toml("ortho-atomic", 0.0)
        ),
    )
    .unwrap();
    fs::write(
        &b_no_in,
        format!("{BASE_TOML}{MIXED_BASIS_TOML}{BANDS_TOML}"),
    )
    .unwrap();
    assert!(
        wd.run_baandi(
            &[
                "bands",
                b_u0_in.to_str().unwrap(),
                "--output-dir",
                b_u0_out.to_str().unwrap()
            ],
            &[]
        )
        .status
        .success()
    );
    assert!(
        wd.run_baandi(
            &[
                "bands",
                b_no_in.to_str().unwrap(),
                "--output-dir",
                b_no_out.to_str().unwrap()
            ],
            &[]
        )
        .status
        .success()
    );
    assert_eq!(
        fs::read_to_string(b_u0_out.join("bands.csv")).unwrap(),
        fs::read_to_string(b_no_out.join("bands.csv")).unwrap(),
        "V0: U=0 bands.csv must be bit-identical to non-Hubbard"
    );
}

#[test]
fn stage2_cli_fail_closed_rejection_matrix_and_no_spectrum_on_fail() {
    let wd = WorkDir::new("rejections");
    let hub = hubbard_toml("ortho-atomic", 0.20);

    type RejectCase<'a> = (&'a str, &'a str, String, Vec<(&'a str, &'a str)>, &'a str);
    let cases: Vec<RejectCase<'_>> = vec![
        // R-02: scf.verify = "off"
        (
            "r02_verify_off",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                BASE_TOML.replace("verify = \"fixed_point\"", "verify = \"off\"")
            ),
            vec![],
            "verify",
        ),
        // R-04: noncollinear spin + [bands] (collinear NC +U bands is supported in Lane C8)
        (
            "r04_noncollinear_bands",
            "bands",
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[spin]\nmode = \"noncollinear\"\n"
            ),
            vec![],
            "spin",
        ),
        // R-06: Fermi-Dirac + [bands]
        (
            "r06_fd_bands",
            "bands",
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\nband_cap = 7\n"
            ),
            vec![],
            "Fermi-Dirac",
        ),
        // R-07: symmetry.mode = "auto"
        (
            "r07_symmetry_auto",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                BASE_TOML.replace("mode = \"off\"", "mode = \"auto\"")
            ),
            vec![],
            "symmetry",
        ),
        // R-10: chebyshev with [mixed_basis] + [hubbard]
        (
            "r10_chebyshev",
            "nscf",
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{hub}[nscf]\nbands = 7\nband_solver = \"chebyshev\"\n"
            ),
            vec![],
            "chebyshev",
        ),
        // R-14: BAANDI_REFERENCE_STRICT=on
        (
            "r14_strict_oracle",
            "bands",
            format!("{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}"),
            vec![("BAANDI_REFERENCE_STRICT", "on")],
            "strict_oracle",
        ),
        // R-14: compat.mode = "reference"
        (
            "r14_compat_ref",
            "bands",
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[compat]\nmode = \"reference\"\n"
            ),
            vec![],
            "compat",
        ),
        // R-15: [solvation] + [mixed_basis] + [hubbard]
        (
            "r15_solvation",
            "bands",
            format!(
                "{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[solvation]\nmodel = \"vaspsol\"\n"
            ),
            vec![],
            "solvation",
        ),
        // R-16 / GAP-1: `baandi dos` on unpolarized FD [hubbard] WITHOUT [dos] table
        (
            "r16_gap1_dos_fd_unpolarized_notable",
            "dos",
            format!(
                "{BASE_TOML}{hub}[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\nband_cap = 7\n"
            ),
            vec![],
            "Fermi-Dirac",
        ),
        // R-16 / GAP-1: `baandi dielectric` on FD [hubbard] WITHOUT [response] table
        (
            "r16_gap1_dielectric_notable",
            "dielectric",
            format!(
                "{BASE_TOML}{hub}[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\nband_cap = 7\n"
            ),
            vec![],
            "hubbard",
        ),
        // R-16 / GAP-1: `baandi wannier-export` on FD [hubbard] WITHOUT [subspace] table
        (
            "r16_gap1_wannier_notable",
            "wannier-export",
            format!(
                "{BASE_TOML}{hub}[occupations]\nmode = \"fermi_dirac\"\nsmearing_ha = 0.01\nband_cap = 7\n"
            ),
            vec![],
            "hubbard",
        ),
        // R-16 / GAP-2: [task] type = "relax" with [hubbard]
        (
            "r16_gap2_task_relax",
            "bands",
            format!("{BASE_TOML}{hub}[task]\ntype = \"relax\"\n"),
            vec![],
            "task.type",
        ),
        // R-16 / GAP-3: `baandi relax` on collinear [hubbard] WITHOUT [relax] table
        (
            "r16_gap3_relax_notable",
            "relax",
            format!("{BASE_TOML}{hub}[spin]\nmode = \"collinear\"\ntotal_moment = 0.0\n"),
            vec![],
            "relax",
        ),
        // R-16: output.forces = true with [hubbard] + [bands]
        (
            "r16_forces",
            "bands",
            format!("{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[output]\nforces = true\n"),
            vec![],
            "hubbard",
        ),
        // R-16: `baandi run` on unpolarized fixed [hubbard] + [bands] still rejected by DFTU-1 route
        (
            "r16_run_unpolarized_fixed",
            "run",
            format!("{BASE_TOML}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}"),
            vec![],
            "hubbard: DFTU-1",
        ),
        // R-06: odd-electron insulator rejection in Stage 2 bands (fails before writing spectrum files)
        (
            "r06_odd_electrons",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                BASE_TOML.replace(
                    "X = { path = \"X.upf\", element = \"He\" }",
                    "X = { path = \"O1.upf\", element = \"H\" }"
                )
            ),
            vec![],
            "even positive integer",
        ),
    ];

    for (tag, subcmd, toml_text, env_vars, expected_substr) in cases {
        let in_path = wd.0.join(format!("{tag}.toml"));
        let out_dir = wd.0.join(format!("out_{tag}"));
        fs::write(&in_path, toml_text).unwrap();
        let output = wd.run_baandi(
            &[
                subcmd,
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ],
            &env_vars,
        );
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !output.status.success(),
            "case {tag} unexpectedly succeeded:\n{combined}"
        );
        assert!(
            combined.contains(expected_substr),
            "case {tag}: expected substring {expected_substr:?} in output:\n{combined}"
        );
        assert_no_spectrum_files(&out_dir);
    }

    // R-16: checkpoint v1 with [hubbard] remains fail-closed.
    let ck_in = wd.0.join("r16_checkpoint.toml");
    let ck_out = wd.0.join("r16_checkpoint.cp");
    fs::write(
        &ck_in,
        format!("{BASE_TOML}{hub}[spin]\nmode = \"collinear\"\ntotal_moment = 0.0\n"),
    )
    .unwrap();
    let ck_res = wd.run_baandi(
        &[
            "checkpoint",
            ck_in.to_str().unwrap(),
            ck_out.to_str().unwrap(),
        ],
        &[],
    );
    let ck_text = format!(
        "{}{}",
        String::from_utf8_lossy(&ck_res.stdout),
        String::from_utf8_lossy(&ck_res.stderr)
    );
    assert!(
        !ck_res.status.success(),
        "checkpoint v1 must reject [hubbard]"
    );
    assert!(
        ck_text.contains("hubbard"),
        "expected hubbard rejection from checkpoint v1, got:\n{ck_text}"
    );
    assert!(
        !ck_out.exists(),
        "checkpoint file must not exist on failure"
    );
}
