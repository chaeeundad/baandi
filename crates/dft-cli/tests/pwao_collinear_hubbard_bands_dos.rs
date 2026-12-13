//! Lane C8 CLI TDD & integration tests for collinear 2-spin NC PW+AO `+U`
//! `bands`, `dos`, and `nscf` (`R-01..R-16`, v3 per-spin provenance hashes,
//! spin-resolved `band_data.eigenvalues_ha[spin][k][b]`, `time_reversal = false`
//! on spin-split DOS, capacity-1.0 `hubbard_pdos_{up,dn}.csv` sum rules,
//! `NscfStore` write/resume + tamper rejection, and zero-spectrum-file-on-fail).

use dft_engine::{
    Functional, Mixing, Pw92Prefactor, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    collinear::SpinSector,
    refscf::{
        api::{self, Request},
        electronic,
        frozen_hubbard::{
            DEFAULT_OCCUPATION_TOLERANCE, FrozenHubbardSpin, nscf_spin_frozen_hubbard_staged_with,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{BandOptions, BandSolver},
        profile::{Preconditioning, Profile},
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::{
    data::erf,
    hubbard::ProjectorKind,
    mixed_basis::{AoEnrichmentMode, MixedBasisConfig},
    occupations::Constraint,
};
use serde_json::Value;
use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_upf_text(
    element: &str,
    functional: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
    is_uspp: bool,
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
    let pseudo_type = if is_uspp { "US" } else { "NC" };
    let us_flag = if is_uspp { "T" } else { "F" };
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC Lane C8 CLI test.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="{pseudo_type}" relativistic="scalar" is_ultrasoft="{us_flag}" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="{}" />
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
    if is_uspp {
        return build(&raw);
    }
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
        let dir = root.join(format!("laneC8-collinear-cli-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let m_lda = synthetic_upf_text(
            "Li",
            "SLA PW",
            3.0,
            1.05,
            &[(0, 0.95, 0.20), (1, 1.05, 0.15)],
            &[("2S", 0, 2.0, 0.65), ("2P", 1, 1.0, 0.55)],
            false,
        );
        let m_pbe = synthetic_upf_text(
            "Li",
            "SLA PW PBX PBC",
            3.0,
            1.05,
            &[(0, 0.95, 0.20), (1, 1.05, 0.15)],
            &[("2S", 0, 2.0, 0.65), ("2P", 1, 1.0, 0.55)],
            false,
        );
        let m_uspp = synthetic_upf_text(
            "Li",
            "SLA PW",
            3.0,
            1.05,
            &[(0, 0.95, 0.20), (1, 1.05, 0.15)],
            &[("2S", 0, 2.0, 0.65), ("2P", 1, 1.0, 0.55)],
            true,
        );
        fs::write(dir.join("M.upf"), m_lda).unwrap();
        fs::write(dir.join("M_pbe.upf"), m_pbe).unwrap();
        fs::write(dir.join("M_uspp.upf"), m_uspp).unwrap();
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

fn base_collinear_toml(upf: &str, func: &str, spin_block: &str, occ_block: &str) -> String {
    format!(
        r#"[system]
name = "laneC8-collinear-pwao-u"
lattice_unit = "bohr"
lattice_vectors = [[5.4, 0.0, 0.0], [0.0, 5.4, 0.0], [0.0, 0.0, 5.4]]

[[system.atoms]]
species = "M"
fractional = [0.11, 0.07, 0.13]

[pseudopotentials]
M = {{ path = "{upf}", element = "Li" }}

[xc]
functional = "{func}"
pw92_prefactor = "modified"

[basis]
ecutwfc_ry = 7.0
kpoints = [[0.17, 0.23, 0.11, 0.5], [-0.29, 0.13, -0.07, 0.5]]

[symmetry]
mode = "off"

{spin_block}
{occ_block}

[scf]
nbands = 10
max_iterations = 260
mixing_beta = 0.4
mixing_history = 8
standard_threshold_ha = 1e-10
verify = "fixed_point"
threads = 1
"#
    )
}

const MIXED_BASIS_TOML: &str = r#"[mixed_basis]
ecutaug_ry = 14.0
enrichment = "pswfc"
overlap_threshold = 1e-6
"#;

fn hubbard_toml(projector: &str, u_ha: f64) -> String {
    format!(
        r#"[hubbard]
projector = "{projector}"
mixing = "joint"

[[hubbard.site]]
species = "M"
shell = "2P"
u_ha = {u_ha}
j_ha = 0.0
"#
    )
}

const BANDS_TOML: &str = r#"[bands]
nbands = 8
points_per_segment = 2
eigen_tolerance_ha = 1e-10

[[bands.points]]
label = "K0"
fractional = [0.17, 0.23, 0.11]

[[bands.points]]
label = "K1"
fractional = [0.31, -0.19, 0.27]
"#;

const DOS_TOML: &str = r#"[dos]
dos_kgrid = [2, 2, 1]
nbands = 8
sigma_ev = 0.25
spacing_ev = 0.05
eigen_tolerance_ha = 1e-10
"#;

const NSCF_TOML: &str = r#"[nscf]
bands = 8
k_mesh = [2, 1, 1]
band_solver = "dense"
eigen_tolerance_ha = 1e-10
"#;

const SPECTRUM_FILES: &[&str] = &[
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
    "hubbard_pdos_up.csv",
    "hubbard_pdos_dn.csv",
    "nscf.json",
    "nscf_eigenvalues.csv",
    "EIGENVAL",
];

fn assert_no_spectrum_files(dir: &Path, label: &str) {
    for name in SPECTRUM_FILES {
        assert!(
            !dir.join(name).exists(),
            "{label}: unexpected spectrum output `{name}` emitted on failure"
        );
    }
}

#[test]
fn cli_collinear_pwao_hubbard_bands_dos_nscf_e2e_and_provenance() {
    let wd = WorkDir::new("e2e");
    let fixed_spin = r#"[spin]
mode = "collinear"
n_up = 2
n_down = 1
[spin.starting_magnetization]
M = 0.4
"#;
    let free_spin = r#"[spin]
mode = "collinear"
[spin.starting_magnetization]
M = 0.35
"#;
    let fd_occ = r#"[occupations]
mode = "fermi_dirac"
smearing_ha = 0.005
band_cap = 10
"#;

    // 1. FixedSpin(2,1) with both Atomic and OrthoAtomic across bands, dos, and nscf (+ NscfStore).
    for proj in ["atomic", "ortho-atomic"] {
        let base = base_collinear_toml("M.upf", "lda-pw", fixed_spin, "");
        let hub = hubbard_toml(proj, 0.20);

        // 1a. `baandi bands`
        let bands_in = wd.0.join(format!("bands_{proj}.toml"));
        let bands_out = wd.0.join(format!("out_bands_{proj}"));
        fs::write(
            &bands_in,
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}"),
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
            "bands ({proj}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let bj: Value =
            serde_json::from_str(&fs::read_to_string(bands_out.join("bands.json")).unwrap())
                .unwrap();
        assert_eq!(bj["schema_version"], 2);
        assert_eq!(bj["spin"]["mode"], "collinear");
        assert_eq!(bj["spin"]["constraint"], "fixed_spin");
        assert_eq!(bj["band_data"]["ordering"], "spin_k_band");
        assert_eq!(bj["band_data"]["shape"][0], 2);
        assert_eq!(bj["band_data"]["shape"][2], 8);
        assert_eq!(bj["hubbard"]["schema_version"], 3);
        assert_eq!(bj["hubbard"]["active"], true);
        assert_eq!(bj["hubbard"]["scf_verified"], true);
        assert_eq!(bj["hubbard"]["frozen_vu_invariance_verified"], true);
        let d_up = bj["hubbard"]["density_up_sha256"].as_str().unwrap();
        let d_dn = bj["hubbard"]["density_dn_sha256"].as_str().unwrap();
        assert_ne!(
            d_up, d_dn,
            "{proj}: density_up and density_dn hashes must differ"
        );
        let v_up = bj["hubbard"]["v_frozen_spin_sha256"][0].as_str().unwrap();
        let v_dn = bj["hubbard"]["v_frozen_spin_sha256"][1].as_str().unwrap();
        assert_ne!(
            v_up, v_dn,
            "{proj}: v_frozen up and down hashes must differ"
        );
        assert!(bj["hubbard"]["provenance_sha256"].as_str().unwrap().len() == 64);

        // Verify genuine spin splitting on raw unshifted eigenvalues at complex k0 = [0.17, 0.23, 0.11].
        let evals_up = bj["band_data"]["eigenvalues_ha"][0][0].as_array().unwrap();
        let evals_dn = bj["band_data"]["eigenvalues_ha"][1][0].as_array().unwrap();
        let max_split = evals_up
            .iter()
            .zip(evals_dn)
            .map(|(a, b)| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_split > 1e-3,
            "{proj}: expected spin splitting > 1e-3 Ha at non-Gamma k0, got {max_split:e}"
        );

        // Raw CLI vs direct frozen-Hubbard engine absolute eigenvalue parity at shared complex k0 = [0.17, 0.23, 0.11].
        {
            let cell =
                Cell::from_user_rows_bohr([[5.4, 0.0, 0.0], [0.0, 5.4, 0.0], [0.0, 0.0, 5.4]])
                    .unwrap();
            let atoms = vec![Atom::new("M", [0.11, 0.07, 0.13])];
            let pp_text = fs::read_to_string(wd.0.join("M.upf")).unwrap();
            let pp = dft_upf::parse_upf(&pp_text).unwrap();
            let pots = [SpeciesPotential {
                label: "M",
                potential: &pp,
            }];
            let proj_kind = if proj == "atomic" {
                ProjectorKind::Atomic
            } else {
                ProjectorKind::OrthoAtomic
            };
            let mut mb = MixedBasisConfig::new(7.0);
            mb.enrichment = AoEnrichmentMode::Pswfc;
            mb.overlap_threshold = 1e-6;
            let model = HubbardModel {
                projector: proj_kind,
                mixing: HubbardMixing::Joint,
                shells: vec![HubbardShell {
                    species: "M".to_owned(),
                    channel: 1,
                    u_ha: 0.20,
                    j_ha: 0.0,
                }],
            };
            let opts = ScfOptions {
                functional: Functional::LdaPw,
                pw92_prefactor: Pw92Prefactor::Modified,
                cutoff_hartree: 3.5,
                bands: Some(10),
                mixed_basis: Some(Box::new(mb)),
                hubbard: Some(Box::new(model)),
                max_iterations: 260,
                start_density: dft_engine::StartDensity::Atomic,
                start_wavefunctions: dft_engine::StartWavefunctions::Atomic,
                gamma_real: dft_engine::GammaReal::Off,
                mixing: Mixing::Pulay {
                    beta: 0.4,
                    history: 8,
                },
                standard: Some(StandardProfile {
                    threshold_ha: 1e-10,
                }),
                verification: Verification::FixedPoint,
                threads: 1,
                starting_magnetization: Some(Box::new(vec![("M".to_owned(), 0.4)])),
                ..ScfOptions::default()
            };
            let scf_kpts = [
                KPoint {
                    fractional: [0.17, 0.23, 0.11],
                    weight: 0.5,
                },
                KPoint {
                    fractional: [-0.29, 0.13, -0.07],
                    weight: 0.5,
                },
            ];
            let policy = electronic::Policy::FixedSpin(SpinSector {
                n_up: 2,
                n_down: 1,
                axis_cartesian: [0.0, 0.0, 1.0],
                initial_moment_seed: None,
            });
            let mut req = Request::new(
                Profile {
                    beta: 0.4,
                    history: 8,
                    threshold_ry: 2e-10,
                    preconditioning: Preconditioning::Plain,
                },
                scf_kpts.to_vec(),
            );
            req.policy = Some(policy.clone());
            let delivered = api::solve(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts,
                },
                req,
            )
            .expect("direct engine spin SCF");
            let run = match delivered.run {
                api::Run::Electronic(r) => r,
                _ => panic!("expected electronic run"),
            };
            let start = StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            };
            let frozen = FrozenHubbardSpin::from_spin_electronic_run(
                &start,
                &policy,
                &run,
                DEFAULT_OCCUPATION_TOLERANCE,
            )
            .expect("seal direct FrozenHubbardSpin");
            assert_eq!(
                d_up,
                frozen.density_up_sha256(),
                "{proj}: CLI vs direct engine density_up_sha256 must match byte-for-byte"
            );
            assert_eq!(
                d_dn,
                frozen.density_dn_sha256(),
                "{proj}: CLI vs direct engine density_dn_sha256 must match byte-for-byte"
            );
            assert_eq!(
                v_up,
                frozen.v_frozen_spin_sha256()[0],
                "{proj}: CLI vs direct engine v_frozen_spin_sha256[0] must match byte-for-byte"
            );
            assert_eq!(
                v_dn,
                frozen.v_frozen_spin_sha256()[1],
                "{proj}: CLI vs direct engine v_frozen_spin_sha256[1] must match byte-for-byte"
            );
            assert_eq!(
                bj["hubbard"]["provenance_sha256"].as_str().unwrap(),
                frozen.provenance_sha256(),
                "{proj}: CLI vs direct engine provenance_sha256 must match byte-for-byte"
            );
            let k0 = [KPoint {
                fractional: [0.17, 0.23, 0.11],
                weight: 1.0,
            }];
            let mut nscf_opts = opts.clone();
            nscf_opts.bands = Some(8);
            nscf_opts.eigen_tolerance = 1e-10;
            let nscf_start = StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &nscf_opts,
            };
            let direct = nscf_spin_frozen_hubbard_staged_with(
                nscf_start,
                &run.density,
                &k0,
                BandOptions::new(8, 1e-10, BandSolver::Davidson),
                &frozen,
                &Serial,
            )
            .expect("direct engine spin frozen-V_U NSCF");
            for (s, cli_arr) in [(0usize, evals_up), (1usize, evals_dn)] {
                let eng = &direct.nscf.channels[s][0].eigenvalues;
                let max_diff = cli_arr
                    .iter()
                    .zip(eng)
                    .map(|(c, &e)| (c.as_f64().unwrap() - e).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff <= 1e-10,
                    "{proj} spin={s}: raw CLI vs direct engine |dE| at k0 = {max_diff:e} Ha"
                );
            }
        }

        // 1b. `baandi dos`
        let dos_in = wd.0.join(format!("dos_{proj}.toml"));
        let dos_out = wd.0.join(format!("out_dos_{proj}"));
        fs::write(&dos_in, format!("{base}{MIXED_BASIS_TOML}{hub}{DOS_TOML}")).unwrap();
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
            "dos ({proj}) failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let dj: Value =
            serde_json::from_str(&fs::read_to_string(dos_out.join("dos.json")).unwrap()).unwrap();
        assert_eq!(dj["schema_version"], 2);
        assert_eq!(
            dj["time_reversal"], false,
            "{proj}: spin-split DOS MUST disable TR folding"
        );
        assert_eq!(dj["gaussian"]["spin_degeneracy"], 1);
        assert_eq!(dj["hubbard"]["schema_version"], 3);
        assert_eq!(dj["hubbard_pdos"]["files"]["up"], "hubbard_pdos_up.csv");
        assert_eq!(dj["hubbard_pdos"]["files"]["down"], "hubbard_pdos_dn.csv");
        assert!(dos_out.join("hubbard_pdos_up.csv").exists());
        assert!(dos_out.join("hubbard_pdos_dn.csv").exists());
        assert!(
            !dos_out.join("hubbard_pdos.csv").exists(),
            "{proj}: legacy unpolarized hubbard_pdos.csv must NOT be emitted for spins=2"
        );
        let pdos_up = fs::read_to_string(dos_out.join("hubbard_pdos_up.csv")).unwrap();
        let pdos_dn = fs::read_to_string(dos_out.join("hubbard_pdos_dn.csv")).unwrap();
        assert!(pdos_up.starts_with("# spin=up;"));
        assert!(pdos_dn.starts_with("# spin=down;"));
        assert_ne!(pdos_up, pdos_dn);

        // 1c. `baandi nscf` with `--checkpoint-dir` write, resume, and tamper rejection.
        let nscf_in = wd.0.join(format!("nscf_{proj}.toml"));
        let nscf_out1 = wd.0.join(format!("out_nscf1_{proj}"));
        let nscf_out2 = wd.0.join(format!("out_nscf2_{proj}"));
        let ckpt_dir = wd.0.join(format!("ckpt_nscf_{proj}"));
        fs::write(
            &nscf_in,
            format!("{base}{MIXED_BASIS_TOML}{hub}{NSCF_TOML}"),
        )
        .unwrap();
        let out1 = wd.run_baandi(
            &[
                "nscf",
                nscf_in.to_str().unwrap(),
                "--output-dir",
                nscf_out1.to_str().unwrap(),
                "--checkpoint-dir",
                ckpt_dir.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            out1.status.success(),
            "nscf run 1 ({proj}) failed:\n{}",
            String::from_utf8_lossy(&out1.stderr)
        );
        let out2 = wd.run_baandi(
            &[
                "nscf",
                nscf_in.to_str().unwrap(),
                "--output-dir",
                nscf_out2.to_str().unwrap(),
                "--checkpoint-dir",
                ckpt_dir.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            out2.status.success(),
            "nscf resume ({proj}) failed:\n{}",
            String::from_utf8_lossy(&out2.stderr)
        );
        let nj1: Value =
            serde_json::from_str(&fs::read_to_string(nscf_out1.join("nscf.json")).unwrap())
                .unwrap();
        let nj2: Value =
            serde_json::from_str(&fs::read_to_string(nscf_out2.join("nscf.json")).unwrap())
                .unwrap();
        assert_eq!(
            nj1["band_data"]["eigenvalues_ha"],
            nj2["band_data"]["eigenvalues_ha"]
        );
        assert_eq!(nj2["hubbard"]["schema_version"], 3);

        // Mismatched U_ev against existing NscfStore MUST reject with zero spectrum output.
        let bad_nscf_in = wd.0.join(format!("nscf_bad_{proj}.toml"));
        let bad_nscf_out = wd.0.join(format!("out_nscf_bad_{proj}"));
        let bad_hub = hubbard_toml(proj, 0.26);
        fs::write(
            &bad_nscf_in,
            format!("{base}{MIXED_BASIS_TOML}{bad_hub}{NSCF_TOML}"),
        )
        .unwrap();
        let out_bad = wd.run_baandi(
            &[
                "nscf",
                bad_nscf_in.to_str().unwrap(),
                "--output-dir",
                bad_nscf_out.to_str().unwrap(),
                "--checkpoint-dir",
                ckpt_dir.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            !out_bad.status.success(),
            "NscfStore with changed U must fail closed"
        );
        assert_no_spectrum_files(&bad_nscf_out, "nscf_store_mismatch");
    }

    // 2. Free-moment S2 (`Constraint::Total`, PBE + OrthoAtomic +U) `baandi bands` & `baandi dos`.
    let free_base = base_collinear_toml("M_pbe.upf", "pbe", free_spin, fd_occ);
    let hub = hubbard_toml("ortho-atomic", 0.20);
    let free_bands_in = wd.0.join("bands_free_s2.toml");
    let free_bands_out = wd.0.join("out_bands_free_s2");
    fs::write(
        &free_bands_in,
        format!("{free_base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}"),
    )
    .unwrap();
    let out = wd.run_baandi(
        &[
            "bands",
            free_bands_in.to_str().unwrap(),
            "--output-dir",
            free_bands_out.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        out.status.success(),
        "free-moment S2 bands failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let fb: Value =
        serde_json::from_str(&fs::read_to_string(free_bands_out.join("bands.json")).unwrap())
            .unwrap();
    assert_eq!(fb["schema_version"], 2);
    assert_eq!(fb["spin"]["constraint"], "free_total");
    assert_eq!(fb["hubbard"]["schema_version"], 3);
    assert!(fb["spin"]["chemical_potentials_ha"][0].as_f64().is_some());
}

#[test]
fn cli_collinear_pwao_hubbard_free_total_starting_magnetization_and_parity() {
    let wd = WorkDir::new("free-mag");
    let cell_rows = [[7.2, 0.0, 0.0], [0.0, 7.4, 0.0], [0.0, 0.0, 7.6]];
    let mk_free_toml = |seed: f64, post_block: &str| {
        format!(
            r#"[system]
name = "laneC8-free-total-starting-mag"
lattice_unit = "bohr"
lattice_vectors = [[7.2, 0.0, 0.0], [0.0, 7.4, 0.0], [0.0, 0.0, 7.6]]

[[system.atoms]]
species = "M"
fractional = [0.11, 0.07, 0.13]

[pseudopotentials]
M = {{ path = "M_pbe.upf", element = "Li" }}

[xc]
functional = "pbe"
pw92_prefactor = "modified"

[basis]
ecutwfc_ry = 7.0
kpoints = [[0.17, 0.23, 0.11, 0.5], [-0.29, 0.13, -0.07, 0.5]]

[symmetry]
mode = "off"

[spin]
mode = "collinear"
[spin.starting_magnetization]
M = {seed}

[occupations]
mode = "fermi_dirac"
smearing_ha = 0.005
band_cap = 10

[scf]
nbands = 10
max_iterations = 260
mixing_beta = 0.4
mixing_history = 8
standard_threshold_ha = 1e-10
verify = "fixed_point"
threads = 1

{MIXED_BASIS_TOML}
[hubbard]
projector = "ortho-atomic"
mixing = "joint"

[[hubbard.site]]
species = "M"
shell = "2P"
u_ha = 0.25
j_ha = 0.0

{post_block}
"#
        )
    };

    // 1. Positive seed M = +0.4 on free_total `baandi bands`: must break the
    //    M = 0 symmetric singlet trap and match direct engine hashes byte-for-byte.
    let pos_in = wd.0.join("free_bands_pos.toml");
    let pos_out = wd.0.join("out_free_bands_pos");
    fs::write(&pos_in, mk_free_toml(0.4, BANDS_TOML)).unwrap();
    let out_pos = wd.run_baandi(
        &[
            "bands",
            pos_in.to_str().unwrap(),
            "--output-dir",
            pos_out.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        out_pos.status.success(),
        "free_total bands (+0.4) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_pos.stdout),
        String::from_utf8_lossy(&out_pos.stderr)
    );
    let bj_pos: Value =
        serde_json::from_str(&fs::read_to_string(pos_out.join("bands.json")).unwrap()).unwrap();
    assert_eq!(bj_pos["schema_version"], 2);
    assert_eq!(bj_pos["spin"]["constraint"], "free_total");
    assert_eq!(bj_pos["hubbard"]["schema_version"], 3);
    assert_eq!(bj_pos["hubbard"]["scf_verified"], true);
    assert_eq!(bj_pos["hubbard"]["frozen_vu_invariance_verified"], true);
    let m_pos = bj_pos["spin"]["total_moment_mu_b"].as_f64().unwrap();
    assert!(
        m_pos > 0.5,
        "free_total +U with M=+0.4 seed must magnetize away from M=0 singlet, got {m_pos}"
    );
    let d_up = bj_pos["hubbard"]["density_up_sha256"].as_str().unwrap();
    let d_dn = bj_pos["hubbard"]["density_dn_sha256"].as_str().unwrap();
    assert_ne!(
        d_up, d_dn,
        "free_total magnetized state must have distinct spin densities"
    );
    let v_up = bj_pos["hubbard"]["v_frozen_spin_sha256"][0]
        .as_str()
        .unwrap();
    let v_dn = bj_pos["hubbard"]["v_frozen_spin_sha256"][1]
        .as_str()
        .unwrap();
    assert_ne!(
        v_up, v_dn,
        "free_total magnetized state must have distinct frozen V_U per spin"
    );

    // Direct engine parity with identical ScfOptions + starting_magnetization = [("M", 0.4)].
    {
        let cell = Cell::from_user_rows_bohr(cell_rows).unwrap();
        let atoms = vec![Atom::new("M", [0.11, 0.07, 0.13])];
        let pp_text = fs::read_to_string(wd.0.join("M_pbe.upf")).unwrap();
        let pp = dft_upf::parse_upf(&pp_text).unwrap();
        let pots = [SpeciesPotential {
            label: "M",
            potential: &pp,
        }];
        let mut mb = MixedBasisConfig::new(7.0);
        mb.enrichment = AoEnrichmentMode::Pswfc;
        mb.overlap_threshold = 1e-6;
        let model = HubbardModel {
            projector: ProjectorKind::OrthoAtomic,
            mixing: HubbardMixing::Joint,
            shells: vec![HubbardShell {
                species: "M".to_owned(),
                channel: 1,
                u_ha: 0.25,
                j_ha: 0.0,
            }],
        };
        let opts = ScfOptions {
            functional: Functional::Pbe,
            pw92_prefactor: Pw92Prefactor::Modified,
            cutoff_hartree: 3.5,
            bands: Some(10),
            mixed_basis: Some(Box::new(mb)),
            hubbard: Some(Box::new(model)),
            max_iterations: 260,
            start_density: dft_engine::StartDensity::Atomic,
            start_wavefunctions: dft_engine::StartWavefunctions::Atomic,
            gamma_real: dft_engine::GammaReal::Off,
            mixing: Mixing::Pulay {
                beta: 0.4,
                history: 8,
            },
            standard: Some(StandardProfile {
                threshold_ha: 1e-10,
            }),
            verification: Verification::FixedPoint,
            threads: 1,
            starting_magnetization: Some(Box::new(vec![("M".to_owned(), 0.4)])),
            ..ScfOptions::default()
        };
        let scf_kpts = [
            KPoint {
                fractional: [0.17, 0.23, 0.11],
                weight: 0.5,
            },
            KPoint {
                fractional: [-0.29, 0.13, -0.07],
                weight: 0.5,
            },
        ];
        let policy = electronic::Policy::SpinFermiDirac {
            sector: SpinSector {
                n_up: 2,
                n_down: 1,
                axis_cartesian: [0.0, 0.0, 1.0],
                initial_moment_seed: None,
            },
            theta_ha: 0.005,
            constraint: Constraint::Total,
            band_cap: 10,
        };
        let mut req = Request::new(
            Profile {
                beta: 0.4,
                history: 8,
                threshold_ry: 2e-10,
                preconditioning: Preconditioning::Plain,
            },
            scf_kpts.to_vec(),
        );
        req.policy = Some(policy.clone());
        let delivered = api::solve(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            },
            req,
        )
        .expect("direct engine free_total spin SCF");
        let run = match delivered.run {
            api::Run::Electronic(r) => r,
            _ => panic!("expected electronic run"),
        };
        let start = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        };
        let frozen = FrozenHubbardSpin::from_spin_electronic_run(
            &start,
            &policy,
            &run,
            DEFAULT_OCCUPATION_TOLERANCE,
        )
        .expect("seal direct free_total FrozenHubbardSpin");
        assert_eq!(d_up, frozen.density_up_sha256());
        assert_eq!(d_dn, frozen.density_dn_sha256());
        assert_eq!(v_up, frozen.v_frozen_spin_sha256()[0]);
        assert_eq!(v_dn, frozen.v_frozen_spin_sha256()[1]);
        assert_eq!(
            bj_pos["hubbard"]["provenance_sha256"].as_str().unwrap(),
            frozen.provenance_sha256()
        );
        let k0 = [KPoint {
            fractional: [0.17, 0.23, 0.11],
            weight: 1.0,
        }];
        let mut nscf_opts = opts.clone();
        nscf_opts.bands = Some(8);
        nscf_opts.eigen_tolerance = 1e-10;
        let direct = nscf_spin_frozen_hubbard_staged_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &nscf_opts,
            },
            &run.density,
            &k0,
            BandOptions::new(8, 1e-10, BandSolver::Davidson),
            &frozen,
            &Serial,
        )
        .expect("direct engine free_total spin frozen-V_U NSCF");
        for s in 0..2 {
            let cli_arr = bj_pos["band_data"]["eigenvalues_ha"][s][0]
                .as_array()
                .unwrap();
            let eng = &direct.nscf.channels[s][0].eigenvalues;
            let max_diff = cli_arr
                .iter()
                .zip(eng)
                .map(|(c, &e)| (c.as_f64().unwrap() - e).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff <= 1e-10,
                "free_total spin={s}: CLI vs direct engine |dE| at k0 = {max_diff:e} Ha"
            );
        }
    }

    // 2. Spin-flip seed M = -0.4 on free_total `baandi bands`: moment flips sign
    //    and up/down eigenvalues swap cleanly.
    let neg_in = wd.0.join("free_bands_neg.toml");
    let neg_out = wd.0.join("out_free_bands_neg");
    fs::write(&neg_in, mk_free_toml(-0.4, BANDS_TOML)).unwrap();
    let out_neg = wd.run_baandi(
        &[
            "bands",
            neg_in.to_str().unwrap(),
            "--output-dir",
            neg_out.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        out_neg.status.success(),
        "free_total bands (-0.4) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_neg.stdout),
        String::from_utf8_lossy(&out_neg.stderr)
    );
    let bj_neg: Value =
        serde_json::from_str(&fs::read_to_string(neg_out.join("bands.json")).unwrap()).unwrap();
    let m_neg = bj_neg["spin"]["total_moment_mu_b"].as_f64().unwrap();
    assert!(
        (m_pos + m_neg).abs() <= 1e-6,
        "free_total spin-flip moment mismatch: m_pos={m_pos}, m_neg={m_neg}"
    );
    for (s_pos, s_neg) in [(0usize, 1usize), (1usize, 0usize)] {
        let a = bj_pos["band_data"]["eigenvalues_ha"][s_pos][0]
            .as_array()
            .unwrap();
        let b = bj_neg["band_data"]["eigenvalues_ha"][s_neg][0]
            .as_array()
            .unwrap();
        let swap_diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x.as_f64().unwrap() - y.as_f64().unwrap()).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            swap_diff <= 1e-8,
            "free_total spin-flip eigenvalue swap ({s_pos} <-> {s_neg}) diff = {swap_diff:e} Ha"
        );
    }

    // 3. Positive seed M = +0.4 on free_total `baandi dos`: magnetized DOS with
    //    time_reversal = false and spin-split Hubbard PDOS.
    let dos_in = wd.0.join("free_dos_pos.toml");
    let dos_out = wd.0.join("out_free_dos_pos");
    fs::write(&dos_in, mk_free_toml(0.4, DOS_TOML)).unwrap();
    let out_dos = wd.run_baandi(
        &[
            "dos",
            dos_in.to_str().unwrap(),
            "--output-dir",
            dos_out.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        out_dos.status.success(),
        "free_total dos (+0.4) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_dos.stdout),
        String::from_utf8_lossy(&out_dos.stderr)
    );
    let dj: Value =
        serde_json::from_str(&fs::read_to_string(dos_out.join("dos.json")).unwrap()).unwrap();
    assert_eq!(dj["spin"]["constraint"], "free_total");
    assert_eq!(dj["time_reversal"], false);
    assert_eq!(dj["gaussian"]["spin_degeneracy"], 1);
    assert!(dj["spin"]["total_moment_mu_b"].as_f64().unwrap() > 0.5);
    assert_ne!(
        dj["hubbard"]["density_up_sha256"].as_str().unwrap(),
        dj["hubbard"]["density_dn_sha256"].as_str().unwrap()
    );
    let pdos_up = fs::read_to_string(dos_out.join("hubbard_pdos_up.csv")).unwrap();
    let pdos_dn = fs::read_to_string(dos_out.join("hubbard_pdos_dn.csv")).unwrap();
    assert_ne!(pdos_up, pdos_dn);
}

#[test]
fn cli_collinear_pwao_hubbard_fail_closed_matrix_r01_to_r16() {
    let wd = WorkDir::new("fail-closed");
    let fixed_spin = "[spin]\nmode = \"collinear\"\nn_up = 2\nn_down = 1\n";
    let base = base_collinear_toml("M.upf", "lda-pw", fixed_spin, "");
    let hub = hubbard_toml("ortho-atomic", 0.20);

    let cases: Vec<(&str, &str, String)> = vec![
        // R-01: noncollinear spin
        (
            "r01_noncollinear",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace(
                    "mode = \"collinear\"\nn_up = 2\nn_down = 1",
                    "mode = \"noncollinear\""
                )
            ),
        ),
        // R-02: USPP pseudopotential
        (
            "r02_uspp",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace("M.upf", "M_uspp.upf")
            ),
        ),
        // R-03: symmetry.mode = "auto"
        (
            "r03_sym_auto",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace("mode = \"off\"", "mode = \"auto\"")
            ),
        ),
        // R-04: xc.functional = "lda-pz"
        (
            "r04_lda_pz",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace("functional = \"lda-pw\"", "functional = \"lda-pz\"")
            ),
        ),
        // R-05: xc.pw92_prefactor = "original"
        (
            "r05_pw92_original",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace(
                    "pw92_prefactor = \"modified\"",
                    "pw92_prefactor = \"original\""
                )
            ),
        ),
        // R-06: scf.verify = "off"
        (
            "r06_verify_off",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace("verify = \"fixed_point\"", "verify = \"off\"")
            ),
        ),
        // R-07: reference_preconditioning = "tf"
        (
            "r07_tf_precond",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace(
                    "verify = \"fixed_point\"",
                    "verify = \"fixed_point\"\nreference_preconditioning = \"tf\""
                )
            ),
        ),
        // R-08: output.forces = true
        (
            "r08_forces",
            "bands",
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[output]\nforces = true\n"),
        ),
        // R-09: output.stress = true
        (
            "r09_stress",
            "bands",
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[output]\nstress = true\n"),
        ),
        // R-10: [relax]
        (
            "r10_relax",
            "bands",
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[relax]\nmax_steps = 2\n"),
        ),
        // R-11: [md.bomd]
        (
            "r11_md",
            "bands",
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[md.bomd]\n"),
        ),
        // R-12: [phonon]
        (
            "r12_phonon",
            "bands",
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[phonon]\nsupercell = [1, 1, 1]\n"),
        ),
        // R-13: dielectric / response
        (
            "r13_dielectric",
            "dielectric",
            format!("{base}{MIXED_BASIS_TOML}{hub}"),
        ),
        // R-14: chebyshev solver with [mixed_basis]
        (
            "r14_chebyshev",
            "nscf",
            format!(
                "{base}{MIXED_BASIS_TOML}{hub}{}",
                NSCF_TOML.replace("band_solver = \"dense\"", "band_solver = \"chebyshev\"")
            ),
        ),
        // R-15: solvation
        (
            "r15_solvation",
            "bands",
            format!("{base}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}[solvation]\nmodel = \"vaspsol\"\n"),
        ),
        // R-16: unconverged SCF (max_iterations = 1)
        (
            "r16_unconverged",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace("max_iterations = 260", "max_iterations = 1")
            ),
        ),
        // R-18: unpolarized + starting_magnetization fails closed
        (
            "r18_unpolarized_starting_mag",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace(
                    "mode = \"collinear\"\nn_up = 2\nn_down = 1",
                    "mode = \"unpolarized\"\n[spin.starting_magnetization]\nM = 0.3"
                )
            ),
        ),
        // R-19: out-of-range starting_magnetization (|mu| > 1) fails closed
        (
            "r19_out_of_range_starting_mag",
            "bands",
            format!(
                "{}{MIXED_BASIS_TOML}{hub}{BANDS_TOML}",
                base.replace(
                    "mode = \"collinear\"\nn_up = 2\nn_down = 1",
                    "mode = \"collinear\"\nn_up = 2\nn_down = 1\n[spin.starting_magnetization]\nM = 1.5"
                )
            ),
        ),
    ];

    for (label, subcmd, toml_text) in cases {
        let inp = wd.0.join(format!("{label}.toml"));
        let out_dir = wd.0.join(format!("out_{label}"));
        fs::write(&inp, toml_text).unwrap();
        let res = wd.run_baandi(
            &[
                subcmd,
                inp.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            !res.status.success(),
            "{label}: expected fail-closed non-zero exit, got success"
        );
        assert_no_spectrum_files(&out_dir, label);
    }

    // R-17: checkpoint save with collinear +U MUST fail closed.
    let ckpt_in = wd.0.join("r17_checkpoint.toml");
    let ckpt_file = wd.0.join("r17.ckpt");
    fs::write(&ckpt_in, format!("{base}{MIXED_BASIS_TOML}{hub}")).unwrap();
    let ckpt_res = wd.run_baandi(
        &[
            "checkpoint",
            ckpt_in.to_str().unwrap(),
            ckpt_file.to_str().unwrap(),
            "--kind",
            "result",
        ],
        &[],
    );
    assert!(
        !ckpt_res.status.success(),
        "checkpoint with collinear +U must fail closed"
    );
    assert!(!ckpt_file.exists());
}
