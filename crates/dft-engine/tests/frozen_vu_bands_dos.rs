//! Track 1 Pre-Registered Verification Suite: Frozen-V_U Active-Hubbard Bands / DOS / NSCF
//!
//! Covers Gates B0, B1 (Stage 1A FD + Stage 1B D1(a) fixed-occupation insulator),
//! B2 (zero-AO PW+AO -> pure-PW reduction), B3 (time-reversal, k+G periodicity,
//! k-path order invariance, simulated MPI parity, BandStore resume/recertification,
//! DOS/PDOS integrated-state checks), and B5 (all negative / fail-closed guards).

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{
    AoEnrichmentMode, Functional, MixedBasisConfig, ScfError, ScfOptions, SpeciesPotential,
    input::{Atom, Cell, Pseudopotential, kpoints::KPoint, parse_upf},
    refscf::{
        api::{self, Request},
        electronic::{self, Policy},
        frozen_hubbard::{
            DEFAULT_INSULATOR_MIN_GAP_HA, DEFAULT_OCCUPATION_TOLERANCE, FrozenHubbard,
            nscf_bands_frozen_hubbard_staged, nscf_frozen_hubbard_staged_with,
            solve_fixed_insulator_hubbard_staged,
        },
        hubbard::{HubbardMixing, HubbardModel, HubbardShell},
        metric::Serial,
        nscf::{self, BandOptions, BandSolver, BandStore, Bands, NoStore},
        profile::Profile,
    },
    refstart::StartInput,
};
use dft_mpi::Collective;
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh};
use dft_physics::{
    data::{Array3, Complex64, Hartree},
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local},
    hartree,
    hubbard::{ProjectorKind, projectors as hubbard_projectors},
    mixed_basis::{MixedBasisHamiltonian, MixedBasisSpace, MixedBasisSpecies},
};
use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

const SERIAL: Serial = Serial;

fn max_frob(a: &dft_physics::hubbard::Occupations, b: &dft_physics::hubbard::Occupations) -> f64 {
    a.frobenius_distance2(b)
        .unwrap()
        .into_iter()
        .fold(0.0_f64, f64::max)
        .sqrt()
}

fn erf_real(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.15e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn synthetic_upf(
    element: &str,
    z: f64,
    rc: f64,
    betas: &[(usize, f64, f64)],
    chis: &[(&str, usize, f64, f64)],
) -> Pseudopotential {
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
                -2.0 * z * erf_real(rv / rc) / rv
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
    let dij_str = fmt_arr(&dij);
    let np = betas.len();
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
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC FROZEN-VU NSCF TEST</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{nw}" number_of_proj="{np}" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{dij_str}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            fmt_arr(&r),
            fmt_arr(&rab),
            fmt_arr(&local),
            fmt_arr(&rho),
            nw = chis.len()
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
    let pp0 = parse_upf(&render(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = hubbard_projectors::radial_norm_squared(&pp0, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    parse_upf(&render(&normalized)).unwrap()
}

fn metal_upf() -> Pseudopotential {
    synthetic_upf(
        "Xx",
        4.0,
        1.05,
        &[(0, 1.0, 2.0), (2, 1.3, -6.0)],
        &[("4S", 0, 0.0, 0.5), ("3D", 2, 4.0, 1.1)],
    )
}

fn anion_upf() -> Pseudopotential {
    synthetic_upf(
        "Yy",
        2.0,
        1.0,
        &[(0, 1.0, -10.0)],
        &[("2S", 0, 2.0, 0.9), ("2P", 1, 0.0, 0.8)],
    )
}

/// Insulator fixture: closed-shell 2-electron atom (He-like with attractive s + d orbitals)
/// in a spacious skewed cell -> clean positive insulating gap > 0.1 Ha.
fn insulator_metal_upf() -> Pseudopotential {
    synthetic_upf(
        "Ii",
        2.0,
        0.95,
        &[(0, 1.0, -8.0), (2, 1.2, -4.0)],
        &[("1S", 0, 2.0, 1.0), ("3D", 2, 0.0, 1.1)],
    )
}

fn insulator_anion_upf() -> Pseudopotential {
    synthetic_upf(
        "Jj",
        2.0,
        0.9,
        &[(0, 0.95, -9.0)],
        &[("1S", 0, 2.0, 1.1), ("2P", 1, 0.0, 0.9)],
    )
}

fn odd_metal_upf() -> Pseudopotential {
    synthetic_upf(
        "Mm",
        3.0,
        1.0,
        &[(0, 1.0, -2.0)],
        &[("2S", 0, 1.0, 0.8), ("2P", 1, 2.0, 0.8)],
    )
}

fn skewed_metal_oxide() -> (Cell, Vec<Atom>) {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.25, 5.8, 0.0], [0.15, 0.1, 6.2]]).unwrap();
    let atoms = vec![
        Atom::new("M", [0.05, 0.07, 0.03]),
        Atom::new("O", [0.52, 0.48, 0.53]),
    ];
    (cell, atoms)
}

fn insulator_cell() -> (Cell, Vec<Atom>) {
    let cell =
        Cell::from_user_rows_bohr([[7.2, 0.0, 0.0], [0.2, 7.0, 0.0], [0.15, 0.1, 7.4]]).unwrap();
    let atoms = vec![
        Atom::new("M", [0.08, 0.11, 0.06]),
        Atom::new("O", [0.53, 0.47, 0.54]),
    ];
    (cell, atoms)
}

fn hubbard_model(u_ha: f64, projector: ProjectorKind) -> HubbardModel {
    HubbardModel {
        projector,
        mixing: HubbardMixing::Joint,
        shells: vec![HubbardShell {
            species: "M".into(),
            channel: 1, // 3D (l = 2)
            u_ha,
            j_ha: 0.0,
        }],
    }
}

fn mb_pswfc(ecut_aug_ha: f64) -> MixedBasisConfig {
    let mut c = MixedBasisConfig::new(ecut_aug_ha);
    c.enrichment = AoEnrichmentMode::Pswfc;
    c
}

fn scf_profile(thresh_ha: f64) -> Profile {
    let mut p = Profile::from_standard_ha(thresh_ha).unwrap();
    p.beta = 0.35;
    p.history = 10;
    p
}

fn make_options(
    ecut_pw_ha: f64,
    mb_cfg: Option<MixedBasisConfig>,
    hub: Option<HubbardModel>,
    grid_override: Option<[usize; 3]>,
    bands: Option<usize>,
) -> ScfOptions {
    ScfOptions {
        functional: Functional::LdaPw,
        cutoff_hartree: ecut_pw_ha,
        mixed_basis: mb_cfg.map(Box::new),
        hubbard: hub.map(Box::new),
        grid_override,
        bands,
        max_iterations: 120,
        threads: 1,
        ..Default::default()
    }
}

fn run_fd_scf(
    cell: &Cell,
    atoms: &[Atom],
    pots: &[SpeciesPotential<'_>],
    opts: &ScfOptions,
    kpts: Vec<KPoint>,
    thresh_ha: f64,
) -> electronic::Run {
    let input = StartInput {
        cell,
        atoms,
        potentials: pots,
        options: opts,
    };
    let mut req = Request::new(scf_profile(thresh_ha), kpts);
    req.policy = Some(Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: opts.bands.unwrap_or(10),
    });
    api::solve(input, req)
        .unwrap()
        .run
        .into_electronic()
        .unwrap()
}

/// Simple in-memory BandStore keyed by `(hubbard_key, channel, k)` for B3 resume tests.
struct MemBandStore {
    hubbard_key: String,
    data: BTreeMap<(String, usize, usize), (Vec<f64>, ComplexMatrix)>,
    loads: usize,
    saves: usize,
}

impl MemBandStore {
    fn new(hubbard_key: String) -> Self {
        Self {
            hubbard_key,
            data: BTreeMap::new(),
            loads: 0,
            saves: 0,
        }
    }
    fn with_key(&mut self, key: String) {
        self.hubbard_key = key;
    }
}

impl<K: Collective> BandStore<K> for MemBandStore {
    fn load(
        &mut self,
        _comm: &K,
        channel: usize,
        k: usize,
        rows: &[usize],
        bands: usize,
    ) -> Result<Option<(Vec<f64>, ComplexMatrix)>, ScfError> {
        let Some((vals, vecs)) = self.data.get(&(self.hubbard_key.clone(), channel, k)) else {
            // If another key exists for this (channel, k), reject as stale!
            if self
                .data
                .keys()
                .any(|(hk, ch, kk)| *ch == channel && *kk == k && hk != &self.hubbard_key)
            {
                return Err(ScfError::InvalidInput(
                    "NscfStore: stale hubbard provenance key mismatch",
                ));
            }
            return Ok(None);
        };
        if vals.len() != bands || vecs.rows() != rows.len() || vecs.cols() != bands {
            return Err(ScfError::InvalidInput("NscfStore: shape mismatch"));
        }
        self.loads += 1;
        Ok(Some((vals.clone(), vecs.clone())))
    }

    fn save(
        &mut self,
        _comm: &K,
        channel: usize,
        k: usize,
        _global_len: usize,
        bands: &Bands,
    ) -> Result<(), ScfError> {
        self.saves += 1;
        self.data.insert(
            (self.hubbard_key.clone(), channel, k),
            (bands.eigenvalues.clone(), bands.eigenvectors.clone()),
        );
        Ok(())
    }
}

// ============================================================================
// Gate B0: U = 0 exact parity vs non-Hubbard baseline + frozen dE/dU check
// ============================================================================

#[test]
fn gate_b0_u_zero_exact_parity_pure_pw_and_pwao() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let (cell, atoms) = skewed_metal_oxide();
    let scf_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.125, -0.125],
            weight: 0.5,
        },
    ];
    let nscf_k = vec![
        KPoint {
            fractional: [0.1, 0.2, 0.05],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.35, -0.15, 0.25],
            weight: 0.5,
        },
    ];
    let n_bands = 8usize;
    let energy_grid: Vec<f64> = (0..101).map(|i| -1.0 + 0.02 * i as f64).collect();

    for is_mb in [false, true] {
        let mb = is_mb.then(|| {
            let mut c = MixedBasisConfig::new(5.0);
            c.enrichment = AoEnrichmentMode::Pswfc;
            c
        });
        let ecut = if is_mb { 2.5 } else { 4.5 };

        let opts_u0 = make_options(
            ecut,
            mb.clone(),
            Some(hubbard_model(0.0, ProjectorKind::OrthoAtomic)),
            None,
            Some(8),
        );
        let opts_plain = make_options(ecut, mb, None, None, Some(8));

        let scf_u0 = run_fd_scf(&cell, &atoms, &pots, &opts_u0, scf_k.clone(), 1e-16);
        assert!(scf_u0.converged);
        let input_u0 = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_u0,
        };
        let input_plain = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_plain,
        };
        let frozen_u0 =
            FrozenHubbard::from_electronic_run(&input_u0, &scf_u0, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();
        let _ = input_plain;
        assert!(!frozen_u0.active());

        for solver in [BandSolver::Dense, BandSolver::Davidson] {
            let bo = BandOptions::new(n_bands, 1e-10, solver);
            let res_u0 = nscf_bands_frozen_hubbard_staged(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts_u0,
                },
                &scf_u0.density,
                &nscf_k,
                bo,
                &frozen_u0,
                &SERIAL,
                &mut NoStore,
            )
            .unwrap();
            let res_plain = nscf::nscf_bands_with(
                StartInput {
                    cell: &cell,
                    atoms: &atoms,
                    potentials: &pots,
                    options: &opts_plain,
                },
                &scf_u0.density,
                &nscf_k,
                bo,
                &SERIAL,
                &mut NoStore,
            )
            .unwrap();

            for ik in 0..nscf_k.len() {
                let e_u0 = &res_u0.nscf.channels[0][ik].eigenvalues;
                let e_pl = &res_plain.channels[0][ik].eigenvalues;
                assert_eq!(e_u0.len(), e_pl.len());
                for (b, (&a, &c)) in e_u0.iter().zip(e_pl).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        c.to_bits(),
                        "B0 U=0 bit mismatch (mixed_basis={is_mb}, solver={solver:?}, k={ik}, b={b}): {a:.16e} vs {c:.16e}"
                    );
                }
            }
            let dos_u0 = res_u0.total_dos_ha(&energy_grid, 0.03).unwrap();
            assert!(dos_u0.iter().all(|r| r[1] >= 0.0 && r[2].is_finite()));
        }

        // B0-c: Frozen first-order d(eps)/dU check at fixed density & fixed n_in.
        // Perturb U_eff from 0.10 Ha by +-1e-6 Ha at the exact same frozen density & n_in.
        let opts_u_base = make_options(
            ecut,
            opts_u0.mixed_basis.as_deref().cloned(),
            Some(hubbard_model(0.10, ProjectorKind::OrthoAtomic)),
            None,
            Some(8),
        );
        let scf_u = run_fd_scf(&cell, &atoms, &pots, &opts_u_base, scf_k.clone(), 1e-16);
        assert!(scf_u.converged);
        let inp_base = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_u_base,
        };
        let frozen_base =
            FrozenHubbard::from_electronic_run(&inp_base, &scf_u, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();
        let k_single = vec![KPoint {
            fractional: nscf_k[0].fractional,
            weight: 1.0,
        }];
        let res_base = nscf_frozen_hubbard_staged_with(
            inp_base,
            &scf_u.density,
            &k_single,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen_base,
            &SERIAL,
        )
        .unwrap();

        let du = 1e-6_f64;
        let mut scf_plus = scf_u.hubbard.clone().unwrap();
        scf_plus.model.shells[0].u_ha = 0.10 + du;
        scf_plus.u_eff_ha[0] = 0.10 + du;
        scf_plus.sites[0].u_ha = 0.10 + du;
        let mut opts_plus = opts_u_base.clone();
        opts_plus.hubbard = Some(Box::new(scf_plus.model.clone()));
        let mut run_plus = run_fd_scf(&cell, &atoms, &pots, &opts_u_base, scf_k.clone(), 1e-16);
        run_plus.density = scf_u.density.clone();
        run_plus.hubbard = Some(scf_plus);
        let inp_plus = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_plus,
        };
        let frozen_plus =
            FrozenHubbard::from_electronic_run(&inp_plus, &run_plus, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();
        let res_plus = nscf_frozen_hubbard_staged_with(
            inp_plus,
            &scf_u.density,
            &k_single,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen_plus,
            &SERIAL,
        )
        .unwrap();

        let evals0 = &res_base.nscf.channels[0][0].eigenvalues;
        let evalsp = &res_plus.nscf.channels[0][0].eigenvalues;
        let p0 = &res_base.hubbard_projections[0];
        let n_in_blk = frozen_base.n_in().block(0, 0);
        let d = frozen_base.sites()[0].dim();
        let mut checked = 0usize;
        for b in 0..n_bands {
            // Skip degenerate pairs where first-order non-degenerate perturbation splits.
            let isolated = (b == 0 || (evals0[b] - evals0[b - 1]).abs() > 1e-3)
                && (b + 1 == n_bands || (evals0[b + 1] - evals0[b]).abs() > 1e-3);
            if !isolated {
                continue;
            }
            let fd_deriv = (evalsp[b] - evals0[b]) / du;
            let p_col = p0.column(b);
            let mut analytic = 0.0_f64;
            for m in 0..d {
                for mp in 0..d {
                    let half = if m == mp { 0.5 } else { 0.0 };
                    let mat = Complex64::new(half, 0.0) - n_in_blk[m * d + mp];
                    analytic += (p_col[m].conj() * mat * p_col[mp]).re;
                }
            }
            let err = (fd_deriv - analytic).abs();
            assert!(
                err <= 1e-5 * analytic.abs().max(1.0),
                "B0-c first-order d(eps)/dU mismatch (mixed_basis={is_mb}, band={b}): fd={fd_deriv:.8e}, analytic={analytic:.8e}, err={err:.3e}"
            );
            checked += 1;
        }
        assert!(checked >= 3, "expected >=3 non-degenerate bands checked");
        println!(
            "GATE B0 PASS (mixed_basis={is_mb}): bit-identical U=0 parity (Dense+Davidson), first-order d(eps)/dU checked on {checked} isolated bands"
        );
    }
}

// ============================================================================
// Gate B1 (Stage 1A): SCF-mesh self-consistency identity on FD SCF fixtures
// ============================================================================

#[test]
fn gate_b1_scf_mesh_self_consistency_identity_stage1a_fd() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let (cell, atoms) = skewed_metal_oxide();
    let scf_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.125, -0.125],
            weight: 0.5,
        },
    ];
    let n_bands = 8usize;

    for is_mb in [false, true] {
        for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
            let mb = is_mb.then(|| {
                let mut c = MixedBasisConfig::new(5.0);
                c.enrichment = AoEnrichmentMode::Pswfc;
                c
            });
            let ecut = if is_mb { 2.5 } else { 4.5 };
            let opts = make_options(
                ecut,
                mb,
                Some(hubbard_model(0.15, projector)),
                None,
                Some(n_bands),
            );
            let scf = run_fd_scf(&cell, &atoms, &pots, &opts, scf_k.clone(), 1e-22);
            assert!(scf.converged);
            let h_deliv = scf.hubbard.as_ref().unwrap();
            let input = StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            };
            let frozen =
                FrozenHubbard::from_electronic_run(&input, &scf, DEFAULT_OCCUPATION_TOLERANCE)
                    .unwrap();
            let v_sha_before = frozen.v_frozen_sha256().to_owned();

            let scf_occs: Vec<Vec<f64>> = scf.blocks[0]
                .iter()
                .map(|b| b.occupations.clone())
                .collect();

            for solver in [BandSolver::Dense, BandSolver::Davidson] {
                let res = nscf_frozen_hubbard_staged_with(
                    StartInput {
                        cell: &cell,
                        atoms: &atoms,
                        potentials: &pots,
                        options: &opts,
                    },
                    &scf.density,
                    &scf_k,
                    n_bands,
                    1e-10,
                    solver,
                    &frozen,
                    &SERIAL,
                )
                .unwrap();

                assert_eq!(res.v_frozen_sha256, v_sha_before);
                frozen.verify_v_immutable().unwrap();

                let mut max_de = 0.0_f64;
                let mut max_res = 0.0_f64;
                for (ik, (scf_blk, nscf_blk)) in
                    scf.blocks[0].iter().zip(&res.nscf.channels[0]).enumerate()
                {
                    for b in 0..n_bands {
                        let de = (nscf_blk.eigenvalues[b] - scf_blk.eigenvalues_ha[b]).abs();
                        max_de = max_de.max(de);
                        max_res = max_res.max(nscf_blk.residuals[b]);
                        assert!(
                            de <= 1e-10,
                            "B1 eig mismatch (mb={is_mb}, proj={projector:?}, solver={solver:?}, k={ik}, b={b}): |dE|={de:.3e} Ha"
                        );
                    }
                }

                let n_nscf = res.reconstruct_occupations(&scf_occs).unwrap();
                let dn_out = max_frob(&n_nscf, &h_deliv.n_out);
                let dn_in = max_frob(&n_nscf, &h_deliv.n_in);
                assert!(
                    dn_out <= 1e-10,
                    "B1 n_out mismatch (mb={is_mb}, proj={projector:?}, solver={solver:?}): ||n_nscf - n_out||_F = {dn_out:.3e}"
                );
                assert!(
                    dn_in <= h_deliv.occupation_residual + 1e-10,
                    "B1 n_in mismatch: {dn_in:.3e} > {:.3e} + 1e-10",
                    h_deliv.occupation_residual
                );
                println!(
                    "GATE B1-1A PASS (mb={is_mb}, proj={}, solver={}): max|dE|={max_de:.3e} Ha, max_res={max_res:.3e} Ha, ||dn_out||_F={dn_out:.3e}, occ_res={:.3e}",
                    projector.name(),
                    solver.name(),
                    h_deliv.occupation_residual
                );
            }
        }
    }
}

// ============================================================================
// Gate B1 (Stage 1B): D1(a) Fixed-Occupation Insulator Active-U SCF + Frozen-V_U
// ============================================================================

#[test]
fn gate_b1_stage1b_fixed_insulator_scf_and_frozen_vu_nscf() {
    let m_pp = insulator_metal_upf();
    let o_pp = insulator_anion_upf();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let (cell, atoms) = insulator_cell();
    let scf_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.25, 0.0],
            weight: 0.5,
        },
    ];
    let nscf_path = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.25, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.5, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.5, 0.5, 0.0],
            weight: 0.25,
        },
    ];
    let n_bands = 7usize; // 4 valence electrons -> 2 occupied + 5 empty (>= 4 empty for pure-PW NSCF)

    for is_mb in [false, true] {
        for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
            let mb = is_mb.then(|| {
                let mut c = MixedBasisConfig::new(5.0);
                c.enrichment = AoEnrichmentMode::Pswfc;
                c
            });
            let ecut = if is_mb { 2.5 } else { 4.5 };
            let opts = make_options(
                ecut,
                mb,
                Some(hubbard_model(0.12, projector)),
                None,
                Some(n_bands),
            );
            let mk_inp = || StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            };

            let ins_run = solve_fixed_insulator_hubbard_staged(
                mk_inp(),
                scf_profile(1e-22),
                &scf_k,
                DEFAULT_INSULATOR_MIN_GAP_HA,
                &SERIAL,
            )
            .unwrap();
            assert!(ins_run.converged);
            assert_eq!(ins_run.occupied_bands, 2);
            assert!(
                ins_run.gap_ha > DEFAULT_INSULATOR_MIN_GAP_HA,
                "expected clear insulating gap, got {} Ha",
                ins_run.gap_ha
            );
            for occ_k in &ins_run.occupations_per_k {
                assert_eq!(occ_k[0], 2.0);
                assert_eq!(occ_k[1], 2.0);
                for &f in &occ_k[2..] {
                    assert_eq!(f, 0.0);
                }
            }

            let frozen = ins_run
                .freeze(&mk_inp(), DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();

            // 1. SCF-mesh self-consistency identity
            let res_scf = nscf_frozen_hubbard_staged_with(
                mk_inp(),
                &ins_run.density,
                &scf_k,
                n_bands,
                1e-10,
                BandSolver::Dense,
                &frozen,
                &SERIAL,
            )
            .unwrap();
            let mut max_de = 0.0_f64;
            for (ik, scf_evals) in ins_run.eigenvalues_per_k.iter().enumerate() {
                for (b, &e_scf) in scf_evals.iter().enumerate().take(ins_run.occupied_bands) {
                    let de = (res_scf.nscf.channels[0][ik].eigenvalues[b] - e_scf).abs();
                    max_de = max_de.max(de);
                    assert!(de <= 1e-10, "Stage 1B B1 occ eig mismatch: {de:.3e} Ha");
                }
            }
            let n_nscf = res_scf
                .reconstruct_occupations(&ins_run.occupations_per_k)
                .unwrap();
            let dn_out = max_frob(&n_nscf, &ins_run.hubbard.n_out);
            assert!(dn_out <= 1e-10, "Stage 1B B1 n_out mismatch: {dn_out:.3e}");

            // 2. Arbitrary k-path bands + DOS integrated-state check at mid-gap
            let res_path = nscf_frozen_hubbard_staged_with(
                mk_inp(),
                &ins_run.density,
                &nscf_path,
                n_bands,
                1e-10,
                BandSolver::Davidson,
                &frozen,
                &SERIAL,
            )
            .unwrap();
            let mid_gap = 0.5 * (ins_run.vbm_ha + ins_run.cbm_ha);
            let sigma = (0.05 * ins_run.gap_ha).min(0.01);
            let dos_mid = res_path.total_dos_ha(&[mid_gap], sigma).unwrap();
            assert!(
                (dos_mid[0][2] - ins_run.electrons).abs() <= 1e-3,
                "Stage 1B mid-gap IDOS mismatch: got {} expected {}",
                dos_mid[0][2],
                ins_run.electrons
            );
            println!(
                "GATE B1-1B PASS (mb={is_mb}, proj={}): gap={:.4} Ha, max|dE_occ|={max_de:.3e} Ha, ||dn_out||_F={dn_out:.3e}, IDOS(mid-gap)={:.6} (N_el={})",
                projector.name(),
                ins_run.gap_ha,
                dos_mid[0][2],
                ins_run.electrons
            );
        }
    }
}

// ============================================================================
// Gate B2: Zero-AO PW+AO reduction matches pure-PW frozen-V_U identically
// ============================================================================

#[test]
fn gate_b2_zero_ao_pwao_matches_pure_pw_frozen_vu() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let (cell, atoms) = skewed_metal_oxide();
    let scf_k = vec![KPoint {
        fractional: [0.125, -0.125, 0.25],
        weight: 1.0,
    }];
    let nscf_k = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.5,
        },
        KPoint {
            fractional: [0.25, 0.125, -0.125],
            weight: 0.5,
        },
    ];

    let ecut_pw = 4.5_f64;
    let ecut_aug = 4.5001_f64;
    // Verify identical G-sphere at all k-points between ecut_pw and ecut_aug!
    for kp in scf_k.iter().chain(&nscf_k) {
        let b_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut_pw), kp.fractional).unwrap();
        let b_aug = PlaneWaveBasis::at_k(&cell, Hartree(ecut_aug), kp.fractional).unwrap();
        assert_eq!(
            b_pw.momenta().len(),
            b_aug.momenta().len(),
            "G-sphere mismatch in B2 setup"
        );
    }
    let dense_basis = PlaneWaveBasis::new(&cell, Hartree(4.0 * ecut_aug)).unwrap();
    let shared_grid = FftGridSpec::new(&dense_basis, &dense_basis, None)
        .unwrap()
        .dims();

    let n_bands = 8usize;
    let energy_grid: Vec<f64> = (0..101).map(|i| -1.0 + 0.02 * i as f64).collect();

    for projector in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let mut mb_zero = MixedBasisConfig::new(ecut_aug);
        mb_zero.enrichment = AoEnrichmentMode::Pswfc;
        mb_zero.species_filter = Some(Vec::new()); // zero augmentation AOs

        let opts_pw = make_options(
            ecut_pw,
            None,
            Some(hubbard_model(0.15, projector)),
            Some(shared_grid),
            Some(n_bands),
        );
        let opts_mb = make_options(
            ecut_pw,
            Some(mb_zero),
            Some(hubbard_model(0.15, projector)),
            Some(shared_grid),
            Some(n_bands),
        );

        let scf_pw = run_fd_scf(&cell, &atoms, &pots, &opts_pw, scf_k.clone(), 1e-22);
        let scf_mb = run_fd_scf(&cell, &atoms, &pots, &opts_mb, scf_k.clone(), 1e-22);
        assert!(scf_pw.converged && scf_mb.converged);

        let inp_pw = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_pw,
        };
        let inp_mb = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_mb,
        };
        let frozen_pw =
            FrozenHubbard::from_electronic_run(&inp_pw, &scf_pw, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();
        let frozen_mb =
            FrozenHubbard::from_electronic_run(&inp_mb, &scf_mb, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();

        let res_pw = nscf_frozen_hubbard_staged_with(
            inp_pw,
            &scf_pw.density,
            &nscf_k,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen_pw,
            &SERIAL,
        )
        .unwrap();
        let res_mb = nscf_frozen_hubbard_staged_with(
            inp_mb,
            &scf_mb.density,
            &nscf_k,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen_mb,
            &SERIAL,
        )
        .unwrap();

        let mut max_de = 0.0_f64;
        for ik in 0..nscf_k.len() {
            for b in 0..n_bands {
                let de = (res_pw.nscf.channels[0][ik].eigenvalues[b]
                    - res_mb.nscf.channels[0][ik].eigenvalues[b])
                    .abs();
                max_de = max_de.max(de);
                assert!(
                    de <= 1e-10,
                    "B2 zero-AO eig mismatch (proj={projector:?}, k={ik}, b={b}): {de:.3e} Ha"
                );
            }
        }
        // Use smooth occupied+empty weights (all 8 bands or SCF FD occs) to avoid
        // arbitrary rotation inside degenerate/near-degenerate unfilled subspaces.
        let occs = vec![vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0]; nscf_k.len()];
        let n_pw = res_pw.reconstruct_occupations(&occs).unwrap();
        let n_mb = res_mb.reconstruct_occupations(&occs).unwrap();
        let dn = max_frob(&n_pw, &n_mb);
        assert!(dn <= 1e-10, "B2 zero-AO n_nscf mismatch: {dn:.3e}");

        // Exact single-state zero-AO reduction (same frozen SCF density & occupations):
        let inp_mb2 = StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts_mb,
        };
        let frozen_mb_same =
            FrozenHubbard::from_electronic_run(&inp_mb2, &scf_pw, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();
        let res_mb_same = nscf_frozen_hubbard_staged_with(
            inp_mb2,
            &scf_pw.density,
            &nscf_k,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen_mb_same,
            &SERIAL,
        )
        .unwrap();
        let max_de_same: f64 = (0..nscf_k.len())
            .flat_map(|ik| {
                res_pw.nscf.channels[0][ik]
                    .eigenvalues
                    .iter()
                    .zip(&res_mb_same.nscf.channels[0][ik].eigenvalues)
                    .map(|(a, b)| (a - b).abs())
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_de_same <= 1e-12,
            "B2 single-state zero-AO eig mismatch (proj={projector:?}): {max_de_same:.3e} Ha"
        );
        let n_mb_same = res_mb_same.reconstruct_occupations(&occs).unwrap();
        let dn_same = max_frob(&n_pw, &n_mb_same);
        assert!(
            dn_same <= 1e-12,
            "B2 single-state zero-AO n_nscf mismatch (proj={projector:?}): {dn_same:.3e}"
        );
        let dos_pw = res_pw.total_dos_ha(&energy_grid, 0.04).unwrap();
        let dos_mb_same = res_mb_same.total_dos_ha(&energy_grid, 0.04).unwrap();
        let max_ddos_same = dos_pw
            .iter()
            .zip(&dos_mb_same)
            .map(|(a, b)| (a[1] - b[1]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_ddos_same <= 1e-10,
            "B2 single-state zero-AO DOS mismatch (proj={projector:?}): {max_ddos_same:.3e}"
        );
        println!(
            "GATE B2 PASS (proj={}): single-state max|dE|={max_de_same:.3e} Ha, ||dn||_F={dn_same:.3e}, max|dDOS|={max_ddos_same:.3e}; two-SCF max|dE|={max_de:.3e} Ha, ||dn||_F={dn:.3e}",
            projector.name()
        );
    }
}

// ============================================================================
// Gate B3: Time-reversal, k+G periodicity, k-order, MPI, BandStore, DOS/PDOS
// ============================================================================

#[test]
fn gate_b3_symmetry_k_periodicity_order_mpi_and_dos_pdos() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let (cell, atoms) = skewed_metal_oxide();
    // Use an inversion-preserving / generic cell check: time-reversal holds for ANY cell!
    let scf_k = vec![
        KPoint {
            fractional: [0.125, -0.175, 0.075],
            weight: 0.5,
        },
        KPoint {
            fractional: [-0.125, 0.175, -0.075],
            weight: 0.5,
        },
    ];
    let n_bands = 8usize;

    for is_mb in [false, true] {
        let mb = is_mb.then(|| {
            let mut c = MixedBasisConfig::new(5.0);
            c.enrichment = AoEnrichmentMode::Pswfc;
            c
        });
        let ecut = if is_mb { 2.5 } else { 4.5 };
        let opts = make_options(
            ecut,
            mb.clone(),
            Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
            None,
            Some(n_bands),
        );
        let scf = run_fd_scf(&cell, &atoms, &pots, &opts, scf_k.clone(), 1e-12);
        assert!(scf.converged);
        let mk_inp = || StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &pots,
            options: &opts,
        };
        let frozen =
            FrozenHubbard::from_electronic_run(&mk_inp(), &scf, DEFAULT_OCCUPATION_TOLERANCE)
                .unwrap();

        // 1. Time reversal: eps(-k) == eps(k) and k+G periodicity: eps(k + G0) == eps(k)
        let k0 = [0.13, -0.21, 0.09];
        let test_pts = vec![
            KPoint {
                fractional: k0,
                weight: 0.2,
            },
            KPoint {
                fractional: [-k0[0], -k0[1], -k0[2]],
                weight: 0.2,
            },
            KPoint {
                fractional: [k0[0] + 1.0, k0[1], k0[2]],
                weight: 0.2,
            },
            KPoint {
                fractional: [k0[0], k0[1] - 1.0, k0[2]],
                weight: 0.2,
            },
            KPoint {
                fractional: [k0[0] + 1.0, k0[1] + 1.0, k0[2] + 1.0],
                weight: 0.2,
            },
        ];
        let res = nscf_frozen_hubbard_staged_with(
            mk_inp(),
            &scf.density,
            &test_pts,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen,
            &SERIAL,
        )
        .unwrap();

        let e_ref = &res.nscf.channels[0][0].eigenvalues;
        let max_tr: f64 = e_ref
            .iter()
            .zip(&res.nscf.channels[0][1].eigenvalues)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            max_tr <= 1e-10,
            "B3-a TR violation (mb={is_mb}): max|eps(-k)-eps(k)| = {max_tr:.3e} Ha"
        );
        let mut max_g = 0.0_f64;
        for g_idx in 2..5 {
            for (a, b) in e_ref.iter().zip(&res.nscf.channels[0][g_idx].eigenvalues) {
                max_g = max_g.max((a - b).abs());
            }
        }
        assert!(
            max_g <= 1e-10,
            "B3-b k+G periodicity violation (mb={is_mb}): {max_g:.3e} Ha"
        );

        // 2. Direct unwrapped k+G check (proving projector phase factors & basis match WITHOUT wrap_k!)
        if is_mb {
            let mb_cfg = mb.as_ref().unwrap();
            let k_shifted = [k0[0] + 1.0, k0[1] - 1.0, k0[2] + 1.0];
            let eval_unwrapped = |kf: [f64; 3]| -> Vec<f64> {
                let dims: [usize; 3] = scf.density[0].shape().try_into().unwrap();
                let vol = cell.volume_bohr3();
                let density_basis_aug =
                    PlaneWaveBasis::new(&cell, Hartree(4.0 * mb_cfg.ecut_aug_ha)).unwrap();
                let density_grid_aug =
                    FftGridSpec::new(&density_basis_aug, &density_basis_aug, Some(dims)).unwrap();
                let positions: Vec<[f64; 3]> = atoms
                    .iter()
                    .map(|a| cell.fractional_to_cartesian_bohr(a.fractional_position))
                    .collect();
                let species: Vec<Species<'_>> = atoms
                    .iter()
                    .zip(&positions)
                    .map(|(a, p)| Species {
                        potential: if a.species == "M" { &m_pp } else { &o_pp },
                        positions_bohr: std::slice::from_ref(p),
                    })
                    .collect();
                let mb_species = [
                    MixedBasisSpecies {
                        label: "M",
                        potential: &m_pp,
                    },
                    MixedBasisSpecies {
                        label: "O",
                        potential: &o_pp,
                    },
                ];
                let mut fft = dft_numerics::FftPlan3d::new(dims).unwrap();
                let ionic_g = density_grid_aug
                    .scatter(&ionic_local(&density_basis_aug, vol, &species).unwrap())
                    .unwrap();
                let mut ionic_c = Array3::zeros(dims);
                dft_numerics::Fft3d::to_real(&mut fft, &ionic_g, &mut ionic_c).unwrap();
                let g2 = hartree::squared_frequencies(&cell, dims).unwrap();
                let h_fix = hartree::evaluate_signed_compensated_with_g2(
                    &scf.density[0],
                    &g2,
                    vol,
                    &mut fft,
                )
                .unwrap();
                let v_eff =
                    Array3::from_shape_fn(dims, |idx| ionic_c[idx].re + h_fix.potential[idx].re);

                let b_pw = PlaneWaveBasis::at_k(&cell, Hartree(ecut), kf).unwrap();
                let b_aug = PlaneWaveBasis::at_k(&cell, Hartree(mb_cfg.ecut_aug_ha), kf).unwrap();
                let g_aug = FftGridSpec::new(&b_aug, &density_basis_aug, Some(dims)).unwrap();
                let space = MixedBasisSpace::new(&cell, &b_pw, &b_aug, &atoms, &mb_species, mb_cfg)
                    .unwrap();
                let ham_aug = Hamiltonian::new_with_grid(
                    &b_aug,
                    g_aug,
                    Array3::zeros(dims),
                    NonlocalOperator::new(&b_aug, vol, &species).unwrap(),
                )
                .unwrap();
                let g_pw = FftGridSpec::new(&b_pw, &density_basis_aug, Some(dims)).unwrap();
                let ham_pw = Hamiltonian::new_with_grid(
                    &b_pw,
                    g_pw,
                    Array3::zeros(dims),
                    NonlocalOperator::new(&b_pw, vol, &species).unwrap(),
                )
                .unwrap();
                let mut ham = MixedBasisHamiltonian::new_block_decomposed(
                    ham_aug,
                    ham_pw,
                    &density_basis_aug,
                    space,
                    10_000,
                )
                .unwrap();
                ham.set_local_potential(v_eff).unwrap();
                // Build Hubbard projectors directly on unwrapped b_aug!
                let channels = vec![
                    dft_physics::hubbard::AoChannel {
                        atom: 0,
                        position_cartesian_bohr: positions[0],
                        potential: &m_pp,
                        channel: 0,
                        l: 0,
                    },
                    dft_physics::hubbard::AoChannel {
                        atom: 0,
                        position_cartesian_bohr: positions[0],
                        potential: &m_pp,
                        channel: 1,
                        l: 2,
                    },
                    dft_physics::hubbard::AoChannel {
                        atom: 1,
                        position_cartesian_bohr: positions[1],
                        potential: &o_pp,
                        channel: 0,
                        l: 0,
                    },
                    dft_physics::hubbard::AoChannel {
                        atom: 1,
                        position_cartesian_bohr: positions[1],
                        potential: &o_pp,
                        channel: 1,
                        l: 1,
                    },
                ];
                let ao = hubbard_projectors::atomic_orbital_columns(
                    &b_aug,
                    vol,
                    &channels,
                    opts.radial_even_rule,
                )
                .unwrap();
                let cols = hubbard_projectors::hubbard_columns(
                    &ao,
                    &[1, 2, 3, 4, 5],
                    ProjectorKind::OrthoAtomic,
                    0,
                )
                .unwrap();
                let proj_mixed = ham.space().project_block(&cols.columns).unwrap();
                ham.set_hubbard_projectors(proj_mixed, &[5]).unwrap();
                ham.set_hubbard_coupling(frozen.v_frozen(), 0).unwrap();
                let h_mat = ham.assemble_dense_hamiltonian().unwrap();
                let (mut ev, _) = hermitian_eigh(&h_mat).unwrap();
                ev.truncate(n_bands);
                ev
            };
            let ev0 = eval_unwrapped(k0);
            let evs = eval_unwrapped(k_shifted);
            let max_unwrap: f64 = ev0
                .iter()
                .zip(&evs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                max_unwrap <= 1e-10,
                "B3-b unwrapped k+G mismatch: {max_unwrap:.3e} Ha"
            );
        }

        // 3. k-path ordering invariance (reversed & shuffled -> bit-identical per k)
        let rev_pts: Vec<KPoint> = test_pts.iter().rev().copied().collect();
        let res_rev = nscf_frozen_hubbard_staged_with(
            mk_inp(),
            &scf.density,
            &rev_pts,
            n_bands,
            1e-11,
            BandSolver::Dense,
            &frozen,
            &SERIAL,
        )
        .unwrap();
        for ik in 0..test_pts.len() {
            let orig = &res.nscf.channels[0][ik].eigenvalues;
            let rev = &res_rev.nscf.channels[0][test_pts.len() - 1 - ik].eigenvalues;
            for (a, b) in orig.iter().zip(rev) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "B3-c k-order non-bit-identical (mb={is_mb}, k={ik})"
                );
            }
        }

        // 4. Simulated MPI parity (np = 2 vs serial, Davidson + Dense)
        let mpi_pts = vec![
            KPoint {
                fractional: k0,
                weight: 0.5,
            },
            KPoint {
                fractional: [-k0[0], -k0[1], -k0[2]],
                weight: 0.5,
            },
        ];
        let mpi_out = dft_mpi::simulate(2, |comm| {
            let inp = StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            };
            nscf_frozen_hubbard_staged_with(
                inp,
                &scf.density,
                &mpi_pts,
                n_bands,
                1e-10,
                BandSolver::Davidson,
                &frozen,
                comm,
            )
            .unwrap()
        });
        let mut max_mpi = 0.0_f64;
        for (rank, r_mpi) in mpi_out.iter().enumerate() {
            for ik in 0..2 {
                for (a, b) in res.nscf.channels[0][ik]
                    .eigenvalues
                    .iter()
                    .zip(&r_mpi.nscf.channels[0][ik].eigenvalues)
                {
                    let diff = (a - b).abs();
                    max_mpi = max_mpi.max(diff);
                    assert!(
                        diff <= 1e-10,
                        "B3-d MPI parity failed (mb={is_mb}, rank={rank}, k={ik}): {diff:.3e} Ha"
                    );
                }
            }
        }

        // 5. BandStore save / resume + stale hubbard key rejection
        let mut store = MemBandStore::new(frozen.nscf_store_hubbard_key());
        let bo = BandOptions::new(n_bands, 1e-10, BandSolver::Dense);
        let first = nscf_bands_frozen_hubbard_staged(
            mk_inp(),
            &scf.density,
            &mpi_pts,
            bo,
            &frozen,
            &SERIAL,
            &mut store,
        )
        .unwrap();
        assert_eq!(store.saves, 2);
        assert_eq!(store.loads, 0);
        let resumed = nscf_bands_frozen_hubbard_staged(
            mk_inp(),
            &scf.density,
            &mpi_pts,
            bo,
            &frozen,
            &SERIAL,
            &mut store,
        )
        .unwrap();
        assert_eq!(store.loads, 2);
        assert!(resumed.nscf.stats[0].iter().all(|s| s.resumed));
        for ik in 0..2 {
            assert_eq!(
                first.nscf.channels[0][ik].eigenvalues,
                resumed.nscf.channels[0][ik].eigenvalues
            );
        }
        // Stale store key must fail closed!
        store.with_key("frozen_vu_v1:stale-other-run".into());
        let stale_err = nscf_bands_frozen_hubbard_staged(
            mk_inp(),
            &scf.density,
            &mpi_pts,
            bo,
            &frozen,
            &SERIAL,
            &mut store,
        )
        .unwrap_err();
        assert!(
            stale_err.to_string().contains("stale"),
            "expected stale hubbard store rejection, got: {stale_err}"
        );

        // 6. DOS and Hubbard-shell PDOS integrated-state checks
        let e_min = res.nscf.channels[0]
            .iter()
            .flat_map(|b| b.eigenvalues.iter().copied())
            .fold(f64::INFINITY, f64::min)
            - 0.5;
        let e_max = res.nscf.channels[0]
            .iter()
            .flat_map(|b| b.eigenvalues.iter().copied())
            .fold(f64::NEG_INFINITY, f64::max)
            + 0.5;
        let n_grid = 2001usize;
        let de_step = (e_max - e_min) / (n_grid - 1) as f64;
        let e_grid: Vec<f64> = (0..n_grid).map(|i| e_min + de_step * i as f64).collect();
        let sigma = 0.03;
        let dos = res.total_dos_ha(&e_grid, sigma).unwrap();
        let total_states_idos = dos.last().unwrap()[2];
        let total_states_trap: f64 = dos
            .windows(2)
            .map(|w| 0.5 * (w[0][1] + w[1][1]) * de_step)
            .sum();
        assert!(
            (total_states_idos - 2.0 * n_bands as f64).abs() <= 1e-5,
            "B3 DOS IDOS total mismatch: {total_states_idos} vs {}",
            2 * n_bands
        );
        assert!(
            (total_states_trap - 2.0 * n_bands as f64).abs() <= 1e-4,
            "B3 DOS trapezoid integral mismatch: {total_states_trap}"
        );

        let pdos = res.hubbard_pdos_ha(&e_grid, sigma).unwrap();
        assert_eq!(pdos.len(), 1);
        let pdos_trap: f64 = pdos[0]
            .windows(2)
            .map(|w| 0.5 * (w[0] + w[1]) * de_step)
            .sum();
        let expected_pdos_weight: f64 = test_pts
            .iter()
            .zip(&res.hubbard_projections)
            .map(|(pt, p)| {
                let s: f64 = p.as_slice().iter().map(|z| z.norm_sqr()).sum();
                2.0 * pt.weight * s
            })
            .sum();
        assert!(
            (pdos_trap - expected_pdos_weight).abs() <= 1e-4,
            "B3 PDOS integral mismatch: {pdos_trap} vs {expected_pdos_weight}"
        );
        println!(
            "GATE B3 PASS (mb={is_mb}): TR={max_tr:.3e} Ha, k+G={max_g:.3e} Ha, MPI_np2={max_mpi:.3e} Ha, IDOS={total_states_idos:.6}, PDOS_int={pdos_trap:.6}"
        );
    }
}

// ============================================================================
// Gate B5: Negative & Fail-Closed Guards + D1(a) Metallic Rejection
// ============================================================================

#[test]
fn gate_b5_negative_fail_closed_guards_and_d1a_metallic_rejection() {
    let m_pp = metal_upf();
    let o_pp = anion_upf();
    let pots = [
        SpeciesPotential {
            label: "M",
            potential: &m_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &o_pp,
        },
    ];
    let (cell, atoms) = skewed_metal_oxide();
    let kpts = vec![KPoint {
        fractional: [0.25, 0.125, 0.0],
        weight: 1.0,
    }];
    let n_bands = 8usize;

    // B5-N1: Direct non-staged pure-PW and PW+AO NSCF with [hubbard] (both U>0 and U=0) MUST fail closed!
    for is_mb in [false, true] {
        for u_val in [0.15, 0.0] {
            let mb = is_mb.then(|| mb_pswfc(5.0));
            let ecut = if is_mb { 2.5 } else { 4.5 };
            let opts = make_options(
                ecut,
                mb,
                Some(hubbard_model(u_val, ProjectorKind::OrthoAtomic)),
                None,
                Some(n_bands),
            );
            let scf = run_fd_scf(&cell, &atoms, &pots, &opts, kpts.clone(), 1e-12);
            let input = StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &opts,
            };
            let err = nscf::nscf_with(input, &scf.density, &kpts, n_bands, 1e-8, &SERIAL)
                .unwrap_err()
                .to_string();
            assert!(
                err.to_lowercase().contains("hubbard"),
                "B5-N1 direct NSCF (mb={is_mb}, U={u_val}) must fail closed naming hubbard, got: {err}"
            );
        }
    }

    // Build a valid frozen PW+AO state for provenance / tampering checks.
    let mb_cfg = mb_pswfc(5.0);
    let opts_mb = make_options(
        2.5,
        Some(mb_cfg.clone()),
        Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
        None,
        Some(n_bands),
    );
    let scf_mb = run_fd_scf(&cell, &atoms, &pots, &opts_mb, kpts.clone(), 1e-16);
    let mk_mb = || StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &pots,
        options: &opts_mb,
    };
    let frozen_ok =
        FrozenHubbard::from_electronic_run(&mk_mb(), &scf_mb, DEFAULT_OCCUPATION_TOLERANCE)
            .unwrap();

    // B5-N2a: Tampered provenance SHA-256
    let mut bad_sha = frozen_ok.clone();
    bad_sha.tamper_provenance_sha_for_test();
    let e = nscf_frozen_hubbard_staged_with(
        mk_mb(),
        &scf_mb.density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Dense,
        &bad_sha,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("provenance SHA-256"),
        "expected provenance SHA error, got: {e}"
    );

    // B5-N2b: Tampered V_frozen
    let mut bad_v = frozen_ok.clone();
    bad_v.tamper_v_frozen_for_test();
    let e = nscf_frozen_hubbard_staged_with(
        mk_mb(),
        &scf_mb.density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Dense,
        &bad_v,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("v_frozen SHA-256"),
        "expected v_frozen tamper error, got: {e}"
    );

    // B5-N2c: Mismatched U_eff
    let mut opts_diff_u = opts_mb.clone();
    opts_diff_u.hubbard = Some(Box::new(hubbard_model(0.20, ProjectorKind::OrthoAtomic)));
    let e = nscf_frozen_hubbard_staged_with(
        StartInput {
            options: &opts_diff_u,
            ..mk_mb()
        },
        &scf_mb.density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Dense,
        &frozen_ok,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("U_eff") || e.contains("model"),
        "expected U_eff mismatch error, got: {e}"
    );

    // B5-N2d: Mismatched projector kind (Atomic vs OrthoAtomic)
    let mut opts_diff_proj = opts_mb.clone();
    opts_diff_proj.hubbard = Some(Box::new(hubbard_model(0.15, ProjectorKind::Atomic)));
    let e = nscf_frozen_hubbard_staged_with(
        StartInput {
            options: &opts_diff_proj,
            ..mk_mb()
        },
        &scf_mb.density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Dense,
        &frozen_ok,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("projector mismatch"),
        "expected projector mismatch error, got: {e}"
    );

    // B5-N2e: Basis mismatch (PW+AO frozen state into pure-PW NSCF, or different ecut_aug)
    let mut opts_pw_mismatch = opts_mb.clone();
    opts_pw_mismatch.mixed_basis = None;
    let e = nscf_frozen_hubbard_staged_with(
        StartInput {
            options: &opts_pw_mismatch,
            ..mk_mb()
        },
        &scf_mb.density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Dense,
        &frozen_ok,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("basis"),
        "expected basis mismatch error, got: {e}"
    );

    // B5-N2f: Tampered density
    let mut bad_density = scf_mb.density.clone();
    bad_density[0][[0, 0, 0]] += 1e-4;
    let e = nscf_frozen_hubbard_staged_with(
        mk_mb(),
        &bad_density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Dense,
        &frozen_ok,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("density SHA-256"),
        "expected density SHA mismatch error, got: {e}"
    );

    // B5-N2g: Chebyshev on PW+AO + U remains closed
    let e = nscf_frozen_hubbard_staged_with(
        mk_mb(),
        &scf_mb.density,
        &kpts,
        n_bands,
        1e-8,
        BandSolver::Chebyshev,
        &frozen_ok,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("chebyshev"),
        "expected chebyshev rejection, got: {e}"
    );

    // B5-N3: Unconverged SCF or occupation residual > tau_n fails closed
    let mut unconv = run_fd_scf(&cell, &atoms, &pots, &opts_mb, kpts.clone(), 1e-11);
    unconv.converged = false;
    let e = FrozenHubbard::from_electronic_run(&mk_mb(), &unconv, DEFAULT_OCCUPATION_TOLERANCE)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("unconverged"),
        "expected unconverged SCF rejection, got: {e}"
    );
    let e = FrozenHubbard::from_electronic_run(&mk_mb(), &scf_mb, 0.0)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("tau_n"),
        "expected tau_n residual rejection, got: {e}"
    );

    // B5-N4: Singular O(k') at NSCF k-point with OrthoAtomic fails closed at SINGULAR_TOLERANCE (1e-10)
    // Construct two nearly coincident M atoms (delta = 1e-7 frac -> identical AO columns -> lambda_min ~ 0 <= 1e-10).
    let sing_atoms = [
        Atom::new("M", [0.1, 0.1, 0.1]),
        Atom::new("M", [0.1 + 1e-7, 0.1, 0.1]),
    ];
    let sing_pots = [SpeciesPotential {
        label: "M",
        potential: &m_pp,
    }];
    let basis_sing = PlaneWaveBasis::at_k(&cell, Hartree(3.0), [0.1, 0.2, 0.3]).unwrap();
    let sing_channels = vec![
        dft_physics::hubbard::AoChannel {
            atom: 0,
            position_cartesian_bohr: cell
                .fractional_to_cartesian_bohr(sing_atoms[0].fractional_position),
            potential: &m_pp,
            channel: 1,
            l: 2,
        },
        dft_physics::hubbard::AoChannel {
            atom: 1,
            position_cartesian_bohr: cell
                .fractional_to_cartesian_bohr(sing_atoms[1].fractional_position),
            potential: &m_pp,
            channel: 1,
            l: 2,
        },
    ];
    let ao_sing = hubbard_projectors::atomic_orbital_columns(
        &basis_sing,
        cell.volume_bohr3(),
        &sing_channels,
        opts_mb.radial_even_rule,
    )
    .unwrap();
    let sing_err = hubbard_projectors::hubbard_columns(
        &ao_sing,
        &(0..10).collect::<Vec<_>>(),
        ProjectorKind::OrthoAtomic,
        0,
    )
    .unwrap_err()
    .to_string();
    assert!(
        sing_err.contains("1e-10") || sing_err.contains("linearly dependent"),
        "B5-N4 expected SINGULAR_TOLERANCE fail-closed error, got: {sing_err}"
    );
    let _ = sing_pots;

    // B5-N5a: Stage 1B D1(a) rejects odd-electron metallic cell
    let odd_pp = odd_metal_upf();
    let odd_pots = [SpeciesPotential {
        label: "M",
        potential: &odd_pp,
    }];
    let odd_atoms = vec![Atom::new("M", [0.1, 0.1, 0.1])];
    let odd_opts = make_options(
        4.0,
        None,
        Some(HubbardModel {
            projector: ProjectorKind::OrthoAtomic,
            mixing: HubbardMixing::Joint,
            shells: vec![HubbardShell {
                species: "M".into(),
                channel: 1,
                u_ha: 0.1,
                j_ha: 0.0,
            }],
        }),
        None,
        Some(6),
    );
    let e = solve_fixed_insulator_hubbard_staged(
        StartInput {
            cell: &cell,
            atoms: &odd_atoms,
            potentials: &odd_pots,
            options: &odd_opts,
        },
        scf_profile(1e-8),
        &kpts,
        DEFAULT_INSULATOR_MIN_GAP_HA,
        &SERIAL,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("even positive integer"),
        "expected odd-electron D1(a) rejection, got: {e}"
    );

    // B5-N5b: Stage 1B D1(a) rejects metallic / insufficient-gap state with ScfError::NonInsulating!
    // Use skewed_metal_oxide (4 + 2 = 6 electrons, partially filled 3d shell -> metallic / small gap).
    for is_mb in [false, true] {
        let mb = is_mb.then(|| mb_pswfc(5.0));
        let ecut = if is_mb { 2.5 } else { 4.5 };
        let met_opts = make_options(
            ecut,
            mb,
            Some(hubbard_model(0.15, ProjectorKind::OrthoAtomic)),
            None,
            Some(8),
        );
        let met_err = solve_fixed_insulator_hubbard_staged(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &pots,
                options: &met_opts,
            },
            scf_profile(1e-8),
            &kpts,
            0.5, // strict gap requirement larger than any metallic/small splitting
            &SERIAL,
        )
        .unwrap_err();
        assert!(
            matches!(met_err, ScfError::NonInsulating { .. }),
            "B5-N5b (mb={is_mb}) expected ScfError::NonInsulating, got: {met_err:?}"
        );
    }

    // B5-N5c: Public non-staged `electronic::run_with` rejects FixedUnpolarizedStaged,
    // and public `api::solve` rejects mixed_basis + hubbard + policy=None!
    let (ins_cell, ins_atoms) = insulator_cell();
    let im_pp = insulator_metal_upf();
    let io_pp = insulator_anion_upf();
    let ins_pots = [
        SpeciesPotential {
            label: "M",
            potential: &im_pp,
        },
        SpeciesPotential {
            label: "O",
            potential: &io_pp,
        },
    ];
    let opts_pub_pw = make_options(
        4.0,
        None,
        Some(hubbard_model(0.12, ProjectorKind::OrthoAtomic)),
        None,
        Some(6),
    );
    let e_pub_pw = electronic::run_with(
        StartInput {
            cell: &ins_cell,
            atoms: &ins_atoms,
            potentials: &ins_pots,
            options: &opts_pub_pw,
        },
        scf_profile(1e-8),
        &kpts,
        Policy::FixedUnpolarizedStaged { occupied_bands: 2 },
        &SERIAL,
    )
    .err()
    .expect("expected staged-only error")
    .to_string();
    assert!(
        e_pub_pw.contains("staged only"),
        "expected public staged-only rejection for pure-PW, got: {e_pub_pw}"
    );

    let opts_pub_mb = make_options(
        2.5,
        Some(mb_pswfc(5.0)),
        Some(hubbard_model(0.12, ProjectorKind::OrthoAtomic)),
        None,
        Some(6),
    );
    let e_pub_mb = api::solve(
        StartInput {
            cell: &ins_cell,
            atoms: &ins_atoms,
            potentials: &ins_pots,
            options: &opts_pub_mb,
        },
        Request::new(scf_profile(1e-8), kpts.clone()),
    )
    .err()
    .expect("expected staged-only error")
    .to_string();
    assert!(
        e_pub_mb.contains("staged only") && e_pub_mb.contains("hubbard"),
        "expected public staged-only rejection for PW+AO fixed-occ hubbard, got: {e_pub_mb}"
    );

    // B5-N6: Verify direct `k_driver` / `driver` pure-PW fixed-occ active-U still rejects!
    let e_kdrv = api::solve(
        StartInput {
            cell: &ins_cell,
            atoms: &ins_atoms,
            potentials: &ins_pots,
            options: &opts_pub_pw,
        },
        Request::new(scf_profile(1e-8), kpts),
    )
    .err()
    .expect("expected pure-PW scalar hubbard error")
    .to_string();
    assert!(
        e_kdrv.contains("hubbard"),
        "expected pure-PW scalar driver hubbard rejection, got: {e_kdrv}"
    );

    let _ = Arc::new(());
    println!(
        "GATE B5 PASS: all negative/fail-closed guards (direct NSCF, tamper SHA/V_U/density/U_eff/proj/basis, unconverged, tau_n, singular O(k'), D1(a) odd/metallic, public staged-only guards) verified"
    );
}
