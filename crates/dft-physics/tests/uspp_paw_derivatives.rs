//! USPP-S4a term-isolated gates of `dft_physics::uspp::derivatives` (ticket
//! USPP-S4, design `docs/roadmap/uspp-paw-design.md` 8.1 and 11.4 item 1):
//! frozen orbitals, frozen occupancy, frozen couplings and a frozen potential,
//! each analytic force term against central finite differences of its own
//! energy expression in the atom position, at h = 1e-3, 5e-4, 2.5e-4 Bohr.
//!
//! - `F^nl+S`: `L(tau) = sum_n w_n sum_ab (D_ab - eps_n q_ab) Re(conj(O_an)
//!   O_bn)` with `O = P(tau)^H psi` built by the independent projector table
//!   `stress::projector_k_gradient` (the SCF's formula, quadrature radial
//!   values);
//! - `F^aug`: `E(tau) = sum_ab rho_ab int V Q_ab^I(tau)` with the augmentation
//!   tables rebuilt at every displaced position.
//!
//! Gate: the error falls as h^2 (ratio of successive errors in [3, 5] where
//! it is above rounding) and the Richardson value `(4 D(h/2) - D(h)) / 3` of
//! the two smallest steps agrees with the analytic force to `<= 1e-8`
//! relative (largest component scale). Synthetic dataset only (SYNTHETIC
//! "Xx", generated at runtime, never a real pseudopotential).
use dft_basis::PlaneWaveBasis;
use dft_geometry::Cell;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{
    data::erf,
    hamiltonian::Species,
    stress::projector_k_gradient,
    uspp::{AugmentationTables, UsppSpeciesTables, accumulate_becsum, derivatives as d},
};
use dft_units::Hartree;
use dft_upf::Pseudopotential;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic ultrasoft dataset: Gaussian ion, projectors l = 0, 0, 1 with a
/// cross coupling, `Q_ij^L(r) = scale a_ij (1 + 0.2 L) r^(L+2) exp(-r^2/w^2)`
/// for every allowed L (the dataset of `dft-engine/tests/uspp_scf.rs`).
fn uspp_text(z: f64, scale: f64) -> String {
    let (points, rc) = (401, 1.6);
    let (end, r0) = (12.0_f64, 0.02_f64);
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * erf(r / rc) / r
            }
        })
        .collect();
    let ls = [0usize, 0, 1];
    let mut betas = String::new();
    for (i, &l) in ls.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let w = 1.2_f64;
    let amp = |i: usize, j: usize| scale * (0.25 + 0.05 * i as f64 + 0.04 * j as f64);
    let mut q = vec![0.; 9];
    let mut body = String::new();
    for i in 0..3 {
        for j in i..3 {
            if ls[i] == ls[j] {
                let v = amp(i, j) * PI.sqrt() * w.powi(3) / 4.;
                q[i * 3 + j] = v;
                q[j * 3 + i] = v;
            }
            for l in (ls[i].abs_diff(ls[j])..=ls[i] + ls[j]).step_by(2) {
                let v: Vec<f64> = r
                    .iter()
                    .map(|&r| {
                        amp(i, j)
                            * (1. + 0.2 * l as f64)
                            * r.powi(l as i32 + 2)
                            * (-r * r / (w * w)).exp()
                    })
                    .collect();
                body.push_str(&format!(
                    "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                    array(&v),
                    a = i + 1,
                    b = j + 1
                ));
            }
        }
    }
    let augmentation = format!(
        "<PP_AUGMENTATION q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION>",
        array(&q)
    );
    let chi = |l: i32, a: f64| {
        array(
            &r.iter()
                .map(|r| r.powi(l + 1) * (-a * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC test data, no real element.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>{augmentation}</PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&local),
        chi(0, 0.6),
        chi(1, 0.5),
        array(&rho),
    )
}

fn dataset() -> Pseudopotential {
    dft_upf::parse_upf_any_class(&uspp_text(4., 0.6)).unwrap()
}

fn cell() -> Cell {
    Cell::from_user_rows_bohr([[6.5, 0., 0.], [0.4, 6.8, 0.], [0., 0.3, 7.1]]).unwrap()
}
const BASE: [[f64; 3]; 2] = [[0.9, 1.4, 2.3], [4.1, 3.8, 5.0]];

/// Deterministic pseudo-random value in [-1, 1).
fn noise(i: usize) -> f64 {
    let x = (i as f64 * 12.9898 + 4.1414).sin() * 43758.5453;
    2. * (x - x.floor()) - 1.
}
fn symmetric(n: usize, seed: usize, diag: f64, off: f64) -> Vec<f64> {
    let mut m = vec![0.; n * n];
    for i in 0..n {
        for j in i..n {
            let v = if i == j {
                diag * (1. + 0.3 * noise(seed + i))
            } else {
                off * noise(seed + 31 * i + j)
            };
            m[i * n + j] = v;
            m[j * n + i] = v;
        }
    }
    m
}

/// Central-difference gate of one force component: the analytic value, the
/// three differences and their errors, h^2 ratios, Richardson error.
fn gate(label: &str, analytic: f64, scale: f64, energy: impl Fn(f64) -> f64) -> f64 {
    let steps = [1e-3, 5e-4, 2.5e-4];
    let fd: Vec<f64> = steps
        .iter()
        .map(|&h| -(energy(h) - energy(-h)) / (2. * h))
        .collect();
    let errors: Vec<f64> = fd.iter().map(|v| (v - analytic).abs()).collect();
    let richardson = (4. * fd[2] - fd[1]) / 3.;
    let relative = (richardson - analytic).abs() / scale;
    println!(
        "S4a term FD {label}: analytic {analytic:+.12e}; |err| h=1e-3 {:.2e}, 5e-4 {:.2e}, 2.5e-4 {:.2e}; ratios {:.2} {:.2}; Richardson rel {relative:.2e}",
        errors[0],
        errors[1],
        errors[2],
        errors[0] / errors[1],
        errors[1] / errors[2],
    );
    // h^2 convergence wherever the error is above the rounding floor.
    for w in errors.windows(2) {
        if w[1] > 1e-12 * scale {
            let ratio = w[0] / w[1];
            assert!((3.0..=5.0).contains(&ratio), "{label}: h^2 ratio {ratio}");
        }
    }
    assert!(
        relative <= 1e-8,
        "{label}: Richardson relative {relative:e}"
    );
    relative
}

fn species_at<'a>(pp: &'a Pseudopotential, positions: &'a [[f64; 3]]) -> Vec<Species<'a>> {
    positions
        .iter()
        .map(|p| Species {
            potential: pp,
            positions_bohr: std::slice::from_ref(p),
        })
        .collect()
}

#[test]
fn generalized_nonlocal_force_matches_frozen_orbital_differences() {
    let pp = dataset();
    let cell = cell();
    let volume = cell.volume_bohr3();
    let q_atom = UsppSpeciesTables::from_pseudopotential(&pp)
        .unwrap()
        .q_channels;
    for k in [[0.; 3], [0.21, -0.13, 0.37]] {
        let basis = PlaneWaveBasis::at_k(&cell, Hartree(3.0), k).unwrap();
        let ng = basis.momenta().len();
        let bands = 5;
        let mut psi = ComplexMatrix::zeros(ng, bands).unwrap();
        for j in 0..bands {
            for (i, g) in basis.momenta().iter().enumerate() {
                psi[(i, j)] =
                    C::new(noise(7 * i + 3 * j), noise(11 * i + 5 * j + 1)) / (1. + g.norm_squared);
            }
        }
        let weights = [0.9, 0.7, 0.55, 0.3, 0.];
        let eigenvalues = [-0.4, -0.15, 0.05, 0.3, 0.6];
        let n = q_atom.len().isqrt();
        // Full symmetric couplings (cross-l entries included, as D^eff).
        let couplings: Vec<Vec<f64>> = (0..2).map(|a| symmetric(n, 100 * a, 1.2, 0.3)).collect();
        let q = vec![q_atom.clone(), q_atom.clone()];
        let functional = |positions: &[[f64; 3]]| {
            let species = species_at(&pp, positions);
            let p = projector_k_gradient(&basis, volume, &species)
                .unwrap()
                .values;
            let mut total = 0.;
            let mut col = 0;
            for (atom, coupling) in couplings.iter().enumerate() {
                for band in 0..bands {
                    let o: Vec<C> = (0..n)
                        .map(|c| {
                            (0..ng)
                                .map(|i| p[(i, col + c)].conj() * psi[(i, band)])
                                .sum()
                        })
                        .collect();
                    for a in 0..n {
                        for b in 0..n {
                            let m = coupling[a * n + b] - eigenvalues[band] * q[atom][a * n + b];
                            total += weights[band] * m * (o[a].conj() * o[b]).re;
                        }
                    }
                }
                col += n;
            }
            total
        };
        let species = species_at(&pp, &BASE);
        let channels = d::atom_channels(&species);
        let mut record = vec![0.; d::record_len(&channels)];
        d::projector_record(
            &basis,
            volume,
            &species,
            &[None, None],
            &psi,
            &weights,
            &eigenvalues,
            &mut record,
        )
        .unwrap();
        // The record's occupancy is the SCF's becsum of the same projections.
        let p = projector_k_gradient(&basis, volume, &species)
            .unwrap()
            .values;
        let projection = {
            let rows = 2 * n;
            let mut m = ComplexMatrix::zeros(rows, bands).unwrap();
            for j in 0..bands {
                for c in 0..rows {
                    m[(c, j)] = (0..ng).map(|i| p[(i, c)].conj() * psi[(i, j)]).sum();
                }
            }
            m
        };
        let mut becsum = vec![0.; 2 * n * n];
        accumulate_becsum(&projection, &channels, &weights, &mut becsum).unwrap();
        let occupancy = d::record_occupancy(&channels, &record).unwrap();
        let flat: Vec<f64> = occupancy.concat();
        let defect = flat
            .iter()
            .zip(&becsum)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        println!("S4a record occupancy vs becsum (k {k:?}): max |diff| {defect:.2e}");
        assert!(defect <= 1e-13 * becsum.iter().fold(1., |m: f64, v| m.max(v.abs())));
        let forces = d::nonlocal_forces(
            &channels,
            std::slice::from_ref(&record),
            std::slice::from_ref(&couplings),
            &q,
        )
        .unwrap();
        let scale = forces.iter().flatten().fold(0., |m: f64, v| m.max(v.abs()));
        assert!(scale > 1e-4, "inactive term {scale:e}");
        for (atom, force) in forces.iter().enumerate() {
            for axis in 0..3 {
                gate(
                    &format!("F^nl+S k={k:?} atom {atom} axis {axis}"),
                    force[axis],
                    scale,
                    |h| {
                        let mut positions = BASE;
                        positions[atom][axis] += h;
                        functional(&positions)
                    },
                );
            }
        }
    }
}

#[test]
fn augmentation_force_matches_frozen_potential_differences() {
    let pp = dataset();
    let cell = cell();
    let volume = cell.volume_bohr3();
    let dense = PlaneWaveBasis::new(&cell, Hartree(12.0)).unwrap();
    let gvectors: Vec<[f64; 3]> = dense.vectors().iter().map(|g| g.cartesian).collect();
    let v: Vec<C> = dense
        .vectors()
        .iter()
        .enumerate()
        .map(|(i, g)| C::new(noise(3 * i), noise(5 * i + 2)) / (1. + 0.5 * g.norm_squared))
        .collect();
    let n = UsppSpeciesTables::from_pseudopotential(&pp)
        .unwrap()
        .channel_count;
    let rho: Vec<Vec<f64>> = (0..2)
        .map(|a| symmetric(n, 17 + 50 * a, 0.8, 0.25))
        .collect();
    let energy = |positions: &[[f64; 3]]| {
        let species = species_at(&pp, positions);
        let tables = AugmentationTables::new(&species, &gvectors, volume).unwrap();
        let integrals = tables.potential_integrals(&v).unwrap();
        integrals
            .iter()
            .zip(&rho)
            .map(|(i, r)| i.iter().zip(r).map(|(a, b)| a * b).sum::<f64>())
            .sum::<f64>()
    };
    let species = species_at(&pp, &BASE);
    let tables = AugmentationTables::new(&species, &gvectors, volume).unwrap();
    let gradients = tables.potential_integral_gradients(&v).unwrap();
    let forces = d::augmentation_forces(&[gradients], std::slice::from_ref(&rho)).unwrap();
    let scale = forces.iter().flatten().fold(0., |m: f64, v| m.max(v.abs()));
    assert!(scale > 1e-4, "inactive term {scale:e}");
    for (atom, force) in forces.iter().enumerate() {
        for axis in 0..3 {
            gate(
                &format!("F^aug atom {atom} axis {axis}"),
                force[axis],
                scale,
                |h| {
                    let mut positions = BASE;
                    positions[atom][axis] += h;
                    energy(&positions)
                },
            );
        }
    }
}

/// Norm-conserving atoms in a mixed set carry `q = 0` and their file `D^0`;
/// ultrasoft atoms the symmetrized `D^0` and `q` of the species tables.
#[test]
fn atom_couplings_follow_the_species_tables() {
    let pp = dataset();
    let species = species_at(&pp, &BASE);
    let (d0, q) = d::atom_couplings(&species).unwrap();
    let t = UsppSpeciesTables::from_pseudopotential(&pp).unwrap();
    assert_eq!(d0, vec![t.d0_channels.clone(), t.d0_channels]);
    assert_eq!(q, vec![t.q_channels.clone(), t.q_channels]);
    assert_eq!(d::atom_channels(&species), vec![5, 5]);
    assert_eq!(d::record_len(&[5, 5]), 2 * d::RECORD_MATRICES * 25);
}

// ---------------------------------------------------------------------------
// USPP-S4b: term-isolated frozen-orbital strain gates (design 8.2, 11.4 item
// 1). General (not only symmetric) strain `A(h) = (I + h e_a e_b^T) A` at
// fixed fractional positions and fixed Miller indices (`PlaneWaveBasis::
// in_cell`), so `dE/dh = Omega sigma_ab` for every one of the nine
// components; the gate is applied to the Richardson value (owner decision
// 2026-12-07).

fn strained(cell: &Cell, a: usize, b: usize, h: f64) -> Cell {
    let rows = cell.lattice_columns_bohr();
    // rows[i][j] = A_ij (columns are lattice vectors); A' = (I + h e_a e_b^T) A.
    let mut next = rows;
    for j in 0..3 {
        next[a][j] += h * rows[b][j];
    }
    Cell::from_user_rows_bohr(std::array::from_fn(|i| std::array::from_fn(|j| next[j][i]))).unwrap()
}

/// `-Omega sigma_ab` against `-dE/dh`, through the shared central-difference gate.
fn stress_gate(
    label: &str,
    tensor: [[f64; 3]; 3],
    volume: f64,
    energy: impl Fn(&Cell) -> f64,
    cell: &Cell,
) {
    let scale = volume * tensor.iter().flatten().fold(0., |m: f64, v| m.max(v.abs()));
    assert!(scale > 1e-4, "{label}: inactive term {scale:e}");
    for (a, row) in tensor.iter().enumerate() {
        for (b, &value) in row.iter().enumerate() {
            gate(
                &format!("{label} sigma_{a}{b}"),
                -volume * value,
                scale,
                |h| energy(&strained(cell, a, b, h)),
            );
        }
    }
}

#[test]
fn generalized_nonlocal_stress_matches_frozen_orbital_strain_differences() {
    let pp = dataset();
    let cell = cell();
    let volume = cell.volume_bohr3();
    let fractional: Vec<[f64; 3]> = BASE
        .iter()
        .map(|p| cell.cartesian_bohr_to_fractional(*p))
        .collect();
    let q_atom = UsppSpeciesTables::from_pseudopotential(&pp)
        .unwrap()
        .q_channels;
    for k in [[0.; 3], [0.21, -0.13, 0.37]] {
        let basis = PlaneWaveBasis::at_k(&cell, Hartree(3.0), k).unwrap();
        let ng = basis.momenta().len();
        let bands = 5;
        let mut psi = ComplexMatrix::zeros(ng, bands).unwrap();
        for j in 0..bands {
            for (i, g) in basis.momenta().iter().enumerate() {
                psi[(i, j)] =
                    C::new(noise(7 * i + 3 * j), noise(11 * i + 5 * j + 1)) / (1. + g.norm_squared);
            }
        }
        let weights = [0.9, 0.7, 0.55, 0.3, 0.];
        let eigenvalues = [-0.4, -0.15, 0.05, 0.3, 0.6];
        let n = q_atom.len().isqrt();
        let couplings: Vec<Vec<f64>> = (0..2).map(|a| symmetric(n, 100 * a, 1.2, 0.3)).collect();
        let q = vec![q_atom.clone(), q_atom.clone()];
        let functional = |c: &Cell| {
            let b = basis.in_cell(c).unwrap();
            let positions: Vec<[f64; 3]> = fractional
                .iter()
                .map(|f| c.fractional_to_cartesian_bohr(*f))
                .collect();
            let species = species_at(&pp, &positions);
            let p = projector_k_gradient(&b, c.volume_bohr3(), &species)
                .unwrap()
                .values;
            let mut total = 0.;
            let mut col = 0;
            for (atom, coupling) in couplings.iter().enumerate() {
                for band in 0..bands {
                    let o: Vec<C> = (0..n)
                        .map(|c| {
                            (0..ng)
                                .map(|i| p[(i, col + c)].conj() * psi[(i, band)])
                                .sum()
                        })
                        .collect();
                    for a in 0..n {
                        for b in 0..n {
                            let m = coupling[a * n + b] - eigenvalues[band] * q[atom][a * n + b];
                            total += weights[band] * m * (o[a].conj() * o[b]).re;
                        }
                    }
                }
                col += n;
            }
            total
        };
        let species = species_at(&pp, &BASE);
        let channels = d::atom_channels(&species);
        let mut record = vec![0.; d::strain_record_len(&channels)];
        d::strain_record(
            &basis,
            volume,
            &species,
            &[None, None],
            &psi,
            &weights,
            &eigenvalues,
            &mut record,
        )
        .unwrap();
        // Its occupancy equals the force record's (same projections).
        let mut force_record = vec![0.; d::record_len(&channels)];
        d::projector_record(
            &basis,
            volume,
            &species,
            &[None, None],
            &psi,
            &weights,
            &eigenvalues,
            &mut force_record,
        )
        .unwrap();
        assert_eq!(
            d::strain_record_occupancy(&channels, &record).unwrap(),
            d::record_occupancy(&channels, &force_record).unwrap()
        );
        let tensor = d::nonlocal_stress(
            &channels,
            std::slice::from_ref(&record),
            std::slice::from_ref(&couplings),
            &q,
            volume,
        )
        .unwrap();
        stress_gate(
            &format!("S4b sigma^nl+S k={k:?}"),
            tensor,
            volume,
            functional,
            &cell,
        );
    }
}

#[test]
fn augmentation_stress_matches_frozen_potential_strain_differences() {
    let pp = dataset();
    let cell = cell();
    let volume = cell.volume_bohr3();
    let fractional: Vec<[f64; 3]> = BASE
        .iter()
        .map(|p| cell.cartesian_bohr_to_fractional(*p))
        .collect();
    let dense = PlaneWaveBasis::new(&cell, Hartree(12.0)).unwrap();
    let gvectors: Vec<[f64; 3]> = dense.vectors().iter().map(|g| g.cartesian).collect();
    // V(G) fixed per Miller index under strain.
    let v: Vec<C> = dense
        .vectors()
        .iter()
        .enumerate()
        .map(|(i, g)| C::new(noise(3 * i), noise(5 * i + 2)) / (1. + 0.5 * g.norm_squared))
        .collect();
    let n = UsppSpeciesTables::from_pseudopotential(&pp)
        .unwrap()
        .channel_count;
    let rho: Vec<Vec<f64>> = (0..2)
        .map(|a| symmetric(n, 17 + 50 * a, 0.8, 0.25))
        .collect();
    let energy = |c: &Cell| {
        let b = dense.in_cell(c).unwrap();
        let g: Vec<[f64; 3]> = b.vectors().iter().map(|g| g.cartesian).collect();
        let positions: Vec<[f64; 3]> = fractional
            .iter()
            .map(|f| c.fractional_to_cartesian_bohr(*f))
            .collect();
        let species = species_at(&pp, &positions);
        let tables = AugmentationTables::new(&species, &g, c.volume_bohr3()).unwrap();
        tables
            .potential_integrals(&v)
            .unwrap()
            .iter()
            .zip(&rho)
            .map(|(i, r)| i.iter().zip(r).map(|(a, b)| a * b).sum::<f64>())
            .sum::<f64>()
    };
    let species = species_at(&pp, &BASE);
    let integrals = d::augmentation_strain_integrals(&species, &gvectors, &v).unwrap();
    let tensor = d::augmentation_stress(&[integrals], std::slice::from_ref(&rho), volume).unwrap();
    stress_gate("S4b sigma^aug", tensor, volume, energy, &cell);
}
