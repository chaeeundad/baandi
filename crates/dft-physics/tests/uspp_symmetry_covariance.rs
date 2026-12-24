//! USPP/PAW crystal-symmetry validation specification, local controls
//! (`docs/roadmap/uspp-paw-symmetry-spec.md`). Crystal symmetry is NOT
//! enabled for augmented runs. These tests pin the invariants that a future
//! Wigner-D symmetrization of the augmentation occupancies `rho_ij` must
//! satisfy, using BAANDI's own projector table (`NonlocalOperator`: channel
//! order of `uspp::channel_layout`, `(-i)^l Y_lm(q) beta(|q|) e^(-i q.tau)`),
//! BAANDI's `accumulate_becsum`, the operations of
//! `dft_geometry::symmetry::detect`, and the real-harmonic rotations
//! `D^l(R)` already used by the DFT+U symmetrizer:
//!
//! 1. covariance: for every operation `S = {R|t}` and atom `I`, the rotated
//!    Bloch state `psi'(r) = psi(S^-1 r)` at `k' = R k` gives
//!    `rho^{S(I)}(psi') = D(R) rho^I(psi) D(R)^T` (block-diagonal `D` over
//!    the channels);
//! 2. matched full-star mini-oracle: the becsum of the whole star
//!    `{S psi}` equals the group average
//!    `(1/|G|) sum_S D(R_S) rho^{S^-1(J)}(psi) D(R_S)^T` of the
//!    representative alone (what an irreducible-k run must reconstruct);
//! 3. time reversal: `psi*` at `-k` gives the same real becsum (the pairing
//!    used in production with `symmetry.mode = "off"`);
//! 4. negative controls: the transposed `D` breaks (1) for single
//!    operations; an identity atom map and a parity-free `D` for improper
//!    operations break (2). The transposed `D` cannot break (2): `D(R)^T =
//!    D(R^-1)` and the full group sum visits `S^-1` with the same atom map
//!    in this fixture, so orientation must be pinned per operation;
//! 5. augmentation density and `D^eff` (spec section 4, gate 2, local
//!    synthetic part): `n_aug` built by `AugmentationTables::density` from
//!    `D rho D^T` equals the rotated scalar field `exp(-i G.t) n_aug(R^-1 G)`,
//!    `int V' Q^{S(I)} = D (int V Q^I) D^T` for the rotated potential, and
//!    the full-star `n_aug` is invariant; transposed-`D` (operations with
//!    `R^2 != 1`), identity-atom-map and unsymmetrized controls fail.
//!
//! Synthetic UPF text only (projectors l = 0, 1, 2), never a real
//! pseudopotential. Exact arithmetic up to round-off: gates 1e-12 relative to
//! the largest becsum entry.
use dft_basis::PlaneWaveBasis;
use dft_geometry::{Atom, Cell, symmetry::SymmetryOperation};
use dft_numerics::linalg::ComplexMatrix as Matrix;
use dft_physics::{
    hamiltonian::{NonlocalOperator, Species},
    hubbard::rotation::{cartesian_rotation, real_harmonic_rotation},
    uspp::{accumulate_becsum, channel_layout},
};
use dft_units::Hartree;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

const LS: [usize; 3] = [0, 1, 2];
const GATE: f64 = 1e-12;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic ultrasoft UPF, projectors l = 0, 1, 2 (`q_with_l = T`).
fn uspp_text() -> String {
    let points = 801;
    let (end, r0) = (12.0_f64, 0.002_f64);
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0. {
                -8. / (1.5 * PI.sqrt())
            } else {
                -4. * dft_physics::data::erf(r / 1.5) / r
            }
        })
        .collect();
    let mut betas = String::new();
    for (i, &l) in LS.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (1.0 + 0.4 * i as f64)).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let w = 0.9_f64;
    let amp = |i: usize, j: usize| 0.3 + 0.1 * i as f64 + 0.07 * j as f64;
    let mut q = vec![0.; 9];
    let mut body = String::new();
    for i in 0..3 {
        for j in i..3 {
            if LS[i] == LS[j] {
                let v = amp(i, j) * PI.sqrt() * w.powi(3) / 4.;
                q[i * 3 + j] = v;
                q[j * 3 + i] = v;
            }
            for l in (LS[i].abs_diff(LS[j])..=LS[i] + LS[j]).step_by(2) {
                let v: Vec<f64> = r
                    .iter()
                    .map(|&r| amp(i, j) * r.powi(l as i32 + 2) * (-r * r / (w * w)).exp())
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
    let body = format!("<PP_Q>{}</PP_Q>{body}", array(&q));
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC ultrasoft test data; not a real pseudopotential.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="US" relativistic="scalar" is_ultrasoft="T" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="2" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="4" l_local="-1" mesh_size="{points}" number_of_wfc="0" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0 0 0 4 0 0 0 6</PP_DIJ><PP_AUGMENTATION q_with_l="T" nqf="0" nqlc="5">{body}</PP_AUGMENTATION></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&local),
        array(&vec![0.; points]),
    )
}

/// Diamond structure (fcc, two equal atoms): space group Fd-3m, 48
/// operations, half of them with a fractional translation that swaps the
/// atoms, including the improper ones (inversion about the bond centre).
fn diamond() -> (Cell, Vec<Atom>) {
    let a = 7.0;
    (
        Cell::from_user_rows_bohr([
            [0.0, a / 2.0, a / 2.0],
            [a / 2.0, 0.0, a / 2.0],
            [a / 2.0, a / 2.0, 0.0],
        ])
        .unwrap(),
        vec![Atom::new("Xx", [0.0; 3]), Atom::new("Xx", [0.25; 3])],
    )
}

const CUTOFF: f64 = 5.0;
const K: [f64; 3] = [0.13, -0.21, 0.07];
const BANDS: usize = 3;

fn mat3(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| a[i][j] * v[j]).sum())
}

/// One operation in Cartesian form with the atom image it induces.
struct Op {
    rotation: [[f64; 3]; 3],
    translation: [f64; 3],
    image: Vec<usize>,
    det: f64,
    raw: SymmetryOperation,
}

fn operations(cell: &Cell, atoms: &[Atom]) -> Vec<Op> {
    let a = cell.lattice_columns_bohr();
    let ops = dft_geometry::symmetry::detect(cell, atoms, 1e-6).unwrap();
    ops.into_iter()
        .map(|o| {
            let rotation = cartesian_rotation(&a, &o.rotation).unwrap();
            let det = rotation[0][0]
                * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
                - rotation[0][1]
                    * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
                + rotation[0][2]
                    * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
            // Atom image from the positions (x' = R x + t mod lattice),
            // checked against the detector's permutation.
            let image: Vec<usize> = atoms
                .iter()
                .map(|at| {
                    let x = at.fractional_position;
                    let y: [f64; 3] = std::array::from_fn(|i| {
                        (0..3)
                            .map(|j| f64::from(o.rotation[i][j]) * x[j])
                            .sum::<f64>()
                            + o.translation[i]
                    });
                    atoms
                        .iter()
                        .position(|b| {
                            (0..3).all(|i| {
                                let d = y[i] - b.fractional_position[i];
                                (d - d.round()).abs() < 1e-9
                            })
                        })
                        .expect("atom image")
                })
                .collect();
            assert_eq!(image, o.atom_permutation, "detector atom permutation");
            Op {
                rotation,
                translation: mat3(&a, o.translation),
                image,
                det,
                raw: o,
            }
        })
        .collect()
}

/// Block-diagonal `D` over one atom's channels (`channel_layout(LS)`),
/// row-major `nc x nc`. `parity`: false drops the `(-1)^l` of an improper
/// operation (negative control).
fn channel_d(r: &[[f64; 3]; 3], det: f64, parity: bool) -> Vec<f64> {
    let proper: [[f64; 3]; 3] = if parity {
        *r
    } else {
        std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * det))
    };
    let layout = channel_layout(&LS);
    let nc = layout.len();
    let mut out = vec![0.; nc * nc];
    let mut at = 0;
    for &l in &LS {
        let d = 2 * l + 1;
        let block = real_harmonic_rotation(l, &proper).unwrap();
        for a in 0..d {
            for b in 0..d {
                out[(at + a) * nc + at + b] = block[a * d + b];
            }
        }
        at += d;
    }
    out
}

/// `D rho D^T` (or `D^T rho D` with `transpose`) of one `nc x nc` block.
fn rotate(d: &[f64], rho: &[f64], nc: usize, transpose: bool) -> Vec<f64> {
    let dd = |i: usize, j: usize| {
        if transpose {
            d[j * nc + i]
        } else {
            d[i * nc + j]
        }
    };
    let mut out = vec![0.; nc * nc];
    for i in 0..nc {
        for j in 0..nc {
            let mut s = 0.;
            for a in 0..nc {
                for b in 0..nc {
                    s += dd(i, a) * rho[a * nc + b] * dd(j, b);
                }
            }
            out[i * nc + j] = s;
        }
    }
    out
}

/// Per-atom becsum blocks of the bands `c` (columns over `basis`) with
/// weights 1, through BAANDI's projector table and `accumulate_becsum`.
fn becsum(
    cell: &Cell,
    atoms: &[Atom],
    pp: &dft_upf::Pseudopotential,
    basis: &PlaneWaveBasis,
    c: &Matrix,
) -> Vec<Vec<f64>> {
    let a = cell.lattice_columns_bohr();
    let positions: Vec<[f64; 3]> = atoms
        .iter()
        .map(|at| mat3(&a, at.fractional_position))
        .collect();
    let species = [Species {
        potential: pp,
        positions_bohr: &positions,
    }];
    let nl = NonlocalOperator::new(basis, cell.volume_bohr3(), &species).unwrap();
    let n = basis.momenta().len();
    let np = nl.projector_count();
    let p = Matrix::new(
        n,
        np,
        nl.projector_rows(&(0..n).collect::<Vec<_>>()).unwrap(),
    )
    .unwrap();
    let mut b = Matrix::zeros(np, c.cols()).unwrap();
    for band in 0..c.cols() {
        for ch in 0..np {
            let mut s = C::default();
            for i in 0..n {
                s += p[(i, ch)].conj() * c[(i, band)];
            }
            b[(ch, band)] = s;
        }
    }
    let channels: Vec<usize> = nl.atoms().iter().map(|a| a.channel_count()).collect();
    let mut flat = vec![0.; channels.iter().map(|n| n * n).sum()];
    accumulate_becsum(&b, &channels, &vec![1.; c.cols()], &mut flat).unwrap();
    let mut out = Vec::new();
    let mut at = 0;
    for &nc in &channels {
        out.push(flat[at..at + nc * nc].to_vec());
        at += nc * nc;
    }
    out
}

/// Deterministic, non-symmetric Bloch coefficients at the representative k.
fn representative(basis: &PlaneWaveBasis) -> Matrix {
    let n = basis.momenta().len();
    let mut c = Matrix::zeros(n, BANDS).unwrap();
    for j in 0..BANDS {
        for i in 0..n {
            c[(i, j)] = C::new(
                ((i * 3 + j * 5 + 1) as f64).sin(),
                ((i * 7 + j + 2) as f64).cos(),
            ) / (1. + basis.momenta()[i].norm_squared);
        }
    }
    c
}

fn index_of(basis: &PlaneWaveBasis, q: [f64; 3]) -> usize {
    basis
        .momenta()
        .iter()
        .position(|g| (0..3).all(|i| (g.cartesian[i] - q[i]).abs() < 1e-9))
        .expect("rotated momentum in the rotated basis")
}

/// `psi'(r) = psi(S^-1 r)`: `c'(R q) = c(q) exp(-i (R q).t)` at `k' = R k`.
fn rotated(cell: &Cell, op: &Op, basis: &PlaneWaveBasis, c: &Matrix) -> (PlaneWaveBasis, Matrix) {
    let k_rot = op.raw.reciprocal_action(K);
    let target = PlaneWaveBasis::at_k(cell, Hartree(CUTOFF), k_rot).unwrap();
    assert_eq!(target.momenta().len(), basis.momenta().len());
    let mut out = Matrix::zeros(basis.momenta().len(), c.cols()).unwrap();
    for (i, g) in basis.momenta().iter().enumerate() {
        let q = mat3(&op.rotation, g.cartesian);
        let j = index_of(&target, q);
        let phase = C::from_polar(1., -(0..3).map(|x| q[x] * op.translation[x]).sum::<f64>());
        for band in 0..c.cols() {
            out[(j, band)] = c[(i, band)] * phase;
        }
    }
    (target, out)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}
fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

struct Setup {
    cell: Cell,
    atoms: Vec<Atom>,
    pp: dft_upf::Pseudopotential,
    ops: Vec<Op>,
    basis: PlaneWaveBasis,
    c: Matrix,
    rho: Vec<Vec<f64>>,
    nc: usize,
}

fn setup() -> Setup {
    let (cell, atoms) = diamond();
    let pp = dft_upf::parse_upf_any_class(&uspp_text()).unwrap();
    let ops = operations(&cell, &atoms);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(CUTOFF), K).unwrap();
    let c = representative(&basis);
    let rho = becsum(&cell, &atoms, &pp, &basis, &c);
    let nc = channel_layout(&LS).len();
    Setup {
        cell,
        atoms,
        pp,
        ops,
        basis,
        c,
        rho,
        nc,
    }
}

/// Becsum of the whole star `{S psi}` (each element weight 1/|G|).
fn star_becsum(s: &Setup) -> Vec<Vec<f64>> {
    let g = s.ops.len() as f64;
    let mut out = vec![vec![0.; s.nc * s.nc]; s.atoms.len()];
    for op in &s.ops {
        let (b, c) = rotated(&s.cell, op, &s.basis, &s.c);
        for (acc, r) in out.iter_mut().zip(becsum(&s.cell, &s.atoms, &s.pp, &b, &c)) {
            for (x, y) in acc.iter_mut().zip(r) {
                *x += y / g;
            }
        }
    }
    out
}

/// Group average of the representative's becsum with a choice of `D`,
/// orientation and atom map.
fn symmetrized(s: &Setup, transpose: bool, permute: bool, parity: bool) -> Vec<Vec<f64>> {
    let g = s.ops.len() as f64;
    let mut out = vec![vec![0.; s.nc * s.nc]; s.atoms.len()];
    for op in &s.ops {
        let d = channel_d(&op.rotation, op.det, parity);
        for (i, rho) in s.rho.iter().enumerate() {
            let j = if permute { op.image[i] } else { i };
            for (x, y) in out[j].iter_mut().zip(rotate(&d, rho, s.nc, transpose)) {
                *x += y / g;
            }
        }
    }
    out
}

#[test]
fn diamond_fixture_has_the_full_group_with_improper_and_swapping_operations() {
    let s = setup();
    let improper = s.ops.iter().filter(|o| o.det < 0.).count();
    let swapping = s.ops.iter().filter(|o| o.image[0] != 0).count();
    println!(
        "diamond: {} operations, {improper} improper, {swapping} swap the atoms; {} plane waves, {} channels per atom",
        s.ops.len(),
        s.basis.momenta().len(),
        s.nc
    );
    assert_eq!(s.ops.len(), 48);
    assert_eq!(improper, 24);
    assert_eq!(swapping, 24);
    for o in &s.ops {
        assert!((o.det.abs() - 1.).abs() < 1e-12);
    }
    assert_eq!(s.nc, 9);
}

#[test]
fn becsum_is_wigner_d_covariant_under_every_operation() {
    let s = setup();
    let scale = s.rho.iter().map(|r| max_abs(r)).fold(0., f64::max);
    assert!(scale > 1e-3, "nontrivial becsum");
    let (mut worst, mut transposed) = (0.0_f64, 0.0_f64);
    for op in &s.ops {
        let (b, c) = rotated(&s.cell, op, &s.basis, &s.c);
        let rho_rot = becsum(&s.cell, &s.atoms, &s.pp, &b, &c);
        let d = channel_d(&op.rotation, op.det, true);
        for (i, rho) in s.rho.iter().enumerate() {
            let expected = rotate(&d, rho, s.nc, false);
            worst = worst.max(max_diff(&rho_rot[op.image[i]], &expected) / scale);
            let wrong = rotate(&d, rho, s.nc, true);
            transposed = transposed.max(max_diff(&rho_rot[op.image[i]], &wrong) / scale);
        }
    }
    println!(
        "covariance: max |rho^S(I)(S psi) - D rho^I D^T| / max|rho| = {worst:.2e}; control D^T rho D: {transposed:.2e}"
    );
    assert!(worst <= GATE, "{worst:e}");
    assert!(
        transposed > 1e-3,
        "D^T control not detected: {transposed:e}"
    );
}

#[test]
fn full_star_becsum_equals_the_symmetrized_representative_and_controls_fail() {
    let s = setup();
    let full = star_becsum(&s);
    let scale = full.iter().map(|r| max_abs(r)).fold(0., f64::max);
    let err = |candidate: &[Vec<f64>]| {
        full.iter()
            .zip(candidate)
            .map(|(a, b)| max_diff(a, b))
            .fold(0., f64::max)
            / scale
    };
    let good = err(&symmetrized(&s, false, true, true));
    let transposed = err(&symmetrized(&s, true, true, true));
    let unpermuted = err(&symmetrized(&s, false, false, true));
    let no_parity = err(&symmetrized(&s, false, true, false));
    let unsymmetrized = err(&s.rho);
    println!(
        "full star vs symmetrized representative: {good:.2e}; controls: D^T {transposed:.2e}, identity atom map {unpermuted:.2e}, no improper parity {no_parity:.2e}, unsymmetrized representative {unsymmetrized:.2e}"
    );
    assert!(good <= GATE, "{good:e}");
    // Each wrong convention must be caught by a wide margin. The transposed
    // D is not detectable by the full group average (see the module note);
    // the covariance test pins it.
    for (label, e) in [
        ("identity atom map", unpermuted),
        ("no improper parity", no_parity),
        ("unsymmetrized", unsymmetrized),
    ] {
        assert!(e > 1e-3, "{label} control not detected: {e:e}");
    }
    // The symmetrized becsum is invariant: one more group average is a no-op.
    let again = {
        let t = Setup {
            rho: full.clone(),
            ..setup()
        };
        symmetrized(&t, false, true, true)
    };
    let idempotent = full
        .iter()
        .zip(&again)
        .map(|(a, b)| max_diff(a, b))
        .fold(0., f64::max)
        / scale;
    println!("idempotence of the group average: {idempotent:.2e}");
    assert!(idempotent <= GATE, "{idempotent:e}");
}

/// Spec section 4 gate 1 with the implementation itself
/// (`uspp::symmetry::BecsumSymmetrizer`): its group average of the
/// representative's becsum equals the becsum of the full star of rotated
/// wavefunctions, its `channel_rotation` is covariant per operation, and
/// wrong transforms fail (transposed or parity-free `D` per operation,
/// identity atom map in the full-star comparison).
#[test]
fn implementation_symmetrizer_reproduces_the_full_star_becsum() {
    use dft_physics::uspp::symmetry::{BecsumSymmetrizer, channel_rotation};
    let s = setup();
    let a = s.cell.lattice_columns_bohr();
    let atom_ls = vec![LS.to_vec(); s.atoms.len()];
    let raw: Vec<SymmetryOperation> = s.ops.iter().map(|o| o.raw.clone()).collect();
    let sym = BecsumSymmetrizer::new(&a, &atom_ls, &raw).unwrap();
    let packed: Vec<f64> = s.rho.concat();
    let full: Vec<f64> = star_becsum(&s).concat();
    let scale = max_abs(&full);
    let out = sym.symmetrize(&packed).unwrap();
    let good = max_diff(&out, &full) / scale;
    let independent = max_diff(&out, &symmetrized(&s, false, true, true).concat()) / scale;
    let idempotent = max_diff(&sym.symmetrize(&out).unwrap(), &out) / scale;
    let mut identity_map = raw.clone();
    for o in &mut identity_map {
        o.atom_permutation = (0..s.atoms.len()).collect();
    }
    let unpermuted = BecsumSymmetrizer::new(&a, &atom_ls, &identity_map)
        .map(|z| max_diff(&z.symmetrize(&packed).unwrap(), &full) / scale);
    // Per-operation covariance with the implementation's D(R).
    let (mut cov, mut transposed, mut no_parity) = (0.0_f64, 0.0_f64, 0.0_f64);
    let rscale = s.rho.iter().map(|r| max_abs(r)).fold(0., f64::max);
    for op in &s.ops {
        let (b, c) = rotated(&s.cell, op, &s.basis, &s.c);
        let rho_rot = becsum(&s.cell, &s.atoms, &s.pp, &b, &c);
        let d = channel_rotation(&LS, &op.rotation).unwrap();
        let proper: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| op.rotation[i][j] * op.det));
        let dp = channel_rotation(&LS, &proper).unwrap();
        for (i, rho) in s.rho.iter().enumerate() {
            let target = &rho_rot[op.image[i]];
            cov = cov.max(max_diff(target, &rotate(&d, rho, s.nc, false)) / rscale);
            transposed = transposed.max(max_diff(target, &rotate(&d, rho, s.nc, true)) / rscale);
            no_parity = no_parity.max(max_diff(target, &rotate(&dp, rho, s.nc, false)) / rscale);
        }
    }
    println!(
        "implementation: full star {good:.2e}, vs test-side average {independent:.2e}, idempotence {idempotent:.2e}, per-op covariance {cov:.2e}; controls: identity atom map {unpermuted:?}, D^T {transposed:.2e}, no parity {no_parity:.2e}"
    );
    for e in [good, independent, idempotent, cov] {
        assert!(e <= GATE, "{e:e}");
    }
    // The identity-map set is either rejected or gives the wrong average.
    if let Ok(e) = unpermuted {
        assert!(e > 1e-3, "identity atom map not detected: {e:e}");
    }
    assert!(transposed > 1e-3, "{transposed:e}");
    assert!(no_parity > 1e-3, "{no_parity:e}");
}

#[test]
fn time_reversed_partner_has_the_same_becsum() {
    let s = setup();
    let minus = PlaneWaveBasis::at_k(&s.cell, Hartree(CUTOFF), K.map(|x| -x)).unwrap();
    let mut c = Matrix::zeros(minus.momenta().len(), BANDS).unwrap();
    for (i, g) in s.basis.momenta().iter().enumerate() {
        let j = index_of(&minus, g.cartesian.map(|x| -x));
        for band in 0..BANDS {
            c[(j, band)] = s.c[(i, band)].conj();
        }
    }
    let rho = becsum(&s.cell, &s.atoms, &s.pp, &minus, &c);
    let scale = s.rho.iter().map(|r| max_abs(r)).fold(0., f64::max);
    let e = s
        .rho
        .iter()
        .zip(&rho)
        .map(|(a, b)| max_diff(a, b))
        .fold(0., f64::max)
        / scale;
    println!("time reversal: max |rho(psi*, -k) - rho(psi, k)| / max|rho| = {e:.2e}");
    assert!(e <= GATE, "{e:e}");
}

// ---------------------------------------------------------------------------
// Spec section 4, gate 2 (local synthetic part): the augmentation density
// `n_aug(G) = sum_I sum_ab rho_ab^I Q_ab^I(G)` built by BAANDI's
// `AugmentationTables` from Wigner-D rotated occupancies must transform as a
// scalar field, and the dual map `V -> int V Q_ab^I` (the `D^eff` update)
// must rotate as `D M D^T`. For `S = {R|t}`, `f'(r) = f(S^-1 r)` has
// `f'(G) = exp(-i G.t) f(R^-1 G)`. A Gamma-centred sphere of G is closed
// under the point group, so `R^-1 G` is in the list.
// ---------------------------------------------------------------------------

/// Gamma-centred G sphere (Cartesian, Bohr^-1) closed under the point group.
const DENSE_CUTOFF: f64 = 4.0 * CUTOFF;

fn dense_gvectors(cell: &Cell) -> Vec<[f64; 3]> {
    PlaneWaveBasis::at_k(cell, Hartree(DENSE_CUTOFF), [0.; 3])
        .unwrap()
        .momenta()
        .iter()
        .map(|g| g.cartesian)
        .collect()
}

fn g_index(list: &[[f64; 3]], q: [f64; 3]) -> usize {
    list.iter()
        .position(|g| (0..3).all(|i| (g[i] - q[i]).abs() < 1e-9))
        .expect("rotated G in the closed sphere")
}

/// `f'(G_j) = exp(-i G_j.t) f(R^-1 G_j)` for one operation.
fn rotate_field(list: &[[f64; 3]], op: &Op, f: &[C]) -> Vec<C> {
    let inverse: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| op.rotation[j][i]));
    list.iter()
        .map(|&g| {
            let phase = C::from_polar(1., -(0..3).map(|x| g[x] * op.translation[x]).sum::<f64>());
            phase * f[g_index(list, mat3(&inverse, g))]
        })
        .collect()
}

/// Occupancies of the image state: `rho'^{S(I)} = D rho^I D^T` (or with an
/// identity atom map / transposed `D` for the controls).
fn rotated_blocks(
    s: &Setup,
    op: &Op,
    rho: &[Vec<f64>],
    transpose: bool,
    permute: bool,
) -> Vec<Vec<f64>> {
    let d = channel_d(&op.rotation, op.det, true);
    let mut out = vec![vec![0.; s.nc * s.nc]; rho.len()];
    for (i, block) in rho.iter().enumerate() {
        let j = if permute { op.image[i] } else { i };
        out[j] = rotate(&d, block, s.nc, transpose);
    }
    out
}

fn tables(s: &Setup, g: &[[f64; 3]]) -> dft_physics::uspp::AugmentationTables {
    let a = s.cell.lattice_columns_bohr();
    let positions: Vec<[f64; 3]> = s
        .atoms
        .iter()
        .map(|at| mat3(&a, at.fractional_position))
        .collect();
    let species = [Species {
        potential: &s.pp,
        positions_bohr: &positions,
    }];
    dft_physics::uspp::AugmentationTables::new(&species, g, s.cell.volume_bohr3()).unwrap()
}

fn density(t: &dft_physics::uspp::AugmentationTables, n: usize, rho: &[Vec<f64>]) -> Vec<C> {
    let mut out = vec![C::default(); n];
    t.density(rho, &mut out).unwrap();
    out
}

fn max_c(v: &[C]) -> f64 {
    v.iter().fold(0.0_f64, |m, z| m.max(z.norm()))
}
fn max_diff_c(a: &[C], b: &[C]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).norm()))
}

#[test]
fn augmentation_density_and_potential_integrals_are_covariant_per_operation() {
    let s = setup();
    let g = dense_gvectors(&s.cell);
    let t = tables(&s, &g);
    assert!(t.augmented(0) && t.augmented(1));
    let n = density(&t, g.len(), &s.rho);
    let n_scale = max_c(&n);
    // A deterministic potential with no symmetry.
    let v: Vec<C> = g
        .iter()
        .enumerate()
        .map(|(i, q)| {
            C::new(((i * 5 + 3) as f64).sin(), ((i * 11 + 1) as f64).cos())
                / (1. + q.iter().map(|x| x * x).sum::<f64>())
        })
        .collect();
    let m = t.potential_integrals(&v).unwrap();
    let m_scale = m.iter().map(|b| max_abs(b)).fold(0., f64::max);
    let contraction = |m: &[Vec<f64>], r: &[Vec<f64>]| -> f64 {
        m.iter()
            .zip(r)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
            .sum()
    };
    let e0 = contraction(&m, &s.rho);
    let (mut worst_n, mut worst_m, mut worst_e) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut min_transposed, mut min_unpermuted) = (f64::INFINITY, f64::INFINITY);
    let (mut higher_order, mut swapping) = (0, 0);
    for op in &s.ops {
        // n_aug of the rotated occupancies = rotated n_aug.
        let expected = rotate_field(&g, op, &n);
        let rho_r = rotated_blocks(&s, op, &s.rho, false, true);
        let e_n = max_diff_c(&density(&t, g.len(), &rho_r), &expected) / n_scale;
        worst_n = worst_n.max(e_n);
        // Dual: int V' Q^{S(I)} = D (int V Q^I) D^T.
        let v_r = rotate_field(&g, op, &v);
        let m_r = t.potential_integrals(&v_r).unwrap();
        let m_expected = rotated_blocks(&s, op, &m, false, true);
        let e_m = m_r
            .iter()
            .zip(&m_expected)
            .map(|(a, b)| max_diff(a, b))
            .fold(0., f64::max)
            / m_scale;
        worst_m = worst_m.max(e_m);
        // int V' n'_aug = int V n_aug through the packed contraction.
        let e_e = (contraction(&m_r, &rho_r) - e0).abs() / e0.abs();
        worst_e = worst_e.max(e_e);
        assert!(
            e_n <= GATE && e_m <= GATE && e_e <= GATE,
            "{:?}: {e_n:e} {e_m:e} {e_e:e}",
            op.raw.rotation
        );
        // Controls. A transposed D equals D(R^-1); it is wrong only when
        // R^2 != 1 (an involution is its own inverse, see the module note).
        let involution = (0..3).all(|i| {
            (0..3).all(|j| {
                let r2: f64 = (0..3).map(|k| op.rotation[i][k] * op.rotation[k][j]).sum();
                (r2 - if i == j { 1. } else { 0. }).abs() < 1e-12
            })
        });
        if !involution {
            higher_order += 1;
            let bad = rotated_blocks(&s, op, &s.rho, true, true);
            min_transposed =
                min_transposed.min(max_diff_c(&density(&t, g.len(), &bad), &expected) / n_scale);
        }
        if op.image[0] != 0 {
            swapping += 1;
            let bad = rotated_blocks(&s, op, &s.rho, false, false);
            min_unpermuted =
                min_unpermuted.min(max_diff_c(&density(&t, g.len(), &bad), &expected) / n_scale);
        }
    }
    println!(
        "n_aug covariance over {} ops on {} G: {worst_n:.2e}; D^eff (int V Q) covariance {worst_m:.2e}; contraction {worst_e:.2e}; controls (min over ops): transposed D {min_transposed:.2e} ({higher_order} ops with R^2 != 1), identity atom map {min_unpermuted:.2e} ({swapping} swapping ops)",
        s.ops.len(),
        g.len()
    );
    assert!(higher_order > 0 && swapping > 0);
    assert!(
        min_transposed > 1e-3,
        "transposed control not detected: {min_transposed:e}"
    );
    assert!(
        min_unpermuted > 1e-3,
        "atom-map control not detected: {min_unpermuted:e}"
    );
}

#[test]
fn augmentation_density_of_the_full_star_is_a_symmetric_scalar_field() {
    let s = setup();
    let g = dense_gvectors(&s.cell);
    let t = tables(&s, &g);
    let star = density(&t, g.len(), &star_becsum(&s));
    let from_symmetrized = density(&t, g.len(), &symmetrized(&s, false, true, true));
    let representative = density(&t, g.len(), &s.rho);
    let scale = max_c(&star);
    let invariance = |f: &[C]| {
        s.ops
            .iter()
            .map(|op| max_diff_c(&rotate_field(&g, op, f), f))
            .fold(0.0_f64, f64::max)
            / scale
    };
    let star_inv = invariance(&star);
    let matched = max_diff_c(&star, &from_symmetrized) / scale;
    let rep_inv = invariance(&representative);
    println!(
        "full-star n_aug: invariance {star_inv:.2e}, vs n_aug of the symmetrized representative {matched:.2e}; control: representative n_aug invariance {rep_inv:.2e}"
    );
    assert!(star_inv <= GATE, "{star_inv:e}");
    assert!(matched <= GATE, "{matched:e}");
    assert!(
        rep_inv > 1e-3,
        "unsymmetrized control not detected: {rep_inv:e}"
    );
}
