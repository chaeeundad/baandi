//! Unit properties of `uspp::symmetry::BecsumSymmetrizer` (spec
//! `docs/roadmap/uspp-paw-symmetry-spec.md`, section 8). Building block only:
//! not wired into any SCF, force or stress path.
//!
//! Synthetic symmetric blocks (deterministic generator), groups from
//! `dft_geometry::symmetry::detect` on a hexagonal hcp cell (P6_3/mmc, 24
//! operations, half with the screw/glide translation that swaps the atoms,
//! non-orthogonal lattice) and a two-species cubic cell (Pm-3m, 48
//! operations, different channel layouts per species, l up to 3). Exact
//! identities up to round-off: gate 1e-12 relative to the largest entry;
//! wrong-transform controls must exceed 1e-3.
use dft_geometry::{
    Atom, Cell,
    symmetry::{SpinAction, SymmetryOperation, detect},
};
use dft_physics::{
    hubbard::rotation::cartesian_rotation,
    uspp::{
        expand_channels,
        symmetry::{BecsumSymmetrizer, channel_rotation},
    },
};

const GATE: f64 = 1e-12;
const CONTROL: f64 = 1e-3;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}

fn nc(ls: &[usize]) -> usize {
    ls.iter().map(|l| 2 * l + 1).sum()
}

/// Packed symmetric blocks, one per atom, positive semidefinite (`X X^T`).
fn random_blocks(atom_ls: &[Vec<usize>], seed: u64) -> Vec<f64> {
    let mut g = Lcg(seed);
    let mut out = Vec::new();
    for ls in atom_ls {
        let n = nc(ls);
        let x: Vec<f64> = (0..n * 3).map(|_| g.next()).collect();
        for i in 0..n {
            for j in 0..n {
                out.push((0..3).map(|k| x[i * 3 + k] * x[j * 3 + k]).sum());
            }
        }
    }
    out
}

fn offsets(atom_ls: &[Vec<usize>]) -> Vec<usize> {
    let mut at = 0;
    atom_ls
        .iter()
        .map(|ls| {
            let o = at;
            at += nc(ls).pow(2);
            o
        })
        .collect()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}
fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
        }
    }
    out
}
fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = a[i * n + j];
        }
    }
    out
}
/// `D rho D^T`.
fn rotate(d: &[f64], rho: &[f64], n: usize) -> Vec<f64> {
    matmul(&matmul(d, rho, n), &transpose(d, n), n)
}

fn hcp() -> (Cell, Vec<Atom>) {
    let (a, c) = (5.0_f64, 8.2_f64);
    let cell = Cell::from_user_rows_bohr([
        [a, 0., 0.],
        [-a / 2., a * 3f64.sqrt() / 2., 0.],
        [0., 0., c],
    ])
    .unwrap();
    let atoms = vec![
        Atom::new("Xx", [1. / 3., 2. / 3., 0.25]),
        Atom::new("Xx", [2. / 3., 1. / 3., 0.75]),
    ];
    (cell, atoms)
}

fn cubic_two_species() -> (Cell, Vec<Atom>) {
    let a = 6.0;
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., a]]).unwrap();
    (
        cell,
        vec![Atom::new("Aa", [0.; 3]), Atom::new("Bb", [0.5; 3])],
    )
}

fn identity_op(atoms: usize) -> SymmetryOperation {
    SymmetryOperation {
        rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        translation: [0.; 3],
        atom_permutation: (0..atoms).collect(),
        spin_action: SpinAction::Identity,
        antiunitary: false,
        model_invariance_proof: "test",
    }
}

fn int_mul(a: &[[i32; 3]; 3], b: &[[i32; 3]; 3]) -> [[i32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Largest `|out^{S(I)} - D(R) out^I D(R)^T|` over the group, relative.
fn invariance_error(
    cell: &Cell,
    atom_ls: &[Vec<usize>],
    ops: &[SymmetryOperation],
    out: &[f64],
) -> f64 {
    let a = cell.lattice_columns_bohr();
    let off = offsets(atom_ls);
    let scale = max_abs(out);
    let mut worst = 0.0_f64;
    for o in ops {
        let r = cartesian_rotation(&a, &o.rotation).unwrap();
        for (i, ls) in atom_ls.iter().enumerate() {
            let n = nc(ls);
            let d = channel_rotation(ls, &r).unwrap();
            let j = o.atom_permutation[i];
            let rot = rotate(&d, &out[off[i]..off[i] + n * n], n);
            worst = worst.max(max_diff(&out[off[j]..off[j] + n * n], &rot) / scale);
        }
    }
    worst
}

#[test]
fn fixtures_have_the_expected_groups() {
    let (cell, atoms) = hcp();
    let ops = detect(&cell, &atoms, 1e-6).unwrap();
    let swapping = ops.iter().filter(|o| o.atom_permutation[0] != 0).count();
    let fractional = ops
        .iter()
        .filter(|o| o.translation.iter().any(|t| (t - t.round()).abs() > 1e-9))
        .count();
    println!(
        "hcp: {} operations, {swapping} swap the atoms, {fractional} with a fractional translation",
        ops.len()
    );
    assert_eq!(ops.len(), 24);
    assert_eq!(swapping, 12);
    assert!(fractional > 0);
    let (cell, atoms) = cubic_two_species();
    assert_eq!(detect(&cell, &atoms, 1e-6).unwrap().len(), 48);
}

#[test]
fn identity_group_returns_the_input_bit_for_bit() {
    let atom_ls = vec![vec![0, 1, 2], vec![0, 1, 2]];
    let (cell, _) = hcp();
    let s =
        BecsumSymmetrizer::new(&cell.lattice_columns_bohr(), &atom_ls, &[identity_op(2)]).unwrap();
    let rho = random_blocks(&atom_ls, 7);
    assert_eq!(s.symmetrize(&rho).unwrap(), rho);
}

#[test]
fn channel_rotation_composes_inverts_and_carries_inversion_parity() {
    let ls = vec![0, 1, 2, 3, 1];
    let n = nc(&ls);
    let (cell, atoms) = hcp();
    let a = cell.lattice_columns_bohr();
    let ops = detect(&cell, &atoms, 1e-6).unwrap();
    let d = |r: &[[i32; 3]; 3]| channel_rotation(&ls, &cartesian_rotation(&a, r).unwrap()).unwrap();
    let eye: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { 1. } else { 0. })
        .collect();
    let (mut compose, mut orthogonal, mut inverse) = (0.0_f64, 0.0_f64, 0.0_f64);
    for x in &ops {
        let dx = d(&x.rotation);
        orthogonal = orthogonal.max(max_diff(&matmul(&dx, &transpose(&dx, n), n), &eye));
        for y in &ops {
            let dxy = d(&int_mul(&x.rotation, &y.rotation));
            compose = compose.max(max_diff(&dxy, &matmul(&dx, &d(&y.rotation), n)));
            if int_mul(&x.rotation, &y.rotation) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
                inverse = inverse.max(max_diff(&d(&y.rotation), &transpose(&dx, n)));
            }
        }
    }
    // Inversion: D^l(-1) = (-1)^l, so D is diagonal +-1 by l.
    let inv = d(&[[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
    let parity: Vec<f64> = {
        let mut p = vec![0.; n * n];
        let mut at = 0;
        for &l in &ls {
            for m in 0..2 * l + 1 {
                p[(at + m) * n + at + m] = if l % 2 == 0 { 1. } else { -1. };
            }
            at += 2 * l + 1;
        }
        p
    };
    let inversion = max_diff(&inv, &parity);
    println!(
        "D(R): composition {compose:.2e}, orthogonality {orthogonal:.2e}, D(R^-1) = D(R)^T {inverse:.2e}, inversion parity {inversion:.2e}"
    );
    for e in [compose, orthogonal, inverse, inversion] {
        assert!(e <= GATE, "{e:e}");
    }
    // Control: composing in the wrong order is detected (the group is
    // non-abelian on these channels).
    let wrong = ops
        .iter()
        .flat_map(|x| ops.iter().map(move |y| (x, y)))
        .map(|(x, y)| {
            max_diff(
                &d(&int_mul(&x.rotation, &y.rotation)),
                &matmul(&d(&y.rotation), &d(&x.rotation), n),
            )
        })
        .fold(0., f64::max);
    println!("control D(R1 R2) vs D(R2) D(R1): {wrong:.2e}");
    assert!(wrong > CONTROL);
}

#[test]
fn group_average_is_symmetric_invariant_idempotent_and_conserves_trace_and_charge() {
    for (label, (cell, atoms), atom_ls) in [
        ("hcp", hcp(), vec![vec![0, 1, 2, 2, 3], vec![0, 1, 2, 2, 3]]),
        (
            "cubic two species",
            cubic_two_species(),
            vec![vec![0, 1, 3], vec![0, 0, 1, 2, 2]],
        ),
    ] {
        let ops = detect(&cell, &atoms, 1e-6).unwrap();
        let s = BecsumSymmetrizer::new(&cell.lattice_columns_bohr(), &atom_ls, &ops).unwrap();
        assert_eq!(s.order(), ops.len());
        let rho = random_blocks(&atom_ls, 11);
        let out = s.symmetrize(&rho).unwrap();
        let scale = max_abs(&out);
        let off = offsets(&atom_ls);
        // Exactly symmetric (real Hermitian).
        for (ls, &at) in atom_ls.iter().zip(&off) {
            let n = nc(ls);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(out[at + i * n + j], out[at + j * n + i]);
                }
            }
        }
        let invariant = invariance_error(&cell, &atom_ls, &ops, &out);
        let unsym = invariance_error(&cell, &atom_ls, &ops, &rho);
        let idempotent = max_diff(&s.symmetrize(&out).unwrap(), &out) / scale;
        // Trace per projector pair (i, j) with l_i = l_j, summed over the
        // atoms of one layout, and the augmentation charge sum q_ab rho_ab
        // with a q expanded from a radial matrix (D q D^T = q).
        let mut trace = 0.0_f64;
        let mut charge = 0.0_f64;
        for ls in atom_ls.iter().collect::<std::collections::BTreeSet<_>>() {
            let n = nc(ls);
            let np = ls.len();
            let radial: Vec<f64> = (0..np * np)
                .map(|k| {
                    let (i, j) = (k / np, k % np);
                    if ls[i] == ls[j] {
                        0.3 + 0.1 * (i + j) as f64
                    } else {
                        0.
                    }
                })
                .collect();
            let q = expand_channels(ls, &radial).unwrap();
            let sum = |v: &[f64], f: &dyn Fn(&[f64]) -> f64| -> f64 {
                atom_ls
                    .iter()
                    .zip(&off)
                    .filter(|(l, _)| *l == ls)
                    .map(|(_, &at)| f(&v[at..at + n * n]))
                    .sum()
            };
            let qrho = |b: &[f64]| (0..n * n).map(|k| q[k] * b[k]).sum::<f64>();
            charge = charge.max((sum(&out, &qrho) - sum(&rho, &qrho)).abs() / scale);
            let mut a0 = 0;
            for (i, &li) in ls.iter().enumerate() {
                let mut b0 = 0;
                for &lj in ls.iter().take(i + 1) {
                    if li == lj {
                        let tr = |b: &[f64]| {
                            (0..2 * li + 1)
                                .map(|m| b[(a0 + m) * n + b0 + m])
                                .sum::<f64>()
                        };
                        trace = trace.max((sum(&out, &tr) - sum(&rho, &tr)).abs() / scale);
                    }
                    b0 += 2 * lj + 1;
                }
                a0 += 2 * li + 1;
            }
        }
        println!(
            "{label}: |G| = {}, invariance {invariant:.2e} (unsymmetrized input {unsym:.2e}), idempotence {idempotent:.2e}, trace {trace:.2e}, charge {charge:.2e}",
            ops.len()
        );
        for e in [invariant, idempotent, trace, charge] {
            assert!(e <= GATE, "{label}: {e:e}");
        }
        assert!(unsym > CONTROL, "{label}: input already symmetric");
    }
}

#[test]
fn atom_permutation_is_applied_and_wrong_maps_are_detected() {
    // Pure translation group {E, T}: out^0 = out^1 = (rho^0 + rho^1) / 2.
    let atom_ls = vec![vec![0, 1, 2], vec![0, 1, 2]];
    let (cell, _) = hcp();
    let a = cell.lattice_columns_bohr();
    let mut t = identity_op(2);
    t.atom_permutation = vec![1, 0];
    t.translation = [0.5, 0., 0.];
    let s = BecsumSymmetrizer::new(&a, &atom_ls, &[identity_op(2), t]).unwrap();
    let rho = random_blocks(&atom_ls, 3);
    let out = s.symmetrize(&rho).unwrap();
    let m = nc(&atom_ls[0]).pow(2);
    let mean: Vec<f64> = (0..m).map(|k| 0.5 * (rho[k] + rho[m + k])).collect();
    let translation = max_diff(&out[..m], &mean).max(max_diff(&out[m..], &mean)) / max_abs(&mean);
    println!("translation group: {translation:.2e}");
    assert!(translation <= GATE, "{translation:e}");

    // hcp: identity and inverse atom maps give a non-invariant average.
    let (cell, atoms) = hcp();
    let a = cell.lattice_columns_bohr();
    let ops = detect(&cell, &atoms, 1e-6).unwrap();
    let rho = random_blocks(&atom_ls, 5);
    let mut identity_map = ops.clone();
    for o in &mut identity_map {
        o.atom_permutation = vec![0, 1];
    }
    let out = BecsumSymmetrizer::new(&a, &atom_ls, &identity_map)
        .unwrap()
        .symmetrize(&rho)
        .unwrap();
    let unpermuted = invariance_error(&cell, &atom_ls, &ops, &out);
    let good = invariance_error(
        &cell,
        &atom_ls,
        &ops,
        &BecsumSymmetrizer::new(&a, &atom_ls, &ops)
            .unwrap()
            .symmetrize(&rho)
            .unwrap(),
    );
    println!("hcp invariance: correct map {good:.2e}; control identity map {unpermuted:.2e}");
    assert!(good <= GATE);
    assert!(unpermuted > CONTROL, "{unpermuted:e}");
}

#[test]
fn unsupported_or_inconsistent_inputs_fail_closed() {
    let (cell, atoms) = hcp();
    let a = cell.lattice_columns_bohr();
    let ops = detect(&cell, &atoms, 1e-6).unwrap();
    let atom_ls = vec![vec![0, 1, 2], vec![0, 1, 2]];
    let err = |ops: &[SymmetryOperation], ls: &[Vec<usize>]| {
        BecsumSymmetrizer::new(&a, ls, ops).err().map(|e| e.0)
    };
    let check = |label: &str, got: Option<String>, needle: &str| {
        let msg = got.unwrap_or_else(|| panic!("{label}: accepted"));
        assert!(msg.contains(needle), "{label}: {msg}");
        println!("{label}: {msg}");
    };
    let mut swap = ops.clone();
    swap[3].spin_action = SpinAction::Swap;
    check("spin swap", err(&swap, &atom_ls), "spin-exchange");
    let mut anti = ops.clone();
    anti[5].antiunitary = true;
    check("antiunitary", err(&anti, &atom_ls), "antiunitary");
    check(
        "subset not closed",
        err(&ops[..ops.len() - 1], &atom_ls),
        "closed",
    );
    let mut dup = ops.clone();
    dup.push(ops[4].clone());
    check("duplicate", err(&dup, &atom_ls), "duplicate");
    let mut bad = ops.clone();
    bad[2].atom_permutation = vec![0, 0];
    check("broken permutation", err(&bad, &atom_ls), "permutation");
    check("empty group", err(&[], &atom_ls), "empty");
    check(
        "layout mismatch",
        err(&ops, &[vec![0, 1, 2], vec![0, 1]]),
        "channel layout",
    );
    check("l = 4", err(&ops, &[vec![4], vec![4]]), "l = 4");
    let no_identity: Vec<_> = ops
        .iter()
        .filter(|o| o.rotation != [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        .cloned()
        .collect();
    check("no identity", err(&no_identity, &atom_ls), "identity");
    // A rotation that is not orthogonal in this (hexagonal) lattice.
    let mut skew = vec![identity_op(2)];
    skew[0].rotation = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];
    let mut both = vec![identity_op(2)];
    both.extend(skew);
    let cubic = Cell::from_user_rows_bohr([[5., 0., 0.], [0., 6., 0.], [0., 0., 7.]]).unwrap();
    let got = BecsumSymmetrizer::new(&cubic.lattice_columns_bohr(), &atom_ls, &both)
        .err()
        .map(|e| e.0);
    check("non-orthogonal rotation", got, "orthogonal");
    let s = BecsumSymmetrizer::new(&a, &atom_ls, &ops).unwrap();
    let mut rho = random_blocks(&atom_ls, 9);
    check(
        "wrong length",
        s.symmetrize(&rho[1..]).err().map(|e| e.0),
        "length",
    );
    rho[1] += 1e-3;
    check(
        "non-symmetric block",
        s.symmetrize(&rho).err().map(|e| e.0),
        "not symmetric",
    );
    rho[1] = f64::NAN;
    check(
        "non-finite",
        s.symmetrize(&rho).err().map(|e| e.0),
        "finite",
    );
}

/// Pre-merge review of #225: the public rotation helper validates `l`, the
/// channel count and the rotation before any dimension arithmetic or
/// allocation; extreme input returns `Err` instead of panicking.
#[test]
fn channel_rotation_rejects_shears_extreme_l_and_oversize_layouts() {
    let id = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let shear = [[1., 0.25, 0.], [0., 1., 0.], [0., 0., 1.]];
    let scaled = [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]];
    let nan = [[f64::NAN, 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let inf = [[f64::INFINITY, 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let msg = |r: Result<Vec<f64>, _>| -> String {
        match r {
            Ok(_) => panic!("accepted"),
            Err(dft_physics::uspp::symmetry::BecsumSymmetryError(m)) => m,
        }
    };
    for (label, ls, r, needle) in [
        ("shear", vec![1], shear, "orthogonal"),
        ("scaled", vec![0], scaled, "orthogonal"),
        ("NaN", vec![1], nan, "finite"),
        ("infinite", vec![1], inf, "finite"),
        ("l = usize::MAX", vec![usize::MAX], id, "l = "),
        ("l = 4", vec![4], id, "l = 4"),
        (
            "l = usize::MAX after valid l",
            vec![0, 1, usize::MAX],
            id,
            "l = ",
        ),
        ("too many channels", vec![3; 147], id, "channels"),
        ("empty ls with a shear", vec![], shear, "orthogonal"),
    ] {
        let m = msg(channel_rotation(&ls, &r));
        assert!(m.contains(needle), "{label}: {m}");
        println!("{label}: {m}");
    }
    // Explicit contract: no projectors, no channels.
    assert_eq!(channel_rotation(&[], &id).unwrap(), Vec::<f64>::new());
    // Normal cases are unchanged: identity bit for bit, inversion parity.
    let ls = [0, 1, 2, 3];
    let n = nc(&ls);
    let d = channel_rotation(&ls, &id).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(d[i * n + j], if i == j { 1. } else { 0. });
        }
    }
    let inv = channel_rotation(&ls, &[[-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]]).unwrap();
    let mut at = 0;
    for &l in &ls {
        for m in 0..2 * l + 1 {
            let sign = if l % 2 == 0 { 1. } else { -1. };
            assert!((inv[(at + m) * n + at + m] - sign).abs() <= GATE);
        }
        at += 2 * l + 1;
    }
}

#[test]
fn symmetrizer_rejects_extreme_layouts_and_integer_overflow_without_panicking() {
    let (cell, atoms) = hcp();
    let a = cell.lattice_columns_bohr();
    let ops = detect(&cell, &atoms, 1e-6).unwrap();
    let err = |ls: &[Vec<usize>], ops: &[SymmetryOperation]| {
        BecsumSymmetrizer::new(&a, ls, ops).err().map(|e| e.0)
    };
    for (label, ls, needle) in [
        (
            "l = usize::MAX",
            vec![vec![usize::MAX], vec![usize::MAX]],
            "l = ",
        ),
        (
            "too many channels",
            vec![vec![3; 147], vec![3; 147]],
            "channels",
        ),
    ] {
        let m = err(&ls, &ops).unwrap_or_else(|| panic!("{label}: accepted"));
        assert!(m.contains(needle), "{label}: {m}");
        println!("{label}: {m}");
    }
    // Unimodular integer rotations whose product leaves i32.
    let mut big = identity_op(2);
    big.rotation = [[1, i32::MAX, 0], [0, 1, 0], [0, 0, 1]];
    let m = err(&[vec![0], vec![0]], &[identity_op(2), big]).expect("overflow accepted");
    assert!(m.contains("overflow"), "{m}");
    println!("composition overflow: {m}");
    // Extreme entries in the determinant: exact in i128, not unimodular.
    let mut wide = identity_op(2);
    wide.rotation = [
        [i32::MIN, i32::MAX, 0],
        [i32::MAX, i32::MIN, 0],
        [0, 0, i32::MIN],
    ];
    let m = err(&[vec![0], vec![0]], &[identity_op(2), wide]).expect("accepted");
    assert!(m.contains("unimodular"), "{m}");
    println!("extreme determinant: {m}");
    // Atoms without projectors: zero-size blocks, explicit contract.
    let s = BecsumSymmetrizer::new(&a, &[vec![], vec![]], &ops).unwrap();
    assert_eq!(s.packed_len(), 0);
    assert_eq!(s.symmetrize(&[]).unwrap(), Vec::<f64>::new());
    // A species without projectors next to one with projectors.
    let (cell, atoms) = cubic_two_species();
    let atom_ls = vec![vec![0, 1, 2], vec![]];
    let cops = detect(&cell, &atoms, 1e-6).unwrap();
    let s = BecsumSymmetrizer::new(&cell.lattice_columns_bohr(), &atom_ls, &cops).unwrap();
    let rho = random_blocks(&atom_ls, 13);
    let out = s.symmetrize(&rho).unwrap();
    let invariant = invariance_error(&cell, &atom_ls, &cops, &out);
    println!("mixed empty layout: invariance {invariant:.2e}");
    assert!(invariant <= GATE, "{invariant:e}");
}
