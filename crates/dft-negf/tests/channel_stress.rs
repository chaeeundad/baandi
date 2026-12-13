//! Mixed-degeneracy stress test for the open-channel count (review of PR #223).
//! Leads are unitary rotations of decoupled chains: band a is
//! E = eps_a + 2 |t_a| cos(k + phi_a). At energy E the exact right-moving count is
//! the number of bands with |E - eps_a| < 2 |t_a|; bands with E exactly at an
//! edge (eps_a = E -+ 2 |t_a|, exactly representable) are closed. Each case mixes
//! exact-edge bands, normal open bands, slow open bands (|t| down to 1e-8) and
//! closed bands, rotated by a random unitary so nothing is diagonal.
use dft_negf::two_terminal::{Lead, open_channels};
use faer::Mat;
use num_complex::Complex64 as C64;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn unitary(n: usize, r: &mut Lcg) -> Mat<C64> {
    let mut cols: Vec<Vec<C64>> = Vec::new();
    while cols.len() < n {
        let mut v: Vec<C64> = (0..n)
            .map(|_| C64::new(r.next() - 0.5, r.next() - 0.5))
            .collect();
        for c in &cols {
            let p: C64 = c.iter().zip(&v).map(|(a, b)| a.conj() * b).sum();
            for i in 0..n {
                v[i] -= p * c[i];
            }
        }
        let nv = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if nv > 1e-3 {
            cols.push(v.into_iter().map(|z| z / nv).collect());
        }
    }
    Mat::from_fn(n, n, |i, j| cols[j][i])
}

fn run(edges: bool) -> (usize, Vec<String>, usize) {
    let mut r = Lcg(223);
    let (mut cases, mut bad, mut unresolved_n) = (0usize, Vec::new(), 0usize);
    for case in 0..300 {
        let n = 2 + case % 4;
        let e = [0.0, 0.5, -1.25][case % 3];
        let mut eps = vec![0.0; n];
        let mut tt = vec![0.0; n];
        let mut want = 0usize;
        for a in 0..n {
            let kind = if edges {
                (case + a) % 5
            } else {
                [1, 2, 4][(case + a) % 3]
            };
            let t = match kind {
                0 => 1.0,                               // exact edge (below or above)
                1 => 0.5 + r.next(),                    // open
                2 => 10f64.powf(-3.0 - 5.0 * r.next()), // slow open, 1e-3 ... 1e-8
                3 => 1.0,                               // exact edge again (other side)
                _ => 0.3,                               // closed
            };
            eps[a] = match kind {
                0 => e - 2.0,
                3 => e + 2.0,
                4 => e + 1.5,
                _ => e + t * (r.next() - 0.5),
            };
            tt[a] = t;
            if (e - eps[a]).abs() < 2.0 * t {
                want += 1;
            }
        }
        let u = unitary(n, &mut r);
        let ud = Mat::from_fn(n, n, |i, j| u[(j, i)].conj());
        let d0 = Mat::from_fn(n, n, |i, j| {
            if i == j {
                C64::new(eps[i], 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let d1 = Mat::from_fn(n, n, |i, j| {
            if i == j {
                C64::from_polar(tt[i], std::f64::consts::TAU * r.next())
            } else {
                C64::new(0.0, 0.0)
            }
        });
        // random energy unit 1e-12 ... 1e12: the count must not depend on it
        let sc = 10f64.powf(24.0 * r.next() - 12.0);
        let h00 = &u * &d0 * &ud;
        let h01 = &u * &d1 * &ud;
        // random common energy offset (E and H00 shifted together), up to 1e3 in
        // units of the band scale: only E - H00 may matter
        let off = (2.0 * r.next() - 1.0) * 1e3 * sc;
        let lead = Lead {
            h00: Mat::from_fn(n, n, |i, j| {
                h00[(i, j)] * sc
                    + if i == j {
                        C64::new(off, 0.0)
                    } else {
                        C64::new(0.0, 0.0)
                    }
            }),
            h01: Mat::from_fn(n, n, |i, j| h01[(i, j)] * sc),
        };
        match open_channels(&lead, e * sc + off) {
            Ok(c) if c == want => {}
            Err(_) => unresolved_n += 1,
            other => bad.push(format!("case {case} n {n}: {other:?} vs {want}")),
        }
        cases += 1;
    }
    (cases, bad, unresolved_n)
}

/// With exact band edges in every lead: never a wrong certified count (most are
/// unresolved by design, since an exact edge cannot be certified).
#[test]
fn mixed_degeneracy_counts_are_never_wrong() {
    let (cases, bad, unresolved_n) = run(true);
    println!(
        "with exact edges: {cases} cases, {} wrong certified counts, {unresolved_n} unresolved",
        bad.len()
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Without exact edges (open, slow open down to |t| = 1e-8, closed bands): the
/// count must be certified and exact.
#[test]
fn generic_rotated_leads_are_resolved_and_exact() {
    let (cases, bad, unresolved_n) = run(false);
    println!(
        "without edges: {cases} cases, {} wrong certified counts, {unresolved_n} unresolved",
        bad.len()
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    assert_eq!(unresolved_n, 0);
}
