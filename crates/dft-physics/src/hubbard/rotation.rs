//! Real-harmonic rotation matrices and occupation symmetrization (design 4.4).
//!
//! `D^l_{mm'}(R) = int Y_lm(R r) Y_lm'(r) dOmega` (real harmonics of
//! `dft_upf::radial::real_spherical_harmonic`, order `m = -l..l`), evaluated by
//! a product rule that is exact for polynomials of degree `2l` on the sphere:
//! Gauss-Legendre in `cos(theta)` with `l + 2` nodes (exact to degree
//! `2l + 3`) and the trapezoidal rule in `phi` with `2l + 2` points (exact for
//! trigonometric degree `2l + 1`). Improper rotations enter through
//! `Y_lm(-r) = (-1)^l Y_lm(r)` automatically. With `Y(R r) = D Y(r)`, an
//! operation `S` mapping atom `I` to `J = S(I)` gives `n^J = D n^I D^T`, so
//!
//! ```text
//! n^J_sym = (1/|G|) sum_S D(R_S) n^{S^-1(J)} D(R_S)^T
//! ```
//!
//! followed by `n <- Re n` with time-reversal k reduction. The sign and
//! orientation conventions are pinned by the full-mesh gate (design 11.1
//! item 10), not by this derivation alone.
use super::{HubbardError, MAX_L, Occupations, Site, invalid, numerical};
use dft_upf::radial::real_spherical_harmonic;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Gauss-Legendre nodes and weights on [-1, 1] (Newton on `P_n`).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.; n];
    let mut weights = vec![0.; n];
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1., x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 0 { 1. } else { p1 };
            let pm = if n == 1 { 1. } else { p0 };
            dp = n as f64 * (x * pn - pm) / (x * x - 1.);
            let step = pn / dp;
            x -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        nodes[i] = x;
        weights[i] = 2. / ((1. - x * x) * dp * dp);
    }
    (nodes, weights)
}
fn apply3(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
}
/// `D^l(R)` row-major `(2l+1)^2` for a Cartesian orthogonal `R`. The
/// identity gives the identity bit for bit.
pub fn real_harmonic_rotation(l: usize, r: &[[f64; 3]; 3]) -> Result<Vec<f64>, HubbardError> {
    if l > MAX_L || r.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("rotation: l or matrix"));
    }
    let d = 2 * l + 1;
    let identity = (0..3).all(|i| (0..3).all(|j| r[i][j] == if i == j { 1. } else { 0. }));
    let mut out = vec![0.; d * d];
    if identity {
        for m in 0..d {
            out[m * d + m] = 1.;
        }
        return Ok(out);
    }
    let (nodes, weights) = gauss_legendre(l + 2);
    let nphi = 2 * l + 2;
    let mut ya = vec![0.; d];
    let mut yb = vec![0.; d];
    for (&z, &wz) in nodes.iter().zip(&weights) {
        let s = (1. - z * z).max(0.).sqrt();
        for p in 0..nphi {
            let phi = 2. * PI * p as f64 / nphi as f64;
            let w = wz * 2. * PI / nphi as f64;
            let v = [s * phi.cos(), s * phi.sin(), z];
            let rv = apply3(r, v);
            for (i, m) in (-(l as isize)..=l as isize).enumerate() {
                ya[i] = real_spherical_harmonic(l, m, rv).map_err(numerical)?;
                yb[i] = real_spherical_harmonic(l, m, v).map_err(numerical)?;
            }
            for i in 0..d {
                for j in 0..d {
                    out[i * d + j] += w * ya[i] * yb[j];
                }
            }
        }
    }
    Ok(out)
}
/// Cartesian rotation `A R A^-1` of a fractional integer rotation `R`
/// (`x' = R x + t`), lattice vectors as the columns of `A`.
pub fn cartesian_rotation(
    lattice_columns: &[[f64; 3]; 3],
    rotation: &[[i32; 3]; 3],
) -> Result<[[f64; 3]; 3], HubbardError> {
    let a = lattice_columns;
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if !det.is_finite() || det == 0. {
        return Err(invalid("rotation: singular lattice"));
    }
    // Adjugate over the determinant: inv[i][j] = cofactor(j, i) / det.
    let inv: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let (i1, i2) = ((j + 1) % 3, (j + 2) % 3);
            let (j1, j2) = ((i + 1) % 3, (i + 2) % 3);
            (a[i1][j1] * a[i2][j2] - a[i1][j2] * a[i2][j1]) / det
        })
    });
    let ar: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| a[i][k] * f64::from(rotation[k][j])).sum())
    });
    let out: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| ar[i][k] * inv[k][j]).sum())
    });
    // An integer identity maps to the exact identity (bit-for-bit D = I).
    if (0..3).all(|i| (0..3).all(|j| rotation[i][j] == i32::from(i == j))) {
        return Ok([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    }
    Ok(out)
}

/// One symmetry operation as the symmetrizer needs it: the Cartesian
/// rotation and the atom image `atom_image[a] = S(a)`.
#[derive(Clone, Debug)]
pub struct SymmetryAction {
    pub rotation_cartesian: [[f64; 3]; 3],
    pub atom_image: Vec<usize>,
}
struct Prepared {
    site_image: Vec<usize>,
    d: Vec<Vec<f64>>,
}
/// Group average of occupation matrices with atom permutation.
pub struct Symmetrizer {
    dims: Vec<usize>,
    ops: Vec<Prepared>,
    scratch: Vec<C>,
}
impl Symmetrizer {
    /// Site `i` on atom `a` maps to the site of atom `S(a)` with the same
    /// ordinal among that atom's sites; the shells must agree in `l`.
    pub fn new(sites: &[Site], actions: &[SymmetryAction]) -> Result<Self, HubbardError> {
        if actions.is_empty() {
            return Err(invalid("symmetrizer: empty group"));
        }
        let ordinal: Vec<usize> = sites
            .iter()
            .enumerate()
            .map(|(i, s)| sites[..i].iter().filter(|t| t.atom == s.atom).count())
            .collect();
        let mut ops = Vec::with_capacity(actions.len());
        for action in actions {
            let mut cache: [Option<Vec<f64>>; MAX_L + 1] = Default::default();
            let mut site_image = Vec::with_capacity(sites.len());
            let mut d = Vec::with_capacity(sites.len());
            for (i, s) in sites.iter().enumerate() {
                let target_atom = *action
                    .atom_image
                    .get(s.atom)
                    .ok_or_else(|| invalid("symmetrizer: atom image"))?;
                let j = sites
                    .iter()
                    .enumerate()
                    .position(|(j, t)| t.atom == target_atom && ordinal[j] == ordinal[i])
                    .ok_or_else(|| {
                        HubbardError::Capability(
                            "symmetry maps a Hubbard atom to an atom without the same shell; use distinct species labels".into(),
                        )
                    })?;
                if sites[j].l != s.l || (sites[j].u_eff_ha - s.u_eff_ha).abs() > 0. {
                    return Err(HubbardError::Capability(
                        "symmetry maps a Hubbard shell to one with a different l or U; use distinct species labels".into(),
                    ));
                }
                if cache[s.l].is_none() {
                    cache[s.l] = Some(real_harmonic_rotation(s.l, &action.rotation_cartesian)?);
                }
                site_image.push(j);
                d.push(cache[s.l].clone().expect("cached"));
            }
            ops.push(Prepared { site_image, d });
        }
        let dims: Vec<usize> = sites.iter().map(Site::dim).collect();
        let total: usize = dims.iter().map(|d| d * d).sum();
        Ok(Self {
            dims,
            ops,
            scratch: vec![C::default(); 2 * total],
        })
    }
    pub fn order(&self) -> usize {
        self.ops.len()
    }
    /// Symmetrize in place (then `Re` with `time_reversal`); returns the
    /// largest entry change (the symmetrization defect).
    pub fn apply(&mut self, n: &mut Occupations, time_reversal: bool) -> Result<f64, HubbardError> {
        if n.dims() != self.dims.as_slice() {
            return Err(invalid("symmetrizer: occupation shape"));
        }
        let offsets: Vec<usize> = self
            .dims
            .iter()
            .scan(0, |at, d| {
                let o = *at;
                *at += d * d;
                Some(o)
            })
            .collect();
        let total: usize = self.dims.iter().map(|d| d * d).sum();
        let order = self.ops.len() as f64;
        let mut defect = 0_f64;
        for spin in 0..n.spins() {
            let (acc, tmp) = self.scratch.split_at_mut(total);
            acc.fill(C::default());
            for op in &self.ops {
                for (i, &j) in op.site_image.iter().enumerate() {
                    let d = self.dims[i];
                    let rot = &op.d[i];
                    let src = n.block(spin, i);
                    // tmp = D src, then acc[j] += tmp D^T.
                    let t = &mut tmp[..d * d];
                    for a in 0..d {
                        for b in 0..d {
                            let mut sum = C::default();
                            for c in 0..d {
                                sum += rot[a * d + c] * src[c * d + b];
                            }
                            t[a * d + b] = sum;
                        }
                    }
                    let dst = &mut acc[offsets[j]..offsets[j] + d * d];
                    for a in 0..d {
                        for b in 0..d {
                            let mut sum = C::default();
                            for c in 0..d {
                                sum += t[a * d + c] * rot[b * d + c];
                            }
                            dst[a * d + b] += sum;
                        }
                    }
                }
            }
            for site in 0..self.dims.len() {
                let d = self.dims[site];
                let block = n.block_mut(spin, site);
                for (z, a) in block
                    .iter_mut()
                    .zip(&acc[offsets[site]..offsets[site] + d * d])
                {
                    let mut v = a / order;
                    if time_reversal {
                        v.im = 0.;
                    }
                    defect = defect.max((v - *z).norm());
                    *z = v;
                }
            }
        }
        Ok(defect)
    }
}
