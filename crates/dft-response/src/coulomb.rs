//! Coulomb kernel and the q = 0 treatments of the cRPA tensors (R4B-CRPA,
//! design `docs/roadmap/crpa-r4-design.md` section 5.4, ADR 0063).
//!
//! `v(p) = 4 pi / |p|^2` (Hartree, Bohr), `v^1/2(p) = sqrt(4 pi) / |p|`.
//!
//! The four-index tensors are lattice sums over the q mesh,
//! `(1 / (N_q Omega)) sum_q sum_G f(q + G)`, of an integrand with the
//! singular part `4 pi / (p.E.p)` at p = 0 (E = 1 for the bare tensor, the
//! constrained macroscopic dielectric tensor for the screened one). The
//! q = 0, G = 0 term is replaced by a head constant `H(E)` (Ha) that is added
//! to the density-density entries. Three schemes:
//!
//! - `madelung` (default, ADR 0063): `H = -phi_E`, the self-image potential of
//!   a unit point charge on the Born-von Karman supercell of the q mesh with
//!   a neutralizing background in a medium of dielectric tensor E (Ewald sum
//!   with the anisotropic kernel `1 / (sqrt(det E) |r|_E)`, `|r|_E^2 =
//!   r.E^-1.r`). It equals `lim [int v_reg / (2 pi)^3 - (1 / (N_q Omega))
//!   sum'_p v_reg]`, i.e. it integrates the singular part exactly over ALL
//!   cells of the q lattice (auxiliary-function idea of Gygi and Baldereschi,
//!   PRB 34, 4405 (1986); probe-charge Ewald form). The remaining error is the
//!   O(1/N_q) value of the regular part at p = 0.
//! - `mini-bz` (design 5.4 as written): `H = (1 / (2 pi)^3) int_cell 4 pi /
//!   (q.E.q) d^3q` over the Wigner-Seitz cell of the q mesh only. The other
//!   cells keep point values of `4 pi / p^2`, whose midpoint-rule defect sums
//!   to a lattice constant times `Delta q`: the bare tensor then converges as
//!   `N_q^(-1/3)`, not as `N_q^-1` (measured in the R4C Gaussian gate and
//!   recorded in ADR 0063). Kept as a diagnostic and for comparisons.
//! - `sphere`: the WS cell replaced by the sphere of equal volume (diagnostic).
//!
//! The WS cell of the q mesh is built exactly (vertex enumeration of the
//! half-spaces `q.g <= |g|^2 / 2`), split into tetrahedra (origin, face
//! centroid, edge) and integrated with a Duffy map: for an integrand
//! homogeneous of degree -k the radial integral is analytic and the face
//! integral is smooth (Gauss-Legendre product rule). The direction form
//! `(2 / pi) <r(q^) / eps(q^)>` with the exact boundary distance `r(q^)` is
//! the independent check (product rule; kinks of `r` limit its order).
use crate::{ResponseError, input, numerical};
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh};
use std::f64::consts::PI;

/// `4 pi / |p|^2` (Ha Bohr^3 per unit volume convention of the tensors).
pub fn coulomb(p_norm: f64) -> f64 {
    4. * PI / (p_norm * p_norm)
}
/// `sqrt(4 pi) / |p|`.
pub fn sqrt_coulomb(p_norm: f64) -> f64 {
    (4. * PI).sqrt() / p_norm
}

/// q = 0 scheme of the head (`[crpa] q0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q0Scheme {
    Madelung,
    MiniBz,
    Sphere,
}
impl Q0Scheme {
    pub fn name(self) -> &'static str {
        match self {
            Self::Madelung => "madelung",
            Self::MiniBz => "mini-bz",
            Self::Sphere => "sphere",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "madelung" => Some(Self::Madelung),
            "mini-bz" => Some(Self::MiniBz),
            "sphere" => Some(Self::Sphere),
            _ => None,
        }
    }
}

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn det(a: V3, b: V3, c: V3) -> f64 {
    dot(a, cross(b, c))
}
fn quadratic(e: &M3, d: V3) -> f64 {
    (0..3)
        .map(|a| (0..3).map(|b| d[a] * e[a][b] * d[b]).sum::<f64>())
        .sum()
}
fn combine(g: &[V3; 3], n: [i64; 3]) -> V3 {
    let mut out = [0.; 3];
    for (j, gj) in g.iter().enumerate() {
        for i in 0..3 {
            out[i] += n[j] as f64 * gj[i];
        }
    }
    out
}
/// Dual vectors `d_j` with `d_j . g_i = delta_ij`.
fn dual(g: &[V3; 3]) -> Result<[V3; 3], ResponseError> {
    let v = det(g[0], g[1], g[2]);
    if !v.is_finite() || v.abs() < 1e-300 {
        return Err(input("coulomb: singular lattice"));
    }
    Ok([
        scale(cross(g[1], g[2]), 1. / v),
        scale(cross(g[2], g[0]), 1. / v),
        scale(cross(g[0], g[1]), 1. / v),
    ])
}

/// Symmetric positive definite 3x3 tensor checks; returns (lambda_min,
/// lambda_max, det, inverse).
fn spd(e: &M3) -> Result<(f64, f64, f64, M3), ResponseError> {
    let mut m = ComplexMatrix::zeros(3, 3).map_err(numerical)?;
    for a in 0..3 {
        for b in 0..3 {
            if !e[a][b].is_finite() || (e[a][b] - e[b][a]).abs() > 1e-12 * (1. + e[a][b].abs()) {
                return Err(input(
                    "coulomb: dielectric tensor must be finite and symmetric",
                ));
            }
            m[(a, b)] = num_complex::Complex64::new(0.5 * (e[a][b] + e[b][a]), 0.);
        }
    }
    let (lambda, _) = hermitian_eigh(&m).map_err(numerical)?;
    if lambda[0] <= 0. {
        return Err(numerical(format!(
            "coulomb: dielectric tensor not positive definite (smallest eigenvalue {:e})",
            lambda[0]
        )));
    }
    let d = det(e[0], e[1], e[2]);
    let c = [cross(e[1], e[2]), cross(e[2], e[0]), cross(e[0], e[1])];
    // Inverse of a symmetric matrix: rows of the cofactor transpose / det.
    let mut inv = [[0.; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            inv[a][b] = c[b][a] / d;
        }
    }
    Ok((lambda[0], lambda[2], d, inv))
}

const IDENTITY: M3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

/// One tetrahedron (origin, a, b, c) of the WS cell.
#[derive(Clone, Copy, Debug)]
struct Tetra {
    a: V3,
    b: V3,
    c: V3,
}

/// The Wigner-Seitz cell of the q mesh lattice (generators `b_j / N_j`).
#[derive(Clone, Debug)]
pub struct MeshCell {
    generators: [V3; 3],
    /// Face normals `g` (lattice vectors) of the cell: `q.g <= |g|^2 / 2`.
    faces: Vec<V3>,
    tetras: Vec<Tetra>,
    volume: f64,
    /// `(2 pi)^3 / volume = N_q Omega` (Bohr^3).
    supercell_volume: f64,
}

/// Default Gauss-Legendre order per face coordinate.
pub const FACE_ORDER: usize = 24;

impl MeshCell {
    /// `reciprocal_columns[i][j]` = Cartesian component i of `b_j` (the
    /// layout of `Cell::reciprocal_columns_inverse_bohr`), mesh `N_j`.
    pub fn new(reciprocal_columns: [[f64; 3]; 3], mesh: [usize; 3]) -> Result<Self, ResponseError> {
        if mesh.contains(&0) {
            return Err(input("coulomb: empty q mesh"));
        }
        let generators: [V3; 3] = std::array::from_fn(|j| {
            std::array::from_fn(|i| reciprocal_columns[i][j] / mesh[j] as f64)
        });
        Self::from_generators(generators)
    }

    /// The WS cell of the lattice spanned by `generators` (Cartesian, Bohr^-1).
    pub fn from_generators(generators: [V3; 3]) -> Result<Self, ResponseError> {
        let volume = det(generators[0], generators[1], generators[2]).abs();
        if !volume.is_finite() || volume <= 0. {
            return Err(input("coulomb: degenerate q lattice"));
        }
        let reduced = reduce(generators);
        // Every point of the WS cell is no farther than any representative,
        // in particular the one in the centred parallelepiped of the reduced
        // basis: |q| <= R; facet vectors satisfy |g| <= 2 R.
        let mut radius = 0_f64;
        for s in 0..8 {
            let sign = |b: usize| if s >> b & 1 == 1 { 0.5 } else { -0.5 };
            let v = add(
                add(scale(reduced[0], sign(0)), scale(reduced[1], sign(1))),
                scale(reduced[2], sign(2)),
            );
            radius = radius.max(norm(v));
        }
        let d = dual(&reduced)?;
        let reach = 2. * radius * (1. + 1e-9);
        let bound: [i64; 3] = std::array::from_fn(|j| (reach * norm(d[j])).ceil() as i64);
        let mut candidates: Vec<V3> = Vec::new();
        for n0 in -bound[0]..=bound[0] {
            for n1 in -bound[1]..=bound[1] {
                for n2 in -bound[2]..=bound[2] {
                    if n0 == 0 && n1 == 0 && n2 == 0 {
                        continue;
                    }
                    let g = combine(&reduced, [n0, n1, n2]);
                    if norm(g) <= reach {
                        candidates.push(g);
                    }
                }
            }
        }
        // Remove half-spaces implied by a shorter candidate along the same
        // direction is not needed: vertex enumeration below keeps only facets.
        let h: Vec<f64> = candidates.iter().map(|g| 0.5 * dot(*g, *g)).collect();
        let scale_len = radius.max(1e-300);
        let tol = 1e-10 * scale_len * scale_len;
        let mut vertices: Vec<V3> = Vec::new();
        let m = candidates.len();
        for i in 0..m {
            for j in i + 1..m {
                let cij = cross(candidates[i], candidates[j]);
                if norm(cij) <= 1e-12 * norm(candidates[i]) * norm(candidates[j]) {
                    continue;
                }
                for k in j + 1..m {
                    let dt = dot(candidates[k], cij);
                    let rel = norm(candidates[i]) * norm(candidates[j]) * norm(candidates[k]);
                    if dt.abs() <= 1e-10 * rel {
                        continue;
                    }
                    // Cramer: x = (h_i (g_j x g_k) + h_j (g_k x g_i) + h_k (g_i x g_j)) / det.
                    let x = scale(
                        add(
                            add(
                                scale(cross(candidates[j], candidates[k]), h[i]),
                                scale(cross(candidates[k], candidates[i]), h[j]),
                            ),
                            scale(cij, h[k]),
                        ),
                        1. / dt,
                    );
                    if candidates
                        .iter()
                        .zip(&h)
                        .all(|(g, hg)| dot(*g, x) <= hg + tol)
                        && !vertices
                            .iter()
                            .any(|v| norm(sub(*v, x)) <= 1e-9 * scale_len)
                    {
                        vertices.push(x);
                    }
                }
            }
        }
        let mut faces = Vec::new();
        let mut tetras = Vec::new();
        for (g, hg) in candidates.iter().zip(&h) {
            let on: Vec<V3> = vertices
                .iter()
                .copied()
                .filter(|v| (dot(*g, *v) - hg).abs() <= tol)
                .collect();
            if on.len() < 3 {
                continue;
            }
            let centroid = scale(
                on.iter().fold([0.; 3], |s, v| add(s, *v)),
                1. / on.len() as f64,
            );
            let normal = scale(*g, 1. / norm(*g));
            let e1 = {
                let t = sub(on[0], centroid);
                scale(t, 1. / norm(t))
            };
            let e2 = cross(normal, e1);
            let mut ordered: Vec<(f64, V3)> = on
                .iter()
                .map(|v| {
                    let t = sub(*v, centroid);
                    (dot(t, e2).atan2(dot(t, e1)), *v)
                })
                .collect();
            ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
            let area: f64 = (0..ordered.len())
                .map(|i| {
                    let a = sub(ordered[i].1, centroid);
                    let b = sub(ordered[(i + 1) % ordered.len()].1, centroid);
                    norm(cross(a, b))
                })
                .sum();
            if area <= 1e-12 * scale_len * scale_len {
                continue;
            }
            faces.push(*g);
            for i in 0..ordered.len() {
                tetras.push(Tetra {
                    a: centroid,
                    b: ordered[i].1,
                    c: ordered[(i + 1) % ordered.len()].1,
                });
            }
        }
        let cell = Self {
            generators,
            faces,
            tetras,
            volume,
            supercell_volume: (2. * PI).powi(3) / volume,
        };
        let built: f64 = cell
            .tetras
            .iter()
            .map(|t| det(t.a, t.b, t.c).abs() / 6.)
            .sum();
        if (built - volume).abs() > 1e-10 * volume {
            return Err(numerical(format!(
                "coulomb: Wigner-Seitz cell volume {built:e} differs from the lattice cell {volume:e}"
            )));
        }
        Ok(cell)
    }

    /// Volume of the cell (`(2 pi)^3 / (N_q Omega)`, Bohr^-3).
    pub fn volume(&self) -> f64 {
        self.volume
    }
    /// `N_q Omega` (Bohr^3).
    pub fn supercell_volume(&self) -> f64 {
        self.supercell_volume
    }
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }
    /// Sum of the tetrahedron volumes (equals [`Self::volume`] to 1e-10, checked).
    pub fn tetrahedra_volume(&self) -> f64 {
        self.tetras
            .iter()
            .map(|t| det(t.a, t.b, t.c).abs() / 6.)
            .sum()
    }

    /// Distance from Gamma to the cell boundary along the unit direction d.
    pub fn boundary_distance(&self, d: V3) -> f64 {
        self.faces
            .iter()
            .filter_map(|g| {
                let dg = dot(d, *g);
                (dg > 0.).then(|| 0.5 * dot(*g, *g) / dg)
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// `int_cell f(q) d^3q` for f homogeneous of degree `-k` (k = 0 or 2),
    /// evaluated on unit-free points p of the faces: the radial factor
    /// `int_0^1 t^(2 - k) dt` is analytic, the face integral uses an
    /// `order x order` Gauss-Legendre rule on the Duffy square.
    pub fn integrate_homogeneous(
        &self,
        k: u32,
        order: usize,
        f: impl Fn(V3) -> f64,
    ) -> Result<f64, ResponseError> {
        if k > 2 {
            return Err(input("coulomb: homogeneity degree must be 0, 1 or 2"));
        }
        let (x, w) = crate::frequency::gauss_legendre(order)?;
        let nodes: Vec<(f64, f64)> = x
            .iter()
            .zip(&w)
            .map(|(x, w)| (0.5 * (x + 1.), 0.5 * w))
            .collect();
        let radial = 1. / (3 - k) as f64;
        let mut total = 0.;
        for t in &self.tetras {
            let jac = det(t.a, sub(t.b, t.a), sub(t.c, t.b)).abs();
            let mut s = 0.;
            for &(u, wu) in &nodes {
                for &(v, wv) in &nodes {
                    let p = add(
                        t.a,
                        add(scale(sub(t.b, t.a), u), scale(sub(t.c, t.b), u * v)),
                    );
                    s += wu * wv * u * f(p);
                }
            }
            total += jac * s;
        }
        Ok(radial * total)
    }

    /// Mini-zone head `(1 / (2 pi)^3) int_cell 4 pi / (q.E.q) d^3q` (Ha) by
    /// the tetrahedral cubature.
    pub fn mini_bz_head(&self, e: &M3, order: usize) -> Result<f64, ResponseError> {
        spd(e)?;
        let i = self.integrate_homogeneous(2, order, |p| 1. / quadratic(e, p))?;
        Ok(4. * PI * i / (2. * PI).powi(3))
    }

    /// The same head by the direction form `(2 / pi) <r(q^) / (q^.E.q^)>`
    /// with an `n x 2n` product rule (independent check; converges slowly at
    /// the kinks of `r`).
    pub fn mini_bz_head_directions(&self, e: &M3, n: usize) -> Result<f64, ResponseError> {
        spd(e)?;
        let rule = crate::acfdt::product_directions(n)?;
        let mean: f64 = rule
            .iter()
            .map(|(d, w)| w * self.boundary_distance(*d) / quadratic(e, *d))
            .sum();
        Ok(2. / PI * mean)
    }

    /// Sphere scheme: `(2 / pi) r_s <1 / (q^.E.q^)>`, `4 pi r_s^3 / 3` = cell volume.
    pub fn sphere_head(&self, e: &M3) -> Result<f64, ResponseError> {
        spd(e)?;
        let rs = (3. * self.volume / (4. * PI)).cbrt();
        let rule = crate::acfdt::product_directions(48)?;
        let mean: f64 = rule.iter().map(|(d, w)| w / quadratic(e, *d)).sum();
        Ok(2. / PI * rs * mean)
    }

    /// Madelung head `-phi_E` (Ha): Ewald sum of a unit point charge on the
    /// supercell lattice dual to the q lattice, background included, kernel
    /// `1 / (sqrt(det E) |r|_E)`.
    pub fn madelung_head(&self, e: &M3) -> Result<f64, ResponseError> {
        Ok(-madelung_potential(&self.generators, e)?)
    }

    /// Head constant of a scheme (Ha).
    pub fn head(&self, scheme: Q0Scheme, e: &M3) -> Result<f64, ResponseError> {
        match scheme {
            Q0Scheme::Madelung => self.madelung_head(e),
            Q0Scheme::MiniBz => self.mini_bz_head(e, FACE_ORDER),
            Q0Scheme::Sphere => self.sphere_head(e),
        }
    }

    /// Cell average `(1 / V_cell) int_cell d_a d_b / (d.E.d) d^3q` of the
    /// direction function (q^ = q / |q|) entering the O(1) body term at q = 0.
    pub fn direction_average(&self, e: &M3) -> Result<M3, ResponseError> {
        spd(e)?;
        let mut out = [[0.; 3]; 3];
        for a in 0..3 {
            for b in a..3 {
                let v = self
                    .integrate_homogeneous(0, FACE_ORDER, |p| p[a] * p[b] / quadratic(e, p))?
                    / self.volume;
                out[a][b] = v;
                out[b][a] = v;
            }
        }
        Ok(out)
    }
}

/// Pairwise Gauss reduction of a 3D basis (shorter, more orthogonal vectors;
/// the lattice is unchanged).
fn reduce(mut g: [V3; 3]) -> [V3; 3] {
    for _ in 0..64 {
        let mut changed = false;
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    continue;
                }
                let mu = (dot(g[i], g[j]) / dot(g[j], g[j])).round();
                if mu != 0. {
                    let candidate = sub(g[i], scale(g[j], mu));
                    if norm(candidate) < norm(g[i]) * (1. - 1e-14) {
                        g[i] = candidate;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    g
}

/// Self-image potential `phi_E` (Ha) of a unit point charge on the lattice
/// `{R : R.g_i in 2 pi Z}` (dual to the q lattice `generators`) with a
/// neutralizing background, kernel `1 / (sqrt(det E) |r|_E)`:
/// `phi = (1/V) sum'_g 4 pi e^{-g.E.g / 4 eta^2} / (g.E.g)
///      + sum'_R erfc(eta |R|_E) / (sqrt(det E) |R|_E)
///      - 2 eta / (sqrt(pi) sqrt(det E)) - pi / (eta^2 V)`,
/// `V = (2 pi)^3 / det(generators)`. Independent of eta (tested).
pub fn madelung_potential(generators: &[V3; 3], e: &M3) -> Result<f64, ResponseError> {
    let v_q = det(generators[0], generators[1], generators[2]).abs();
    if !v_q.is_finite() || v_q <= 0. {
        return Err(input("coulomb: degenerate q lattice"));
    }
    let volume = (2. * PI).powi(3) / v_q;
    let eta = PI.sqrt() / volume.cbrt();
    madelung_potential_eta(generators, e, eta)
}

/// [`madelung_potential`] with an explicit Ewald splitting `eta` (Bohr^-1).
/// Returns an error before summation if the two search boxes together exceed
/// one million lattice candidates (including their origins). No cutoff is
/// shortened to satisfy this resource limit.
pub fn madelung_potential_eta(
    generators: &[V3; 3],
    e: &M3,
    eta: f64,
) -> Result<f64, ResponseError> {
    let (lmin, lmax, det_e, inv) = spd(e)?;
    if !eta.is_finite() || eta <= 0. {
        return Err(input("coulomb: Ewald eta must be positive"));
    }
    let g = reduce(*generators);
    let v_q = det(g[0], g[1], g[2]).abs();
    let volume = (2. * PI).powi(3) / v_q;
    let dq = dual(&g)?;
    // Real lattice R_j = 2 pi dq_j.
    let r: [V3; 3] = std::array::from_fn(|j| scale(dq[j], 2. * PI));
    // erfc(x) < 1e-18 for x > 6.1; exp(-x) < 1e-18 for x > 41.5.
    const XR: f64 = 6.2;
    const XG: f64 = 42.;
    let g_max = (XG * 4. * eta * eta / lmin).sqrt();
    let r_max = XR / eta * lmax.sqrt();
    // |n_j| <= |vector| |dual_j|; duals of R are g / (2 pi).
    let gb_float = std::array::from_fn(|j| (g_max * norm(dq[j])).ceil() + 1.);
    let rb_float = std::array::from_fn(|j| (r_max * norm(g[j]) / (2. * PI)).ceil() + 1.);
    let (gb, rb) = checked_ewald_bounds(gb_float, rb_float, lmax / lmin)?;
    let mut recip = 0.;
    for n0 in -gb[0]..=gb[0] {
        for n1 in -gb[1]..=gb[1] {
            for n2 in -gb[2]..=gb[2] {
                if n0 == 0 && n1 == 0 && n2 == 0 {
                    continue;
                }
                let k = combine(&g, [n0, n1, n2]);
                let kek = quadratic(e, k);
                let x = kek / (4. * eta * eta);
                if x <= XG {
                    recip += 4. * PI * (-x).exp() / kek;
                }
            }
        }
    }
    recip /= volume;
    let sq = det_e.sqrt();
    let mut real = 0.;
    for n0 in -rb[0]..=rb[0] {
        for n1 in -rb[1]..=rb[1] {
            for n2 in -rb[2]..=rb[2] {
                if n0 == 0 && n1 == 0 && n2 == 0 {
                    continue;
                }
                let x = combine(&r, [n0, n1, n2]);
                let re = quadratic(&inv, x).sqrt();
                if eta * re <= XR {
                    real += dft_physics::data::erfc(eta * re) / (sq * re);
                }
            }
        }
    }
    Ok(recip + real - 2. * eta / (PI.sqrt() * sq) - PI / (eta * eta * volume))
}

// Check before float-to-integer conversion: Rust's saturating cast followed
// by `+ 1` could otherwise overflow for extreme finite inputs. Counting both
// full boxes bounds rejected candidates as well as terms actually summed.
fn checked_ewald_bounds(
    reciprocal: [f64; 3],
    real: [f64; 3],
    anisotropy: f64,
) -> Result<([i64; 3], [i64; 3]), ResponseError> {
    const MAX_CANDIDATES: u64 = 1_000_000;
    let error = || {
        numerical(format!(
            "coulomb: Madelung Ewald search exceeds {MAX_CANDIDATES} lattice candidates; \
             dielectric anisotropy ratio lambda_max/lambda_min={anisotropy:e}; \
             reciprocal bounds={reciprocal:?}, real bounds={real:?}. \
             No truncated Madelung value was computed"
        ))
    };
    let mut total = 0_u64;
    let mut bounds = [[0_i64; 3]; 2];
    for (out, raw) in bounds.iter_mut().zip([reciprocal, real]) {
        let mut count = 1_u64;
        for (bound, value) in out.iter_mut().zip(raw) {
            if !(0. ..=MAX_CANDIDATES as f64).contains(&value) {
                return Err(error());
            }
            *bound = value as i64;
            count = count
                .checked_mul(2 * (*bound as u64) + 1)
                .filter(|n| *n <= MAX_CANDIDATES)
                .ok_or_else(error)?;
        }
        total += count;
        if total > MAX_CANDIDATES {
            return Err(error());
        }
    }
    Ok((bounds[0], bounds[1]))
}

/// The identity tensor (bare Coulomb).
pub fn identity() -> M3 {
    IDENTITY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ewald_budget_counts_both_boxes_before_integer_conversion() {
        assert_eq!(
            checked_ewald_bounds([39.; 3], [39.; 3], 1.).unwrap(),
            ([39; 3], [39; 3])
        );
        // Each box fits separately, but their sum does not.
        assert!(checked_ewald_bounds([40.; 3], [40.; 3], 1.).is_err());
        for bad in [f64::INFINITY, f64::NAN, i64::MAX as f64, 1e100] {
            assert!(checked_ewald_bounds([bad; 3], [1.; 3], 1.).is_err());
            assert!(checked_ewald_bounds([1.; 3], [bad; 3], 1.).is_err());
        }
    }

    #[test]
    fn simple_cubic_madelung_constant() {
        // Wigner-lattice constant of the simple cubic lattice:
        // phi = -2.837297479480620 / L (Nijboer and de Wette).
        for l in [1.0, 7.3] {
            let g = [
                [2. * PI / l, 0., 0.],
                [0., 2. * PI / l, 0.],
                [0., 0., 2. * PI / l],
            ];
            let phi = madelung_potential(&g, &IDENTITY).unwrap();
            assert!(
                (phi * l + 2.837_297_479_480_62).abs() < 1e-12,
                "L={l}: {}",
                phi * l
            );
            for eta in [0.5, 1.3, 2.9] {
                let p = madelung_potential_eta(&g, &IDENTITY, eta / l).unwrap();
                assert!((p - phi).abs() < 1e-13 / l, "eta {eta}: {p} vs {phi}");
            }
        }
    }
}
