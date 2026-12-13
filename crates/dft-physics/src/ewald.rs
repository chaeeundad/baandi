//! Point-charge Ewald sum with a uniform neutralizing background.
//!
//! Two schemes (INIT-EWALD-FAST, `BAANDI_EWALD_FAST`):
//! - [`Scheme::Reference`] (default): eta = sqrt(pi)/Omega^(1/3), the historical
//!   truncation spheres and summation order. The real-space images of every ion
//!   pair are enumerated only near the cutoff sphere (conservative pruning of
//!   the old enumeration box); every candidate the old loop accepted is still
//!   tested with the same predicate and added in the same order, so the result
//!   is bit-identical to the previous evaluator.
//! - [`Scheme::Balanced`]: eta from the real/reciprocal cost balance for the
//!   cell volume and ion count, cutoffs from rigorous lattice-counting tail
//!   bounds, ion pairs i <= j and the reciprocal half space with per-ion phase
//!   tables. Rounding class (different truncation and summation).
use crate::PhysicsError;
use dft_geometry::{Atom, Cell};
use dft_units::Hartree;
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex64;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug)]
pub struct Ion {
    pub charge: f64,
    pub fractional_position: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct EwaldOptions {
    /// Inverse Bohr. None chooses sqrt(pi)/Omega^(1/3) (reference scheme) or
    /// the cost-balanced value (balanced scheme).
    pub eta: Option<f64>,
    /// Absolute truncation budget = tolerance * (sum |Z|)^2/Omega^(1/3).
    /// This is a scale-relative bound, not relative to a possibly zero energy.
    /// The balanced scheme also caps it at tolerance * N Ha.
    pub tolerance: f64,
}
impl Default for EwaldOptions {
    fn default() -> Self {
        Self {
            eta: None,
            tolerance: 1e-13,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EwaldEnergy {
    pub energy: Hartree,
    pub real: Hartree,
    pub reciprocal: Hartree,
    pub self_energy: Hartree,
    pub background: Hartree,
    pub eta: f64,
    pub real_cutoff_bohr: f64,
    pub reciprocal_cutoff_inverse_bohr: f64,
    /// Conservative analytic truncation bound; excludes floating-point error.
    pub tail_bound: Hartree,
}

/// Evaluation scheme of [`energy`], [`forces`], [`stress`] and [`EwaldPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Historical parameters and summation, bit-identical to the evaluator
    /// before INIT-EWALD-FAST.
    Reference,
    /// Cost-balanced splitting parameter and tight truncation (rounding class).
    Balanced,
}

thread_local! {
    static SCHEME_OVERRIDE: std::cell::Cell<Option<Scheme>> = const { std::cell::Cell::new(None) };
}
/// Override `BAANDI_EWALD_FAST` on the calling thread (tests); `None` restores
/// the environment.
pub fn set_scheme_override(scheme: Option<Scheme>) {
    SCHEME_OVERRIDE.with(|o| o.set(scheme));
}
/// The scheme in effect on the calling thread.
pub fn scheme() -> Scheme {
    SCHEME_OVERRIDE.with(|o| o.get()).unwrap_or_else(|| {
        if dft_numerics::switches::on(dft_numerics::switches::Id::EWALD_FAST) {
            Scheme::Balanced
        } else {
            Scheme::Reference
        }
    })
}

/// Cost of one real-space image term (erfc, square root, division, image
/// enumeration) relative to one ion term of a reciprocal vector (two complex
/// products) in the balanced scheme. A property of the implementation and the
/// machine, not of any material: scanned with `examples/ewald_bench` on
/// cubic, skewed, elongated and slab cells with 1 to 216 ions (Apple M-series,
/// release, 2026-11-18): the time is flat within about 10 % for ratios 12 to
/// 64 on every cell, ratio 1 is about 2x slower. Any value changes only the
/// speed; the truncation bound holds for every eta.
pub const BALANCE_COST_RATIO: f64 = 16.0;

fn matrix(a: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|i, j| a[i][j])
}

/// Tensile-positive ion/background strain derivative in Ha/Bohr^3, at fixed
/// fractional ion positions. Eta is held fixed in the derivative: its response
/// cancels between the four Ewald terms in the infinite sums. The energy
/// evaluator's truncation spheres are reused; its energy tail bound is not a
/// stress error bound. This is an isolated contribution, not a total stress.
pub fn stress(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
) -> Result<[[f64; 3]; 3], PhysicsError> {
    let parameters = energy(cell, ions, options)?;
    let p = prepare(cell, ions, options, scheme())?;
    let eta = parameters.eta;
    let omega = cell.volume_bohr3();
    let a = p.a;
    let b = p.b;
    let gb = bounds(&a, parameters.reciprocal_cutoff_inverse_bohr, 0.0)?;
    let positions = &p.positions;
    let mut result = [[0.0; 3]; 3];
    for (i, ion) in ions.iter().enumerate() {
        for (j, other) in ions.iter().enumerate() {
            let delta = positions[i] - positions[j];
            p.walker.images(&delta, |m| {
                if i == j && m == [0; 3] {
                    return Ok(());
                }
                let r = a * (positions[i] - positions[j] + Vector3::from(m.map(f64::from)));
                let distance = r.norm();
                if distance <= parameters.real_cutoff_bohr {
                    let factor = -0.5 * ion.charge * other.charge / omega
                        * (libm::erfc(eta * distance) / distance.powi(3)
                            + 2.0 * eta / PI.sqrt() * (-(eta * distance).powi(2)).exp()
                                / distance.powi(2));
                    for (a, row) in result.iter_mut().enumerate() {
                        for (b, value) in row.iter_mut().enumerate() {
                            *value += factor * r[a] * r[b];
                        }
                    }
                }
                Ok(())
            })?;
        }
    }
    enumerate(
        |m| {
            if m == [0; 3] {
                return Ok(());
            }
            let mv = Vector3::from(m.map(f64::from));
            let g = b * mv;
            let g2 = g.norm_squared();
            if g2 <= parameters.reciprocal_cutoff_inverse_bohr.powi(2) {
                let structure: Complex64 = ions
                    .iter()
                    .zip(positions)
                    .map(|(ion, s)| Complex64::from_polar(ion.charge, TAU * mv.dot(s)))
                    .sum();
                let weight = 2.0 * PI / omega.powi(2) * (-g2 / (4.0 * eta * eta)).exp() / g2
                    * structure.norm_sqr();
                for (a, row) in result.iter_mut().enumerate() {
                    for (b, value) in row.iter_mut().enumerate() {
                        *value += weight
                            * ((2.0 / g2 + 0.5 / eta.powi(2)) * g[a] * g[b]
                                - if a == b { 1.0 } else { 0.0 });
                    }
                }
            }
            Ok(())
        },
        gb,
    )?;
    // The self term has no explicit fixed-eta strain derivative. Background
    // scales as 1/Omega and must not be mistaken for a zero-mode constant.
    for (a, row) in result.iter_mut().enumerate() {
        row[a] -= parameters.background.0 / omega;
    }
    if result.iter().flatten().any(|v| !v.is_finite()) {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(result)
}
fn covering_radius(a: &Matrix3<f64>) -> f64 {
    (0..3).map(|i| a.column(i).norm()).sum::<f64>() / 2.0
}
/// Circumradius of the parallelepiped spanned by the columns of `a`, centred
/// at the origin: every lattice cell (translated to its lattice point) lies in
/// a ball of this radius around that point.
fn circumradius(a: &Matrix3<f64>) -> f64 {
    let mut radius: f64 = 0.0;
    for corner in 0..8 {
        let s = Vector3::new(
            if corner & 1 == 0 { -0.5 } else { 0.5 },
            if corner & 2 == 0 { -0.5 } else { 0.5 },
            if corner & 4 == 0 { -0.5 } else { 0.5 },
        );
        radius = radius.max((a * s).norm());
    }
    radius
}
fn bounds(dual: &Matrix3<f64>, radius: f64, shift: f64) -> Result<[i32; 3], PhysicsError> {
    let mut bounds = [0; 3];
    for (i, b) in bounds.iter_mut().enumerate() {
        let value = (dual.column(i).norm() * radius / TAU + shift).ceil() + 1.0;
        if !value.is_finite() || value >= i32::MAX as f64 {
            return Err(PhysicsError::Unrepresentable);
        }
        *b = value as i32;
    }
    Ok(bounds)
}
fn enumerate(
    mut visit: impl FnMut([i32; 3]) -> Result<(), PhysicsError>,
    b: [i32; 3],
) -> Result<(), PhysicsError> {
    for i in -b[0]..=b[0] {
        for j in -b[1]..=b[1] {
            for k in -b[2]..=b[2] {
                visit([i, j, k])?;
            }
        }
    }
    Ok(())
}

/// Conservative enumeration of the lattice translations m of the box `rb`
/// whose image A (delta + m) can lie within `radius`, in the order of
/// [`enumerate`] (INIT-EWALD-FAST). Necessary conditions, each widened by one
/// index and a relative radius slack of 1e-9: |delta_k + m_k| <= |b_k| r / 2 pi
/// for k = 0, 1 (b_k . A x = 2 pi x_k), and for every (m0, m1) row the interval
/// of m2 where the quadratic |p + a_2 m2|^2 <= r^2 holds. A superset of the
/// sphere's points inside the box, so a caller that applies its exact
/// predicate to every visited point accepts exactly the points the full box
/// loop accepted, in the same order.
struct ImageWalker {
    a: Matrix3<f64>,
    a2: Vector3<f64>,
    a2_norm2: f64,
    half: [f64; 3],
    radius2: f64,
    rb: [i32; 3],
}
impl ImageWalker {
    fn new(a: Matrix3<f64>, b: &Matrix3<f64>, radius: f64, rb: [i32; 3]) -> Self {
        let slack = radius * (1.0 + 1e-9);
        let a2: Vector3<f64> = a.column(2).into();
        Self {
            a,
            a2,
            a2_norm2: a2.norm_squared(),
            half: std::array::from_fn(|k| b.column(k).norm() * slack / TAU),
            radius2: slack * slack,
            rb,
        }
    }
    /// Integers m in [-bound, bound] that can satisfy |center + m| <= half.
    fn range(center: f64, half: f64, bound: i32) -> std::ops::RangeInclusive<i32> {
        let lo = (-center - half).floor() - 1.0;
        let hi = (-center + half).ceil() + 1.0;
        if !(lo.is_finite() && hi.is_finite()) {
            return -bound..=bound;
        }
        let lo = lo.max(-f64::from(bound)) as i32;
        let hi = hi.min(f64::from(bound)) as i32;
        lo..=hi
    }
    fn m0_range(&self, delta: &Vector3<f64>) -> std::ops::RangeInclusive<i32> {
        Self::range(delta[0], self.half[0], self.rb[0])
    }
    /// Visits the candidates of the row m0 (which must lie in the box).
    #[inline]
    fn row(
        &self,
        delta: &Vector3<f64>,
        m0: i32,
        mut visit: impl FnMut([i32; 3]) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError> {
        for m1 in Self::range(delta[1], self.half[1], self.rb[1]) {
            let p =
                self.a * Vector3::new(delta[0] + f64::from(m0), delta[1] + f64::from(m1), delta[2]);
            let pa = p.dot(&self.a2);
            let disc = pa * pa - self.a2_norm2 * (p.norm_squared() - self.radius2);
            let span = if disc.is_nan() {
                -self.rb[2]..=self.rb[2]
            } else if disc < 0.0 {
                continue;
            } else {
                let s = disc.sqrt();
                let lo = ((-pa - s) / self.a2_norm2).floor() - 1.0;
                let hi = ((-pa + s) / self.a2_norm2).ceil() + 1.0;
                if !(lo.is_finite() && hi.is_finite()) {
                    -self.rb[2]..=self.rb[2]
                } else {
                    let lo = lo.max(-f64::from(self.rb[2])) as i32;
                    let hi = hi.min(f64::from(self.rb[2])) as i32;
                    lo..=hi
                }
            };
            for m2 in span {
                visit([m0, m1, m2])?;
            }
        }
        Ok(())
    }
    fn images(
        &self,
        delta: &Vector3<f64>,
        mut visit: impl FnMut([i32; 3]) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError> {
        for m0 in self.m0_range(delta) {
            self.row(delta, m0, &mut visit)?;
        }
        Ok(())
    }
}

/// Parameters shared by the serial evaluation and the distributed plan.
struct Prepared {
    scheme: Scheme,
    eta: f64,
    a: Matrix3<f64>,
    b: Matrix3<f64>,
    omega: f64,
    r_cut: f64,
    g_cut: f64,
    tail: f64,
    rb: [i32; 3],
    gb: [i32; 3],
    positions: Vec<Vector3<f64>>,
    walker: ImageWalker,
    /// Balanced only: ion pairs i <= j in order.
    pairs: Vec<(usize, usize)>,
    /// Balanced only: reciprocal half space inside the cutoff (Miller, |G|^2).
    half_space: Vec<([i32; 3], f64)>,
    /// Balanced only: phase tables per axis, entry ((m + gb_k) * n + ion);
    /// axis 0 carries the ion charge.
    tables: [Vec<Complex64>; 3],
}

fn validate(eta: f64, options: &EwaldOptions, ions: &[Ion]) -> Result<(), PhysicsError> {
    if !eta.is_finite()
        || eta <= 0.0
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.0
        || options.tolerance >= 1.0
        || ions
            .iter()
            .any(|i| !i.charge.is_finite() || i.fractional_position.iter().any(|x| !x.is_finite()))
    {
        return Err(PhysicsError::EwaldInput);
    }
    Ok(())
}

fn prepare(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
    scheme: Scheme,
) -> Result<Prepared, PhysicsError> {
    match scheme {
        Scheme::Reference => prepare_reference(cell, ions, options),
        Scheme::Balanced => prepare_balanced(cell, ions, options),
    }
}

fn positions_of(ions: &[Ion]) -> Vec<Vector3<f64>> {
    ions.iter()
        .map(|i| Vector3::from(i.fractional_position.map(|s| s.rem_euclid(1.0))))
        .collect()
}

fn prepare_reference(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
) -> Result<Prepared, PhysicsError> {
    let length = cell.volume_bohr3().cbrt();
    let eta = options.eta.unwrap_or(PI.sqrt() / length);
    validate(eta, &options, ions)?;
    let a = matrix(cell.lattice_columns_bohr());
    let b = matrix(cell.reciprocal_columns_inverse_bohr());
    let rho_r = covering_radius(&a);
    let rho_g = covering_radius(&b);
    let omega = cell.volume_bohr3();
    let omega_g = TAU.powi(3) / omega;
    // Bounds are per (sum |Z|)^2, avoiding division by zero for empty/zero charges.
    let budget = options.tolerance / length;
    let mut t = (-options.tolerance.ln()).sqrt();
    let (r_cut, g_cut, tail) = loop {
        let u = t / eta;
        let v = 2.0 * eta * t;
        let real_bound =
            PI.sqrt() / (omega * eta.powi(3) * u) * (1.0 + rho_r / u).powi(2) * (-t * t).exp();
        let reciprocal_bound = (2.0 * PI / omega)
            * (8.0 * PI * eta * eta / (omega_g * v))
            * (1.0 + rho_g / v).powi(2)
            * (-t * t).exp();
        if !u.is_finite()
            || !v.is_finite()
            || !real_bound.is_finite()
            || !reciprocal_bound.is_finite()
            || budget == 0.0
        {
            return Err(PhysicsError::Unrepresentable);
        }
        if real_bound + reciprocal_bound <= budget {
            break (
                u + 2.0 * rho_r,
                v + 2.0 * rho_g,
                real_bound + reciprocal_bound,
            );
        }
        t += 1.0;
    };
    let rb = bounds(&b, r_cut, 1.0)?;
    let gb = bounds(&a, g_cut, 0.0)?;
    Ok(Prepared {
        scheme: Scheme::Reference,
        eta,
        a,
        b,
        omega,
        r_cut,
        g_cut,
        tail,
        rb,
        gb,
        positions: positions_of(ions),
        walker: ImageWalker::new(a, &b, r_cut, rb),
        pairs: Vec::new(),
        half_space: Vec::new(),
        tables: [Vec::new(), Vec::new(), Vec::new()],
    })
}

/// Truncation bound of sum_{|x| > cut} f(|x|) over a (shifted) lattice with
/// cell volume `volume` and cell circumradius `rho`, for f positive and
/// decreasing: the counting function lies between the volumes of the balls of
/// radius r -+ rho divided by `volume`, so the sum is at most
/// f(cut) [N_max(cut) - N_min(cut)] + integral_cut^inf f dN_max; `integral`
/// is an upper bound of the latter.
fn lattice_tail(f_cut: f64, cut: f64, rho: f64, volume: f64, integral: f64) -> f64 {
    let shell = 4.0 * PI / (3.0 * volume) * ((cut + rho).powi(3) - (cut - rho).max(0.0).powi(3));
    f_cut * shell + integral
}

/// Balanced truncation bounds (per (sum |Z|)^2) at t = eta r_c = g_c / (2 eta).
fn balanced_bounds(t: f64, eta: f64, omega: f64, rho_r: f64, rho_g: f64) -> (f64, f64, f64) {
    let rc = t / eta;
    let gc = 2.0 * eta * t;
    let e = (-t * t).exp();
    // Real space: 1/2 sum_{|x| > rc} erfc(eta x)/x; with erfc(y) <= exp(-y^2)/(y sqrt(pi))
    // and (r + rho)^2 / r <= r (1 + rho/rc)^2 the integral is at most
    // 2 sqrt(pi) (1 + rho/rc)^2 exp(-t^2) / (Omega eta^3 rc).
    let real_integral =
        2.0 * PI.sqrt() * (1.0 + rho_r / rc).powi(2) * e / (omega * eta.powi(3) * rc);
    let real = 0.5 * lattice_tail(libm::erfc(t) / rc, rc, rho_r, omega, real_integral);
    // Reciprocal: sum_{|G| > gc} (2 pi/Omega) exp(-G^2/4eta^2)/G^2 (|S|^2 <= (sum |Z|)^2);
    // integral at most (2 pi/Omega)(4 pi/Omega_g)(1 + rho/gc)^2 2 eta^2 exp(-t^2)/gc.
    let omega_g = TAU.powi(3) / omega;
    let f_gc = 2.0 * PI / omega * e / (gc * gc);
    let reciprocal_integral =
        2.0 * PI / omega * 4.0 * PI / omega_g * (1.0 + rho_g / gc).powi(2) * 2.0 * eta * eta * e
            / gc;
    let reciprocal = lattice_tail(f_gc, gc, rho_g, omega_g, reciprocal_integral);
    (rc, gc, real + reciprocal)
}

fn prepare_balanced(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
) -> Result<Prepared, PhysicsError> {
    let omega = cell.volume_bohr3();
    let length = omega.cbrt();
    let n = ions.len();
    // Real-space work ~ N^2/2 (4 pi/3) rc^3/Omega, reciprocal ~ N (1/2)(4 pi/3) gc^3 Omega/(2 pi)^3
    // with rc = t/eta, gc = 2 eta t: equal for eta^6 = pi^3 N c / Omega^2.
    let eta = options
        .eta
        .unwrap_or(PI.sqrt() * ((n.max(1) as f64) * BALANCE_COST_RATIO).powf(1.0 / 6.0) / length);
    validate(eta, &options, ions)?;
    let a = matrix(cell.lattice_columns_bohr());
    let b = matrix(cell.reciprocal_columns_inverse_bohr());
    let rho_r = circumradius(&a);
    let rho_g = circumradius(&b);
    let abs_charge: f64 = ions.iter().map(|i| i.charge.abs()).sum();
    let mut budget = options.tolerance / length;
    if n > 0 && abs_charge > 0.0 {
        budget = budget.min(options.tolerance * n as f64 / (abs_charge * abs_charge));
    }
    // Positive and finite (a NaN budget is rejected too).
    if budget.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !budget.is_finite() {
        return Err(PhysicsError::Unrepresentable);
    }
    let mut t: f64 = 1.0;
    let (r_cut, g_cut, tail) = loop {
        let (rc, gc, bound) = balanced_bounds(t, eta, omega, rho_r, rho_g);
        if !rc.is_finite() || !gc.is_finite() || !bound.is_finite() || t > 64.0 {
            return Err(PhysicsError::Unrepresentable);
        }
        if bound <= budget {
            break (rc, gc, bound);
        }
        t += 0.01;
    };
    let rb = bounds(&b, r_cut, 1.0)?;
    let gb = bounds(&a, g_cut, 0.0)?;
    let positions = positions_of(ions);
    let pairs = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
    let mut half_space = Vec::new();
    enumerate(
        |m| {
            let positive = m[0] > 0 || (m[0] == 0 && (m[1] > 0 || (m[1] == 0 && m[2] > 0)));
            if positive {
                let g2 = (b * Vector3::from(m.map(f64::from))).norm_squared();
                if g2 <= g_cut * g_cut {
                    half_space.push((m, g2));
                }
            }
            Ok(())
        },
        gb,
    )?;
    let tables = std::array::from_fn(|k| {
        let mut table = Vec::with_capacity((2 * gb[k] as usize + 1) * n);
        for m in -gb[k]..=gb[k] {
            for (ion, s) in ions.iter().zip(&positions) {
                let r = if k == 0 { ion.charge } else { 1.0 };
                table.push(Complex64::from_polar(r, TAU * f64::from(m) * s[k]));
            }
        }
        table
    });
    Ok(Prepared {
        scheme: Scheme::Balanced,
        eta,
        a,
        b,
        omega,
        r_cut,
        g_cut,
        tail,
        rb,
        gb,
        positions,
        walker: ImageWalker::new(a, &b, r_cut, rb),
        pairs,
        half_space,
        tables,
    })
}

/// Reference real-space terms of ion pair (i, j) and box row m0 in serial order.
fn reference_real_row(
    p: &Prepared,
    ions: &[Ion],
    i: usize,
    j: usize,
    m0: i32,
    visit: &mut impl FnMut(f64),
) -> Result<(), PhysicsError> {
    let delta = p.positions[i] - p.positions[j];
    if !p.walker.m0_range(&delta).contains(&m0) {
        return Ok(());
    }
    let (qi, qj) = (ions[i].charge, ions[j].charge);
    p.walker.row(&delta, m0, |m| {
        if i == j && m == [0; 3] {
            return Ok(());
        }
        let distance = (p.a * (delta + Vector3::from(m.map(f64::from)))).norm();
        if distance == 0.0 {
            return Err(PhysicsError::CoincidentIons);
        }
        if distance <= p.r_cut {
            visit(0.5 * qi * qj * libm::erfc(p.eta * distance) / distance);
        }
        Ok(())
    })
}

/// Balanced real-space term of the ion pair (i <= j): w q_i q_j sum erfc/x.
fn balanced_real_pair(p: &Prepared, ions: &[Ion], i: usize, j: usize) -> Result<f64, PhysicsError> {
    let delta = p.positions[i] - p.positions[j];
    let mut sum = 0.0;
    p.walker.images(&delta, |m| {
        if i == j && m == [0; 3] {
            return Ok(());
        }
        let r = p.a * (delta + Vector3::from(m.map(f64::from)));
        let d2 = r.norm_squared();
        if d2 == 0.0 {
            return Err(PhysicsError::CoincidentIons);
        }
        if d2 <= p.r_cut * p.r_cut {
            let d = d2.sqrt();
            sum += libm::erfc(p.eta * d) / d;
        }
        Ok(())
    })?;
    let weight = if i == j { 0.5 } else { 1.0 };
    Ok(weight * ions[i].charge * ions[j].charge * sum)
}

/// Reciprocal term of reciprocal lattice point m; None for m = 0 or outside the
/// cutoff sphere (reference scheme).
fn reciprocal_term(p: &Prepared, ions: &[Ion], m: [i32; 3]) -> Option<f64> {
    if m == [0; 3] {
        return None;
    }
    let mv = Vector3::from(m.map(f64::from));
    let g2 = (p.b * mv).norm_squared();
    // The serial predicate exactly (a NaN g2 is skipped, as before).
    let inside = g2 <= p.g_cut * p.g_cut;
    if !inside {
        return None;
    }
    let structure: Complex64 = ions
        .iter()
        .zip(&p.positions)
        .map(|(ion, s)| Complex64::from_polar(ion.charge, TAU * mv.dot(s)))
        .sum();
    Some((2.0 * PI / p.omega) * (-g2 / (4.0 * p.eta * p.eta)).exp() / g2 * structure.norm_sqr())
}

/// Balanced reciprocal term of half-space vector `index` (G and -G together).
fn balanced_reciprocal(p: &Prepared, index: usize) -> f64 {
    let (m, g2) = p.half_space[index];
    let n = p.positions.len();
    let row = |k: usize| {
        let at = (m[k] + p.gb[k]) as usize * n;
        &p.tables[k][at..at + n]
    };
    let (t0, t1, t2) = (row(0), row(1), row(2));
    let mut s = Complex64::new(0.0, 0.0);
    for ((x, y), z) in t0.iter().zip(t1).zip(t2) {
        s += x * y * z;
    }
    (4.0 * PI / p.omega) * (-g2 / (4.0 * p.eta * p.eta)).exp() / g2 * s.norm_sqr()
}

fn finish(
    p: &Prepared,
    ions: &[Ion],
    real: f64,
    reciprocal: f64,
) -> Result<EwaldEnergy, PhysicsError> {
    let eta = p.eta;
    let omega = p.omega;
    let total_charge: f64 = ions.iter().map(|i| i.charge).sum();
    let abs_charge: f64 = ions.iter().map(|i| i.charge.abs()).sum();
    let self_energy = -eta / PI.sqrt() * ions.iter().map(|i| i.charge * i.charge).sum::<f64>();
    let background = -PI * total_charge * total_charge / (2.0 * omega * eta * eta);
    let energy = real + reciprocal + self_energy + background;
    if !energy.is_finite() || !(p.tail * abs_charge * abs_charge).is_finite() {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(EwaldEnergy {
        energy: Hartree(energy),
        real: Hartree(real),
        reciprocal: Hartree(reciprocal),
        self_energy: Hartree(self_energy),
        background: Hartree(background),
        eta,
        real_cutoff_bohr: p.r_cut,
        reciprocal_cutoff_inverse_bohr: p.g_cut,
        tail_bound: Hartree(p.tail * abs_charge * abs_charge),
    })
}

/// Ewald energy with the scheme of [`scheme`] (reference unless
/// `BAANDI_EWALD_FAST=on`).
pub fn energy(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
) -> Result<EwaldEnergy, PhysicsError> {
    energy_with(cell, ions, options, scheme())
}

/// Ewald energy with an explicit scheme.
pub fn energy_with(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
    scheme: Scheme,
) -> Result<EwaldEnergy, PhysicsError> {
    let plan = EwaldPlan::with_scheme(cell, ions, options, scheme)?;
    let mut real = 0.0;
    plan.visit_real(0..plan.real_candidates, &mut |t| real += t)?;
    let mut reciprocal = 0.0;
    plan.visit_reciprocal(0..plan.reciprocal_candidates, &mut |t| reciprocal += t);
    plan.finish_sums(real, reciprocal)
}

/// Points of the enumeration box `b` (the order of `enumerate`).
fn box_points(b: [i32; 3]) -> Result<usize, PhysicsError> {
    b.iter()
        .map(|&e| usize::try_from(2 * i64::from(e) + 1).ok())
        .try_fold(1usize, |acc, n| n.and_then(|n| acc.checked_mul(n)))
        .ok_or(PhysicsError::Unrepresentable)
}

/// Point `k` of the enumeration box `b`, in the order of `enumerate`.
fn box_point(b: [i32; 3], k: usize) -> [i32; 3] {
    let n1 = (2 * b[1] + 1) as usize;
    let n2 = (2 * b[2] + 1) as usize;
    [
        (k / (n1 * n2)) as i32 - b[0],
        ((k / n2) % n1) as i32 - b[1],
        (k % n2) as i32 - b[2],
    ]
}

/// The Ewald sum split into independent terms (INIT-SCALE-3): the candidates of
/// the real-space sum and of the reciprocal sum are numbered; `real_terms` /
/// `reciprocal_terms` return the accepted terms of a candidate range in serial
/// order; `finish` adds a complete term list sequentially from +0.0. Skipped
/// candidates add nothing in the serial loop, so the terms of contiguous
/// candidate ranges, concatenated in range order and summed by `finish`, give
/// [`energy`] bit for bit for any partition.
///
/// Reference scheme: a real-space candidate is an ion pair (i, j in order) and
/// a row m0 of the enumeration box (INIT-EWALD-FAST; the row's translations are
/// pruned to the cutoff sphere, see `ImageWalker`); a reciprocal candidate is a
/// point of the reciprocal box. Balanced scheme: a real-space candidate is an
/// ion pair i <= j (one term per pair), a reciprocal candidate a vector of the
/// half space inside the cutoff.
pub struct EwaldPlan<'a> {
    ions: &'a [Ion],
    p: Prepared,
    rows: usize,
    real_candidates: usize,
    reciprocal_candidates: usize,
}
impl<'a> EwaldPlan<'a> {
    /// Plan with the scheme of [`scheme`].
    pub fn new(cell: &Cell, ions: &'a [Ion], options: EwaldOptions) -> Result<Self, PhysicsError> {
        Self::with_scheme(cell, ions, options, scheme())
    }
    pub fn with_scheme(
        cell: &Cell,
        ions: &'a [Ion],
        options: EwaldOptions,
        scheme: Scheme,
    ) -> Result<Self, PhysicsError> {
        let p = prepare(cell, ions, options, scheme)?;
        let (rows, real_candidates, reciprocal_candidates) = match scheme {
            Scheme::Reference => {
                let rows = usize::try_from(2 * i64::from(p.rb[0]) + 1)
                    .map_err(|_| PhysicsError::Unrepresentable)?;
                let real = ions
                    .len()
                    .checked_mul(ions.len())
                    .and_then(|n| n.checked_mul(rows))
                    .ok_or(PhysicsError::Unrepresentable)?;
                (rows, real, box_points(p.gb)?)
            }
            Scheme::Balanced => (0, p.pairs.len(), p.half_space.len()),
        };
        Ok(Self {
            ions,
            p,
            rows,
            real_candidates,
            reciprocal_candidates,
        })
    }
    pub fn scheme(&self) -> Scheme {
        self.p.scheme
    }
    pub fn real_candidates(&self) -> usize {
        self.real_candidates
    }
    pub fn reciprocal_candidates(&self) -> usize {
        self.reciprocal_candidates
    }
    fn visit_real(
        &self,
        range: std::ops::Range<usize>,
        visit: &mut impl FnMut(f64),
    ) -> Result<(), PhysicsError> {
        let n = self.ions.len();
        let end = range.end.min(self.real_candidates);
        match self.p.scheme {
            Scheme::Reference => {
                for c in range.start..end {
                    let pair = c / self.rows;
                    let m0 = (c % self.rows) as i32 - self.p.rb[0];
                    reference_real_row(&self.p, self.ions, pair / n, pair % n, m0, visit)?;
                }
            }
            Scheme::Balanced => {
                for c in range.start..end {
                    let (i, j) = self.p.pairs[c];
                    visit(balanced_real_pair(&self.p, self.ions, i, j)?);
                }
            }
        }
        Ok(())
    }
    fn visit_reciprocal(&self, range: std::ops::Range<usize>, visit: &mut impl FnMut(f64)) {
        let end = range.end.min(self.reciprocal_candidates);
        match self.p.scheme {
            Scheme::Reference => {
                for c in range.start..end {
                    if let Some(term) = reciprocal_term(&self.p, self.ions, box_point(self.p.gb, c))
                    {
                        visit(term);
                    }
                }
            }
            Scheme::Balanced => {
                for c in range.start..end {
                    visit(balanced_reciprocal(&self.p, c));
                }
            }
        }
    }
    /// Appends the accepted real-space terms of candidates `range` to `out`.
    pub fn real_terms(
        &self,
        range: std::ops::Range<usize>,
        out: &mut Vec<f64>,
    ) -> Result<(), PhysicsError> {
        self.visit_real(range, &mut |t| out.push(t))
    }
    /// Appends the accepted reciprocal terms of candidates `range` to `out`.
    pub fn reciprocal_terms(&self, range: std::ops::Range<usize>, out: &mut Vec<f64>) {
        self.visit_reciprocal(range, &mut |t| out.push(t))
    }
    /// The energy from complete term lists (all candidates, serial order).
    pub fn finish(&self, real: &[f64], reciprocal: &[f64]) -> Result<EwaldEnergy, PhysicsError> {
        self.finish_sums(accumulate(0.0, real), accumulate(0.0, reciprocal))
    }
    /// The energy from the two sums accumulated in the serial order (for
    /// example by `accumulate` chained over contiguous candidate blocks).
    pub fn finish_sums(&self, real: f64, reciprocal: f64) -> Result<EwaldEnergy, PhysicsError> {
        finish(&self.p, self.ions, real, reciprocal)
    }
}

/// `start` plus `terms` added one at a time in order: the serial loop's
/// association, so chaining over the blocks of a partition from +0.0 gives the
/// serial sum bit for bit.
pub fn accumulate(start: f64, terms: &[f64]) -> f64 {
    let mut sum = start;
    for t in terms {
        sum += t;
    }
    sum
}

/// Cartesian -dE/dR in Ha/Bohr, including real and reciprocal terms.
/// Self and uniform-background energies have no position derivative at fixed cell.
/// Uses exactly the energy evaluator's truncation spheres and eta.
pub fn forces(
    cell: &Cell,
    ions: &[Ion],
    options: EwaldOptions,
) -> Result<Vec<[f64; 3]>, PhysicsError> {
    let parameters = energy(cell, ions, options)?;
    let p = prepare(cell, ions, options, scheme())?;
    let eta = parameters.eta;
    let a = p.a;
    let b = p.b;
    let gb = bounds(&a, parameters.reciprocal_cutoff_inverse_bohr, 0.0)?;
    let positions = &p.positions;
    let mut result = vec![[0.0; 3]; ions.len()];
    for (i, ion) in ions.iter().enumerate() {
        for (j, other) in ions.iter().enumerate() {
            let delta = positions[i] - positions[j];
            p.walker.images(&delta, |m| {
                if i == j && m == [0; 3] {
                    return Ok(());
                }
                let r = a * (positions[i] - positions[j] + Vector3::from(m.map(f64::from)));
                let distance = r.norm();
                if distance <= parameters.real_cutoff_bohr {
                    let factor = ion.charge
                        * other.charge
                        * (libm::erfc(eta * distance) / distance.powi(3)
                            + 2.0 * eta / PI.sqrt() * (-(eta * distance).powi(2)).exp()
                                / distance.powi(2));
                    for axis in 0..3 {
                        result[i][axis] += factor * r[axis];
                    }
                }
                Ok(())
            })?;
        }
    }
    enumerate(
        |m| {
            if m == [0; 3] {
                return Ok(());
            }
            let mv = Vector3::from(m.map(f64::from));
            let g = b * mv;
            let g2 = g.norm_squared();
            if g2 <= parameters.reciprocal_cutoff_inverse_bohr.powi(2) {
                let structure: Complex64 = ions
                    .iter()
                    .zip(positions)
                    .map(|(ion, s)| Complex64::from_polar(ion.charge, TAU * mv.dot(s)))
                    .sum();
                let prefactor =
                    4.0 * PI / cell.volume_bohr3() * (-g2 / (4.0 * eta * eta)).exp() / g2;
                for (i, ion) in ions.iter().enumerate() {
                    let phase = Complex64::from_polar(ion.charge, TAU * mv.dot(&positions[i]));
                    for axis in 0..3 {
                        result[i][axis] += prefactor * (structure.conj() * phase).im * g[axis];
                    }
                }
            }
            Ok(())
        },
        gb,
    )?;
    if result.iter().flatten().any(|v| !v.is_finite()) {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(result)
}

/// Exact `3N x 3N` Hermitian Ewald force-constant (dynamical) matrix
/// `C_ewald(q)_{(kappa, alpha), (kappa', beta)} = d^2 E_ewald / (d u_{kappa alpha}^* d u_{kappa' beta})`
/// in `Ha / Bohr^2` under the C-type Fourier convention
/// `C(q) = sum_R Phi_{(0, kappa, alpha), (R, kappa', beta)} exp(+i q . R)`.
///
/// Supports both Gamma (`q = 0` modulo integer reciprocal lattice vectors, where
/// `q + G = 0` is excluded and exact acoustic sum rule holds) and general `q != 0`
/// (including non-TRIM wavevectors). Uses unwrapped atomic fractional coordinates
/// consistently between real and reciprocal sums so `C(q)` matches `dV_loc(q)` and
/// `dV_NL(q)` even when atomic coordinates lie outside `[0, 1)`.
pub fn dynamical_matrix(
    cell: &Cell,
    ions: &[Ion],
    q_frac: [f64; 3],
    options: EwaldOptions,
) -> Result<Vec<Vec<Complex64>>, PhysicsError> {
    if q_frac.iter().any(|x| !x.is_finite()) {
        return Err(PhysicsError::EwaldInput);
    }
    let q_wrapped =
        dft_geometry::kpoints::wrap_fractional(q_frac).map_err(|_| PhysicsError::EwaldInput)?;
    // Validate caller's options first, then tighten tolerance for 2nd derivatives.
    let _ = prepare_reference(cell, ions, options)?;
    let deriv_options = EwaldOptions {
        eta: options.eta,
        tolerance: options.tolerance.min(1e-15),
    };
    let p = prepare_reference(cell, ions, deriv_options)?;
    let n = ions.len();
    let dim = 3 * n;
    let mut mat = vec![vec![Complex64::new(0.0, 0.0); dim]; dim];
    if n == 0 {
        return Ok(mat);
    }

    let eta = p.eta;
    let two_eta_over_sqrt_pi = 2.0 * eta / PI.sqrt();
    let r_cut2 = p.r_cut * p.r_cut;
    let g_cut2 = p.g_cut * p.g_cut;
    let qv = Vector3::from(q_wrapped);

    // Preserve exact unwrapped fractional coordinates `s_raw = s_wrap + n_shift`
    // so C-type phase factors stay exact for atoms outside [0, 1).
    let s_raw: Vec<Vector3<f64>> = ions
        .iter()
        .map(|ion| Vector3::from(ion.fractional_position))
        .collect();
    let n_shift: Vec<Vector3<f64>> = s_raw
        .iter()
        .zip(&p.positions)
        .map(|(raw, wrap)| Vector3::from_fn(|k, _| (raw[k] - wrap[k]).round()))
        .collect();

    // 1. Real-space contribution:
    // With d = A * (s_wrap[i] - s_wrap[j] + m) = tau_i - tau_j + L where
    // L = m - n_i + n_j = -R, the C-type phase exp(+i q . R) is exp(-i q . L).
    for (i, ion_i) in ions.iter().enumerate() {
        for (j, ion_j) in ions.iter().enumerate() {
            let delta = p.positions[i] - p.positions[j];
            let shift_diff = n_shift[j] - n_shift[i];
            let qij = ion_i.charge * ion_j.charge;
            p.walker.images(&delta, |m| {
                if i == j && m == [0; 3] {
                    return Ok(());
                }
                let mv = Vector3::from(m.map(f64::from));
                let r = p.a * (delta + mv);
                let d2 = r.norm_squared();
                if d2 == 0.0 {
                    return Err(PhysicsError::CoincidentIons);
                }
                if d2 <= r_cut2 {
                    let dist = d2.sqrt();
                    let eta_r = eta * dist;
                    let erfc_term = libm::erfc(eta_r);
                    let exp_term = (-eta_r * eta_r).exp();
                    let inv_r2 = 1.0 / d2;
                    let inv_r3 = inv_r2 / dist;
                    let a_coef = erfc_term * inv_r3 + two_eta_over_sqrt_pi * exp_term * inv_r2;
                    let b_coef = 3.0 * a_coef * inv_r2
                        + 2.0 * eta * eta * two_eta_over_sqrt_pi * exp_term * inv_r2;
                    let lattice_l = mv + shift_diff;
                    let phase = Complex64::from_polar(1.0, -TAU * qv.dot(&lattice_l));
                    for a in 0..3 {
                        for b in 0..3 {
                            let h_ab = b_coef * r[a] * r[b] - if a == b { a_coef } else { 0.0 };
                            let term = qij * h_ab;
                            mat[3 * i + a][3 * j + b] -= phase * term;
                            mat[3 * i + a][3 * i + b] += Complex64::new(term, 0.0);
                        }
                    }
                }
                Ok(())
            })?;
        }
    }

    // 2a. Reciprocal-space sum over q + G != 0.
    // Shift = 1.0 covers |q_wrapped_k| <= 0.5 safely on arbitrary skewed cells.
    let gb_q = bounds(&p.a, p.g_cut, 1.0)?;
    let mut phases = vec![Complex64::new(0.0, 0.0); n];
    let inv_4eta2 = 1.0 / (4.0 * eta * eta);
    let four_pi_over_omega = 4.0 * PI / p.omega;
    enumerate(
        |m| {
            let kg_frac = Vector3::new(
                q_wrapped[0] + f64::from(m[0]),
                q_wrapped[1] + f64::from(m[1]),
                q_wrapped[2] + f64::from(m[2]),
            );
            let kg = p.b * kg_frac;
            let kg2 = kg.norm_squared();
            if kg2 <= 1e-24 || kg2 > g_cut2 {
                return Ok(());
            }
            let weight = four_pi_over_omega * (-kg2 * inv_4eta2).exp() / kg2;
            for (i, (ion, s)) in ions.iter().zip(&s_raw).enumerate() {
                phases[i] = Complex64::from_polar(ion.charge, TAU * kg_frac.dot(s));
            }
            for (i, &pi) in phases.iter().enumerate() {
                for (j, &pj) in phases.iter().enumerate() {
                    let zz_phase = pi * pj.conj();
                    for a in 0..3 {
                        let w_a = weight * kg[a];
                        for b in 0..3 {
                            mat[3 * i + a][3 * j + b] += zz_phase * (w_a * kg[b]);
                        }
                    }
                }
            }
            Ok(())
        },
        gb_q,
    )?;

    // 2b. q-independent diagonal on-site reciprocal subtraction (G != 0).
    enumerate(
        |m| {
            if m == [0; 3] {
                return Ok(());
            }
            let mv = Vector3::from(m.map(f64::from));
            let g = p.b * mv;
            let g2 = g.norm_squared();
            if g2 > g_cut2 {
                return Ok(());
            }
            let weight = four_pi_over_omega * (-g2 * inv_4eta2).exp() / g2;
            let mut structure = Complex64::new(0.0, 0.0);
            for (i, (ion, s)) in ions.iter().zip(&s_raw).enumerate() {
                let ph = Complex64::from_polar(ion.charge, TAU * mv.dot(s));
                phases[i] = ph;
                structure += ph;
            }
            let structure_conj = structure.conj();
            for (i, &ph) in phases.iter().enumerate() {
                let coeff = weight * (ph * structure_conj).re;
                for a in 0..3 {
                    let c_a = coeff * g[a];
                    for b in 0..3 {
                        mat[3 * i + a][3 * i + b] -= Complex64::new(c_a * g[b], 0.0);
                    }
                }
            }
            Ok(())
        },
        p.gb,
    )?;

    if mat
        .iter()
        .flatten()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(PhysicsError::Unrepresentable);
    }
    Ok(mat)
}

/// Convenience wrapper for [`dynamical_matrix`] accepting [`Atom`] slices and
/// ionic valence charges (`Z_kappa`) with default [`EwaldOptions`].
pub fn ewald_dynamical_matrix(
    cell: &Cell,
    atoms: &[Atom],
    charges: &[f64],
    q_frac: [f64; 3],
) -> Result<Vec<Vec<Complex64>>, PhysicsError> {
    if atoms.len() != charges.len() {
        return Err(PhysicsError::EwaldInput);
    }
    let ions: Vec<Ion> = atoms
        .iter()
        .zip(charges)
        .map(|(atom, &charge)| Ion {
            charge,
            fractional_position: atom.fractional_position,
        })
        .collect();
    dynamical_matrix(cell, &ions, q_frac, EwaldOptions::default())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod dfpt_tests {
    use super::*;

    fn si_cell() -> Cell {
        let a = 10.26;
        Cell::from_user_rows_bohr([
            [0.0, a / 2.0, a / 2.0],
            [a / 2.0, 0.0, a / 2.0],
            [a / 2.0, a / 2.0, 0.0],
        ])
        .unwrap()
    }

    fn max_hermiticity_err(m: &[Vec<Complex64>]) -> f64 {
        let mut err = 0.0_f64;
        for (i, row) in m.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                err = err.max((val - m[j][i].conj()).norm());
            }
        }
        err
    }

    fn max_asr_err(m: &[Vec<Complex64>], n_atoms: usize) -> f64 {
        let mut err = 0.0_f64;
        for i in 0..n_atoms {
            for a in 0..3 {
                for b in 0..3 {
                    let sum: Complex64 = (0..n_atoms).map(|j| m[3 * i + a][3 * j + b]).sum();
                    err = err.max(sum.norm());
                }
            }
        }
        err
    }

    fn supercell_fd_ewald_dynmat(
        prim_cell: &Cell,
        atoms: &[Atom],
        charges: &[f64],
        supercell: [usize; 3],
        q_frac: [f64; 3],
        delta_bohr: f64,
    ) -> Vec<Vec<Complex64>> {
        let [n0, n1, n2] = supercell;
        let prim_cols = prim_cell.lattice_columns_bohr();
        let sc_cols = std::array::from_fn(|row| {
            [
                prim_cols[row][0] * n0 as f64,
                prim_cols[row][1] * n1 as f64,
                prim_cols[row][2] * n2 as f64,
            ]
        });
        let sc_cell = Cell::from_matrix_columns_bohr(sc_cols).unwrap();
        let n_prim = atoms.len();
        let mut sc_ions = Vec::new();
        let mut shifts = Vec::new();
        for r0 in 0..n0 {
            for r1 in 0..n1 {
                for r2 in 0..n2 {
                    for (k, atom) in atoms.iter().enumerate() {
                        sc_ions.push(Ion {
                            charge: charges[k],
                            fractional_position: [
                                (atom.fractional_position[0] + r0 as f64) / n0 as f64,
                                (atom.fractional_position[1] + r1 as f64) / n1 as f64,
                                (atom.fractional_position[2] + r2 as f64) / n2 as f64,
                            ],
                        });
                        shifts.push(([r0 as i32, r1 as i32, r2 as i32], k));
                    }
                }
            }
        }
        let dim = 3 * n_prim;
        let mut c_fd = vec![vec![Complex64::new(0.0, 0.0); dim]; dim];
        let opts = EwaldOptions {
            eta: None,
            tolerance: 1e-15,
        };
        // Displace reference-cell atom (R=0, kp) along axis beta -> yields
        // Phi_{(R, kappa, alpha), (0, kp, beta)} = Phi_{(0, kappa, alpha), (-R, kp, beta)}.
        // Therefore C(q)_{kappa a, kp b} = sum_R Phi_{(R, kappa, a), (0, kp, b)} exp(-i 2pi q.R).
        for kp in 0..n_prim {
            for beta in 0..3 {
                let mut d_cart = [0.0; 3];
                d_cart[beta] = delta_bohr;
                let d_frac = sc_cell.cartesian_bohr_to_fractional(d_cart);

                let mut plus = sc_ions.clone();
                let mut minus = sc_ions.clone();
                for (ax, &df) in d_frac.iter().enumerate() {
                    plus[kp].fractional_position[ax] += df;
                    minus[kp].fractional_position[ax] -= df;
                }
                let f_plus = forces(&sc_cell, &plus, opts).unwrap();
                let f_minus = forces(&sc_cell, &minus, opts).unwrap();
                for (sc_idx, &(r_shift, kappa)) in shifts.iter().enumerate() {
                    let dot = q_frac[0] * r_shift[0] as f64
                        + q_frac[1] * r_shift[1] as f64
                        + q_frac[2] * r_shift[2] as f64;
                    let phase = Complex64::from_polar(1.0, -TAU * dot);
                    for alpha in 0..3 {
                        let phi =
                            -(f_plus[sc_idx][alpha] - f_minus[sc_idx][alpha]) / (2.0 * delta_bohr);
                        c_fd[3 * kappa + alpha][3 * kp + beta] += phase * phi;
                    }
                }
            }
        }
        c_fd
    }

    #[test]
    fn ewald_dynmat_hermiticity_asr_conjugation_periodicity_and_eta_invariance() {
        let skew = Cell::from_user_rows_bohr([[7.2, 0.5, 0.2], [0.8, 6.8, -0.3], [0.4, 0.6, 8.1]])
            .unwrap();
        // Include an atom with negative fractional coordinates to exercise unwrapped C-type phases.
        let atoms = [
            Atom::new("A", [-0.125, 0.1, 0.2]),
            Atom::new("B", [0.37, 0.42, 0.61]),
            Atom::new("C", [0.71, -0.23, 0.85]),
        ];
        let charges = [4.0, -2.5, 3.0];

        // (a) + (b) Gamma q = 0: Hermiticity, ASR, purely real.
        let c0 = ewald_dynamical_matrix(&skew, &atoms, &charges, [0.0; 3]).unwrap();
        assert!(max_hermiticity_err(&c0) < 1e-13);
        assert!(max_asr_err(&c0, atoms.len()) < 1e-13);
        let max_im = c0
            .iter()
            .flatten()
            .map(|z| z.im.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_im < 1e-13, "Gamma Ewald C(0) imaginary part {max_im:e}");

        // (c) Non-TRIM wavevector q = (0.25, 0.15, 0.1): Hermiticity, C(-q) = conj(C(q)),
        // periodicity C(q + G) = C(q), and eta-invariance.
        let q = [0.25, 0.15, 0.10];
        let cq = ewald_dynamical_matrix(&skew, &atoms, &charges, q).unwrap();
        let cmq = ewald_dynamical_matrix(&skew, &atoms, &charges, [-q[0], -q[1], -q[2]]).unwrap();
        let cqg = ewald_dynamical_matrix(
            &skew,
            &atoms,
            &charges,
            [q[0] + 2.0, q[1] - 1.0, q[2] + 3.0],
        )
        .unwrap();
        assert!(max_hermiticity_err(&cq) < 1e-13);
        // Confirm non-TRIM matrix is genuinely complex!
        let max_im_q = cq
            .iter()
            .flatten()
            .map(|z| z.im.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_im_q > 1e-3,
            "expected nonzero imaginary part at non-TRIM q"
        );

        let mut conj_err = 0.0_f64;
        let mut period_err = 0.0_f64;
        for i in 0..cq.len() {
            for j in 0..cq.len() {
                conj_err = conj_err.max((cmq[i][j] - cq[i][j].conj()).norm());
                period_err = period_err.max((cqg[i][j] - cq[i][j]).norm());
            }
        }
        assert!(conj_err < 1e-13, "C(-q) vs conj(C(q)) err={conj_err:e}");
        assert!(period_err < 1e-13, "C(q+G) vs C(q) err={period_err:e}");

        // eta-invariance at non-TRIM q catches any real/reciprocal phase-sign mismatch!
        let ions: Vec<Ion> = atoms
            .iter()
            .zip(&charges)
            .map(|(a, &charge)| Ion {
                charge,
                fractional_position: a.fractional_position,
            })
            .collect();
        let eta0 = PI.sqrt() / skew.volume_bohr3().cbrt();
        for factor in [0.7, 1.35] {
            let c_alt = dynamical_matrix(
                &skew,
                &ions,
                q,
                EwaldOptions {
                    eta: Some(eta0 * factor),
                    tolerance: 1e-15,
                },
            )
            .unwrap();
            let diff = cq
                .iter()
                .flatten()
                .zip(c_alt.iter().flatten())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0_f64, f64::max);
            assert!(diff < 1e-11, "eta factor {factor} diff={diff:e}");
        }
    }

    #[test]
    fn ewald_dynmat_matches_central_fd_at_gamma_and_commensurate_q() {
        let cell = si_cell();
        let atoms = [
            Atom::new("Si", [0.0, 0.0, 0.0]),
            Atom::new("Si", [0.25, 0.25, 0.25]),
        ];
        let charges = [4.0, 4.0];
        let delta = 1e-4;

        // 1. Gamma q = (0, 0, 0) on 1x1x1 unit cell.
        let c_gamma = ewald_dynamical_matrix(&cell, &atoms, &charges, [0.0, 0.0, 0.0]).unwrap();
        let fd_gamma =
            supercell_fd_ewald_dynmat(&cell, &atoms, &charges, [1, 1, 1], [0.0; 3], delta);
        let err_gamma = c_gamma
            .iter()
            .flatten()
            .zip(fd_gamma.iter().flatten())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(err_gamma < 1e-9, "Gamma FD err={err_gamma:e} Ha/Bohr^2");

        // 2. Commensurate q = (0.5, 0, 0) on 2x1x1 supercell.
        let q_half = [0.5, 0.0, 0.0];
        let c_half = ewald_dynamical_matrix(&cell, &atoms, &charges, q_half).unwrap();
        let fd_half = supercell_fd_ewald_dynmat(&cell, &atoms, &charges, [2, 1, 1], q_half, delta);
        let err_half = c_half
            .iter()
            .flatten()
            .zip(fd_half.iter().flatten())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(err_half < 1e-9, "q=(0.5,0,0) FD err={err_half:e} Ha/Bohr^2");

        // 3. Complex non-TRIM commensurate q = (1/3, 0, 0) on 3x1x1 supercell
        //    (skewed cell + unequal atoms so imaginary parts are strictly nonzero!).
        let skew =
            Cell::from_user_rows_bohr([[5.8, 0.3, 0.0], [0.2, 6.1, 0.4], [0.0, 0.5, 6.4]]).unwrap();
        let skew_atoms = [
            Atom::new("A", [0.0, 0.0, 0.0]),
            Atom::new("B", [0.27, 0.31, 0.41]),
        ];
        let skew_charges = [4.0, 2.0];
        let q_third = [1.0 / 3.0, 0.0, 0.0];
        let c_third = ewald_dynamical_matrix(&skew, &skew_atoms, &skew_charges, q_third).unwrap();
        let fd_third =
            supercell_fd_ewald_dynmat(&skew, &skew_atoms, &skew_charges, [3, 1, 1], q_third, delta);
        let max_im = c_third
            .iter()
            .flatten()
            .map(|z| z.im.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_im > 1e-3, "expected complex C_ewald at q=(1/3,0,0)");
        let err_third = c_third
            .iter()
            .flatten()
            .zip(fd_third.iter().flatten())
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            err_third < 1e-9,
            "q=(1/3,0,0) FD err={err_third:e} Ha/Bohr^2"
        );
    }
}
