//! Direct radial quadrature; lengths are Bohr and wave numbers Bohr^-1.
use crate::Pseudopotential;
use std::f64::consts::PI;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RadialError {
    #[error("invalid radial mesh: {0}")]
    Mesh(&'static str),
    #[error("invalid radial argument: {0}")]
    Argument(&'static str),
}
#[derive(Debug)]
pub struct RadialMesh {
    r: Vec<f64>,
    rab: Vec<f64>,
}
impl RadialMesh {
    pub fn new(r: Vec<f64>, rab: Vec<f64>) -> Result<Self, RadialError> {
        if r.len() < 2 || r.len() != rab.len() {
            return Err(RadialError::Mesh("need equal lengths >= 2"));
        }
        if r.iter().any(|x| !x.is_finite() || *x < 0.0) || r.windows(2).any(|w| w[1] <= w[0]) {
            return Err(RadialError::Mesh(
                "r must be finite, nonnegative and strictly increasing",
            ));
        }
        if rab.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(RadialError::Mesh("rab must be finite and positive"));
        }
        Ok(Self { r, rab })
    }
    pub fn r(&self) -> &[f64] {
        &self.r
    }
    pub fn rab(&self) -> &[f64] {
        &self.rab
    }
    /// Integrate sampled f(r) dr using Simpson weights in the mesh index.
    pub fn integrate(&self, values: &[f64]) -> Result<f64, RadialError> {
        if values.len() != self.r.len() || values.iter().any(|x| !x.is_finite()) {
            return Err(RadialError::Argument(
                "integrand length or non-finite values",
            ));
        }
        finite(integrate(values.len(), |i| values[i] * self.rab[i]))
    }
}
fn finite(x: f64) -> Result<f64, RadialError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(RadialError::Argument("unrepresentable result"))
    }
}
// Composite 1/3 rule; even point counts use a final 3/8 panel.
// Two points alone use trapezoidal integration in the index coordinate.
fn integrate(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    if n < 2 {
        return 0.0;
    }
    if n == 2 {
        return (f(0) + f(1)) * 0.5;
    }
    let last = if n.is_multiple_of(2) { n - 4 } else { n - 1 };
    let mut sum = 0.0;
    let mut correction = 0.0;
    let mut add = |x: f64| {
        let y = x - correction;
        let t = sum + y;
        correction = (t - sum) - y;
        sum = t;
    };
    for i in (0..last).step_by(2) {
        add((f(i) + 4.0 * f(i + 1) + f(i + 2)) / 3.0);
    }
    if n.is_multiple_of(2) {
        add(3.0 * (f(last) + 3.0 * f(last + 1) + 3.0 * f(last + 2) + f(last + 3)) / 8.0);
    }
    sum
}
/// Spherical Bessel j_l, l <= 3, x >= 0.
pub fn spherical_bessel(l: usize, x: f64) -> Result<f64, RadialError> {
    if l > 3 || !x.is_finite() || x < 0.0 {
        return Err(RadialError::Argument("j_l requires l <= 3, finite x >= 0"));
    }
    Ok(bessel(l, x))
}
fn bessel(l: usize, x: f64) -> f64 {
    if x < 4.0 {
        let mut term = 1.0;
        for k in 1..=l {
            term *= x / (2 * k + 1) as f64;
        }
        let mut sum = term;
        for k in 1..80 {
            term *= -x * x / (2 * k * (2 * l + 2 * k + 1)) as f64;
            sum += term;
            if term.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        return sum;
    }
    let (sin, cos) = x.sin_cos();
    let mut prev = sin / x;
    if l == 0 {
        return prev;
    }
    let mut cur = (prev - cos) / x;
    for k in 1..l {
        let next = (2 * k + 1) as f64 / x * cur - prev;
        prev = cur;
        cur = next;
    }
    cur
}
/// Real normalized harmonics. m=-l..l; negative m are sine, positive cosine.
/// Includes Condon-Shortley P_l^m and an additional (-1)^m in real combinations.
/// Direction is normalized internally; zero/non-finite directions are rejected.
pub fn real_spherical_harmonic(
    l: usize,
    m: isize,
    direction: [f64; 3],
) -> Result<f64, RadialError> {
    if l > 3 || m.unsigned_abs() > l || direction.iter().any(|v| !v.is_finite()) {
        return Err(RadialError::Argument("Y_lm index or direction"));
    }
    let norm = direction[0].hypot(direction[1]).hypot(direction[2]);
    if norm == 0.0 || !norm.is_finite() {
        return Err(RadialError::Argument("zero or unrepresentable direction"));
    }
    let z = (direction[2] / norm).clamp(-1.0, 1.0);
    let phi = direction[1].atan2(direction[0]);
    let a = m.unsigned_abs();
    let mut p = 1.0;
    for k in 1..=a {
        p *= -((2 * k - 1) as f64) * ((1.0 - z) * (1.0 + z)).sqrt();
    }
    if l > a {
        let mut prev = p;
        p *= (2 * a + 1) as f64 * z;
        for k in a + 2..=l {
            let next = ((2 * k - 1) as f64 * z * p - (k + a - 1) as f64 * prev) / (k - a) as f64;
            prev = p;
            p = next;
        }
    }
    let ratio = ((l - a + 1)..=l + a).fold(1.0, |v, k| v / k as f64);
    let norm = ((2 * l + 1) as f64 / (4.0 * PI) * ratio).sqrt();
    let angular = if m == 0 {
        1.0
    } else {
        let sign = if a.is_multiple_of(2) { 1.0 } else { -1.0 };
        2.0_f64.sqrt()
            * sign
            * if m < 0 {
                (a as f64 * phi).sin()
            } else {
                (a as f64 * phi).cos()
            }
    };
    Ok(norm * p * angular)
}

/// GK18: every real harmonic of one direction up to `lmax`, written to
/// `out[l * l + l + m]` (`out.len() >= (lmax + 1)^2`). Each value is
/// `real_spherical_harmonic(l, m, direction)` bit for bit: the direction
/// terms (norm, cos theta, phi) and sin/cos(|m| phi) are formed once with the
/// same operations, and the per-(l, m) arithmetic is the same sequence. Same
/// errors (checked once for the direction).
pub fn real_spherical_harmonics_upto(
    lmax: usize,
    direction: [f64; 3],
    out: &mut [f64],
) -> Result<(), RadialError> {
    if lmax > 3 || out.len() < (lmax + 1) * (lmax + 1) || direction.iter().any(|v| !v.is_finite()) {
        return Err(RadialError::Argument("Y_lm index or direction"));
    }
    let norm = direction[0].hypot(direction[1]).hypot(direction[2]);
    if norm == 0.0 || !norm.is_finite() {
        return Err(RadialError::Argument("zero or unrepresentable direction"));
    }
    let z = (direction[2] / norm).clamp(-1.0, 1.0);
    let phi = direction[1].atan2(direction[0]);
    // sin/cos(a phi) for a = 1..=lmax, as the single-value function forms
    // them: separate `sin` and `cos` calls. The opaque argument keeps the
    // compiler from fusing the pair into one sincos call, whose last bit can
    // differ from `sin`/`cos` (seen on aarch64 macOS).
    let mut trig = [(0.0, 0.0); 4];
    for (a, t) in trig.iter_mut().enumerate().take(lmax + 1).skip(1) {
        let x = a as f64 * phi;
        *t = (std::hint::black_box(x).sin(), std::hint::black_box(x).cos());
    }
    for l in 0..=lmax {
        for m in -(l as isize)..=l as isize {
            let a = m.unsigned_abs();
            let mut p = 1.0;
            for k in 1..=a {
                p *= -((2 * k - 1) as f64) * ((1.0 - z) * (1.0 + z)).sqrt();
            }
            if l > a {
                let mut prev = p;
                p *= (2 * a + 1) as f64 * z;
                for k in a + 2..=l {
                    let next =
                        ((2 * k - 1) as f64 * z * p - (k + a - 1) as f64 * prev) / (k - a) as f64;
                    prev = p;
                    p = next;
                }
            }
            let ratio = ((l - a + 1)..=l + a).fold(1.0, |v, k| v / k as f64);
            let norm = ((2 * l + 1) as f64 / (4.0 * PI) * ratio).sqrt();
            let angular = if m == 0 {
                1.0
            } else {
                let sign = if a.is_multiple_of(2) { 1.0 } else { -1.0 };
                2.0_f64.sqrt() * sign * if m < 0 { trig[a].0 } else { trig[a].1 }
            };
            out[(l * l + l).wrapping_add_signed(m)] = norm * p * angular;
        }
    }
    Ok(())
}

/// Local transform view. The endpoint is the last mesh point <= requested r_max.
pub struct LocalTransform<'a> {
    mesh: &'a RadialMesh,
    v: &'a [f64],
    z: f64,
    volume: f64,
    n: usize,
}
impl<'a> LocalTransform<'a> {
    pub fn new(
        mesh: &'a RadialMesh,
        v_hartree: &'a [f64],
        z: f64,
        volume: f64,
        r_max: Option<f64>,
    ) -> Result<Self, RadialError> {
        if v_hartree.len() != mesh.r.len()
            || v_hartree.iter().any(|v| !v.is_finite())
            || !z.is_finite()
            || z <= 0.0
            || !volume.is_finite()
            || volume <= 0.0
        {
            return Err(RadialError::Argument("local samples, charge or volume"));
        }
        let end = *mesh.r.last().expect("validated mesh");
        let limit = r_max.unwrap_or(end.min(10.0));
        if !limit.is_finite() || limit <= 0.0 || limit > end {
            return Err(RadialError::Argument("r_max outside mesh"));
        }
        let n = mesh.r.partition_point(|r| *r <= limit);
        if n < 2 {
            return Err(RadialError::Argument(
                "r_max includes fewer than two points",
            ));
        }
        Ok(Self {
            mesh,
            v: v_hartree,
            z,
            volume,
            n,
        })
    }
    pub fn effective_r_max(&self) -> f64 {
        self.mesh.r[self.n - 1]
    }
    fn short_integral(&self, g: f64) -> f64 {
        integrate(self.n, |i| {
            let r = self.mesh.r[i];
            // r^2[V + Z erf(r)/r], finite even at r=0; no division by r.
            (r * r * self.v[i] + self.z * r * libm::erf(r)) * bessel(0, g * r) * self.mesh.rab[i]
        })
    }
    /// V_loc(G), in Ha, for strictly positive G in Bohr^-1.
    pub fn at_g(&self, g: f64) -> Result<f64, RadialError> {
        if !g.is_finite() || g <= 0.0 || !(g * self.effective_r_max()).is_finite() {
            return Err(RadialError::Argument("G must be finite and positive"));
        }
        finite(
            4.0 * PI / self.volume
                * (self.short_integral(g) - self.z * (-g * g / 4.0).exp() / (g * g)),
        )
    }
    /// Finite Coulomb-subtracted G=0 constant, in Ha. Adds pi*Z/Omega
    /// to the erf-subtracted integral, including its analytic tail to infinity.
    pub fn alpha_z(&self) -> Result<f64, RadialError> {
        finite(4.0 * PI / self.volume * self.short_integral(0.0) + PI * self.z / self.volume)
    }
}
impl Pseudopotential {
    pub fn local_transform(
        &self,
        volume_bohr3: f64,
        r_max: Option<f64>,
    ) -> Result<LocalTransform<'_>, RadialError> {
        LocalTransform::new(
            &self.mesh,
            &self.local,
            self.z_valence(),
            volume_bohr3,
            r_max,
        )
    }
    pub fn projector_transform(&self, index: usize, q: f64) -> Result<f64, RadialError> {
        let p = self
            .projectors()
            .get(index)
            .ok_or(RadialError::Argument("projector index"))?;
        projector_transform(&self.mesh, p.l, &p.radial_times_r, q)
    }
}
/// 4*pi*integral r*u(r)*j_l(qr) dr, u=r*beta in Bohr^-1/2.
/// Samples may be a prefix ending at the projector cutoff, with zero beyond.
/// No volume, angular, phase, or structure-factor prefactors are included.
pub fn projector_transform(
    mesh: &RadialMesh,
    l: usize,
    radial_times_r: &[f64],
    q: f64,
) -> Result<f64, RadialError> {
    let n = radial_times_r.len();
    if l > 3
        || !q.is_finite()
        || q < 0.0
        || n == 0
        || n > mesh.r.len()
        || radial_times_r.iter().any(|x| !x.is_finite())
        || !(q * mesh.r[n - 1]).is_finite()
    {
        return Err(RadialError::Argument("projector samples, l or q"));
    }
    finite(
        4.0 * PI
            * integrate(n, |i| {
                mesh.r[i] * radial_times_r[i] * bessel(l, q * mesh.r[i]) * mesh.rab[i]
            }),
    )
}

/// Fourier transform of a spherical density rho(r), in electrons/Bohr^3.
/// Returns electrons: 4*pi integral r^2 rho(r) j0(qr) dr. Unlike PP_RHOATOM,
/// PP_NLCC is a density, not a radial charge already multiplied by 4*pi*r^2.
/// Uses the same index-coordinate Simpson/3/8 quadrature as local/projectors.
pub fn spherical_density_transform(
    mesh: &RadialMesh,
    rho: &[f64],
    q: f64,
) -> Result<f64, RadialError> {
    if rho.len() != mesh.r.len()
        || rho.iter().any(|v| !v.is_finite())
        || !q.is_finite()
        || q < 0.0
        || !(q * mesh.r[mesh.r.len() - 1]).is_finite()
    {
        return Err(RadialError::Argument("density samples or q"));
    }
    finite(
        4.0 * PI
            * integrate(rho.len(), |i| {
                let r = mesh.r[i];
                r * r * rho[i] * bessel(0, q * r) * mesh.rab[i]
            }),
    )
}

/// Research-only radial endpoint selection. Defaults preserve existing numerics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LocalMesh {
    #[default]
    Baandi,
    QeLike,
    /// `QeLike` endpoint plus the reference code's G=0 convention: the constant
    /// is the plain mesh integral of r (r V + Z), which omits the first interval
    /// [0, r_1] of a mesh that does not start at r = 0 (BAANDI integrates the
    /// Coulomb part analytically and includes it).
    QeLikeG0,
}
impl LocalMesh {
    pub fn name(self) -> &'static str {
        match self {
            Self::Baandi => "baandi",
            Self::QeLike => "qe_like",
            Self::QeLikeG0 => "qe_like_g0",
        }
    }
}
/// Research-only even-count quadrature; odd counts always use the existing rule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RadialEvenRule {
    #[default]
    Simpson3_8,
    SimpsonQuadraticEnd,
}
impl RadialEvenRule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Simpson3_8 => "simpson_3_8",
            Self::SimpsonQuadraticEnd => "simpson_quadratic_end",
        }
    }
}
fn integrate_rule(n: usize, f: impl Fn(usize) -> f64, rule: RadialEvenRule) -> f64 {
    if rule == RadialEvenRule::Simpson3_8 || !n.is_multiple_of(2) || n < 4 {
        return integrate(n, f);
    }
    integrate(n - 1, &f) + (-f(n - 3) + 8.0 * f(n - 2) + 5.0 * f(n - 1)) / 12.0
}
impl RadialMesh {
    pub fn integrate_with_rule(
        &self,
        values: &[f64],
        rule: RadialEvenRule,
    ) -> Result<f64, RadialError> {
        if rule == RadialEvenRule::Simpson3_8 {
            return self.integrate(values);
        }
        if values.len() != self.r.len() || values.iter().any(|x| !x.is_finite()) {
            return Err(RadialError::Argument(
                "integrand length or non-finite values",
            ));
        }
        finite(integrate_rule(
            values.len(),
            |i| values[i] * self.rab[i],
            rule,
        ))
    }
}
/// Additive research view; the original LocalTransform implementation is unchanged.
pub struct ConventionLocalTransform<'a> {
    base: LocalTransform<'a>,
    rule: RadialEvenRule,
    g0_plain: bool,
}
impl ConventionLocalTransform<'_> {
    pub fn effective_r_max(&self) -> f64 {
        self.base.effective_r_max()
    }
    fn short_integral(&self, g: f64) -> f64 {
        let b = &self.base;
        integrate_rule(
            b.n,
            |i| {
                let r = b.mesh.r[i];
                (r * r * b.v[i] + b.z * r * libm::erf(r)) * bessel(0, g * r) * b.mesh.rab[i]
            },
            self.rule,
        )
    }
    pub fn at_g(&self, g: f64) -> Result<f64, RadialError> {
        if self.rule == RadialEvenRule::Simpson3_8 {
            return self.base.at_g(g);
        }
        if !g.is_finite() || g <= 0.0 || !(g * self.effective_r_max()).is_finite() {
            return Err(RadialError::Argument("G must be finite and positive"));
        }
        finite(
            4.0 * PI / self.base.volume
                * (self.short_integral(g) - self.base.z * (-g * g / 4.0).exp() / (g * g)),
        )
    }
    /// GK18: the g-independent factor r^2 V + Z r erf(r) of the short-range
    /// integrand on the integration points (formed once per transform).
    pub fn short_prefactor(&self) -> Vec<f64> {
        let b = &self.base;
        (0..b.n)
            .map(|i| {
                let r = b.mesh.r[i];
                r * r * b.v[i] + b.z * r * libm::erf(r)
            })
            .collect()
    }
    /// GK18: [`Self::short_integral_at`] from `prefactor` ([`Self::short_prefactor`])
    /// and `j0[i] = j_0(g r_i)` ([`bessel_samples`] of the same `g`): the
    /// same integrand products and quadrature, so the same bits.
    pub fn short_integral_from(&self, prefactor: &[f64], j0: &[f64]) -> f64 {
        let b = &self.base;
        let f = |i: usize| prefactor[i] * j0[i] * b.mesh.rab[i];
        if self.rule == RadialEvenRule::Simpson3_8 {
            integrate(b.n, f)
        } else {
            integrate_rule(b.n, f, self.rule)
        }
    }
    /// GK16: the Coulomb-subtracted short-range integral that [`Self::at_g`]
    /// uses at `g` (same quadrature and rule), for tabulation. Smooth and even
    /// in `g`; [`Self::at_g_with_short`] completes it to V_loc(G).
    pub fn short_integral_at(&self, g: f64) -> f64 {
        if self.rule == RadialEvenRule::Simpson3_8 {
            self.base.short_integral(g)
        } else {
            self.short_integral(g)
        }
    }
    /// GK16: V_loc(G) from a short-range integral value `short` (exact or
    /// interpolated), with the analytic Coulomb part and the argument checks
    /// of [`Self::at_g`]; `at_g_with_short(g, short_integral_at(g))` equals
    /// `at_g(g)` bit for bit.
    pub fn at_g_with_short(&self, g: f64, short: f64) -> Result<f64, RadialError> {
        if !g.is_finite() || g <= 0.0 || !(g * self.effective_r_max()).is_finite() {
            return Err(RadialError::Argument("G must be finite and positive"));
        }
        let b = &self.base;
        finite(4.0 * PI / b.volume * (short - b.z * (-g * g / 4.0).exp() / (g * g)))
    }
    pub fn alpha_z(&self) -> Result<f64, RadialError> {
        if self.g0_plain {
            let b = &self.base;
            // Plain mesh integral of r (r V + Z), no analytic head or tail.
            let plain = integrate_rule(
                b.n,
                |i| {
                    let r = b.mesh.r[i];
                    r * (r * b.v[i] + b.z) * b.mesh.rab[i]
                },
                self.rule,
            );
            return finite(4.0 * PI / b.volume * plain);
        }
        if self.rule == RadialEvenRule::Simpson3_8 {
            return self.base.alpha_z();
        }
        finite(
            4.0 * PI / self.base.volume * self.short_integral(0.0)
                + PI * self.base.z / self.base.volume,
        )
    }
}
impl Pseudopotential {
    pub fn local_transform_with_conventions(
        &self,
        volume: f64,
        local_mesh: LocalMesh,
        rule: RadialEvenRule,
    ) -> Result<ConventionLocalTransform<'_>, RadialError> {
        let mut base = self.local_transform(volume, None)?;
        if local_mesh != LocalMesh::Baandi {
            let n = self
                .mesh
                .r
                .iter()
                .position(|&r| r > 10.0)
                .map_or(self.mesh.r.len(), |i| i + 1);
            base.n = 2 * n.div_ceil(2) - 1;
            if base.n < 2 {
                return Err(RadialError::Argument(
                    "local mesh includes fewer than two points",
                ));
            }
        }
        Ok(ConventionLocalTransform {
            base,
            rule,
            g0_plain: local_mesh == LocalMesh::QeLikeG0,
        })
    }
    pub fn projector_transform_with_rule(
        &self,
        index: usize,
        q: f64,
        rule: RadialEvenRule,
    ) -> Result<f64, RadialError> {
        if rule == RadialEvenRule::Simpson3_8 {
            return self.projector_transform(index, q);
        }
        let p = self
            .projectors()
            .get(index)
            .ok_or(RadialError::Argument("projector index"))?;
        projector_transform_with_rule(&self.mesh, p.l, &p.radial_times_r, q, rule)
    }
}

pub fn projector_transform_with_rule(
    mesh: &RadialMesh,
    l: usize,
    radial_times_r: &[f64],
    q: f64,
    rule: RadialEvenRule,
) -> Result<f64, RadialError> {
    if rule == RadialEvenRule::Simpson3_8 {
        return projector_transform(mesh, l, radial_times_r, q);
    }
    let n = radial_times_r.len();
    if l > 3
        || !q.is_finite()
        || q < 0.0
        || n == 0
        || n > mesh.r.len()
        || radial_times_r.iter().any(|x| !x.is_finite())
        || !(q * mesh.r[n - 1]).is_finite()
    {
        return Err(RadialError::Argument("projector samples, l or q"));
    }
    finite(
        4.0 * PI
            * integrate_rule(
                n,
                |i| mesh.r[i] * radial_times_r[i] * bessel(l, q * mesh.r[i]) * mesh.rab[i],
                rule,
            ),
    )
}

/// GK18: `projector_transform_with_rule(mesh, l, samples[c], q, rule)` for
/// every channel `c` of one mesh and one `l`, bit for bit (same validation per
/// channel, same integrand products, same quadrature), with j_l(q r_i)
/// evaluated once per mesh point for all channels instead of once per channel.
/// `bessel_scratch` is reused between calls.
pub fn projector_transforms_same_l(
    mesh: &RadialMesh,
    l: usize,
    samples: &[&[f64]],
    q: f64,
    rule: RadialEvenRule,
    bessel_scratch: &mut Vec<f64>,
) -> Vec<Result<f64, RadialError>> {
    let valid = |s: &[f64]| {
        let n = s.len();
        !(l > 3
            || !q.is_finite()
            || q < 0.0
            || n == 0
            || n > mesh.r.len()
            || s.iter().any(|x| !x.is_finite())
            || !(q * mesh.r[n - 1]).is_finite())
    };
    let longest = samples
        .iter()
        .filter(|s| valid(s))
        .map(|s| s.len())
        .max()
        .unwrap_or(0);
    bessel_scratch.clear();
    bessel_scratch.extend((0..longest).map(|i| bessel(l, q * mesh.r[i])));
    let j = &bessel_scratch[..];
    samples
        .iter()
        .map(|s| {
            if !valid(s) {
                return Err(RadialError::Argument("projector samples, l or q"));
            }
            let n = s.len();
            let f = |i: usize| mesh.r[i] * s[i] * j[i] * mesh.rab[i];
            finite(
                4.0 * PI
                    * if rule == RadialEvenRule::Simpson3_8 {
                        integrate(n, f)
                    } else {
                        integrate_rule(n, f, rule)
                    },
            )
        })
        .collect()
}

/// GK18: `out[i] = j_l(q r_i)` for every mesh point, the exact values the
/// transforms below use (`l <= 3`, finite `q >= 0`).
pub fn bessel_samples(
    mesh: &RadialMesh,
    l: usize,
    q: f64,
    out: &mut Vec<f64>,
) -> Result<(), RadialError> {
    if l > 3 || !q.is_finite() || q < 0.0 || !(q * mesh.r[mesh.r.len() - 1]).is_finite() {
        return Err(RadialError::Argument("j_l requires l <= 3, finite x >= 0"));
    }
    out.clear();
    out.extend(mesh.r.iter().map(|r| bessel(l, q * r)));
    Ok(())
}

/// GK18: [`spherical_density_transform_with_rule`] with `j0[i] = j_0(q r_i)`
/// supplied ([`bessel_samples`] of the same `q`): same checks, same integrand
/// products, same quadrature, so the same bits.
pub fn spherical_density_transform_with_samples(
    mesh: &RadialMesh,
    rho: &[f64],
    q: f64,
    rule: RadialEvenRule,
    j0: &[f64],
) -> Result<f64, RadialError> {
    if rho.len() != mesh.r.len()
        || rho.iter().any(|v| !v.is_finite())
        || !q.is_finite()
        || q < 0.0
        || !(q * mesh.r[mesh.r.len() - 1]).is_finite()
        || j0.len() < rho.len()
    {
        return Err(RadialError::Argument("density samples or q"));
    }
    let f = |i: usize| {
        let r = mesh.r[i];
        r * r * rho[i] * j0[i] * mesh.rab[i]
    };
    finite(
        4.0 * PI
            * if rule == RadialEvenRule::Simpson3_8 {
                integrate(rho.len(), f)
            } else {
                integrate_rule(rho.len(), f, rule)
            },
    )
}

pub fn spherical_density_transform_with_rule(
    mesh: &RadialMesh,
    rho: &[f64],
    q: f64,
    rule: RadialEvenRule,
) -> Result<f64, RadialError> {
    if rule == RadialEvenRule::Simpson3_8 {
        return spherical_density_transform(mesh, rho, q);
    }
    if rho.len() != mesh.r.len()
        || rho.iter().any(|v| !v.is_finite())
        || !q.is_finite()
        || q < 0.0
        || !(q * mesh.r[mesh.r.len() - 1]).is_finite()
    {
        return Err(RadialError::Argument("density samples or q"));
    }
    finite(
        4.0 * PI
            * integrate_rule(
                rho.len(),
                |i| {
                    let r = mesh.r[i];
                    r * r * rho[i] * bessel(0, q * r) * mesh.rab[i]
                },
                rule,
            ),
    )
}

/// Largest Lagrange stencil a [`RadialTransformTable`] accepts.
pub const RADIAL_TABLE_MAX_POINTS: usize = 10;
/// GK14 run-table node spacing (Bohr^-1) and Lagrange stencil. Chosen from the
/// measured scan (`tests/all/radial_table.rs`, PseudoDojo Ge, Te, Si, O, Mg,
/// Fe, Ir, I, B and Si.pz-vbc, q <= 11 Bohr^-1): worst transform error
/// relative to the channel peak 7.4e-15 (8 points, 0.005), against 1.3e-8
/// for 4 points at the same spacing and 2.1e-7 for 4 points at 0.01.
pub const RADIAL_TABLE_STEP: f64 = 0.005;
pub const RADIAL_TABLE_POINTS: usize = 8;

/// GK14: one radial transform `4 pi int r f(r) j_l(q r) rab dr` (exactly the
/// quadrature of [`projector_transform_with_rule`]) tabulated on the uniform
/// nodes `q_i = i * step` and evaluated by `points`-point Lagrange
/// interpolation in the node index. Nodes left of zero use the parity
/// `T(-q) = (-1)^l T(q)` of `j_l`, so the stencil stays centred near q = 0;
/// the table extends `points / 2 + 1` nodes past `q_max`.
///
/// The table approximates the quadrature (it is not bit-identical); its error
/// is measured, not assumed (`tests/all/radial_table.rs`). [`Self::eval`]
/// does no allocation and no quadrature; it returns `None` outside
/// `[0, q_max]` so the caller can fall back to the direct quadrature.
#[derive(Debug, Clone)]
pub struct RadialTransformTable {
    inv_step: f64,
    q_max: f64,
    points: usize,
    parity: f64,
    /// 1 / prod_{k != j} (j - k) for the stencil nodes 0..points.
    inv_denominator: [f64; RADIAL_TABLE_MAX_POINTS],
    values: Vec<f64>,
}
impl RadialTransformTable {
    /// Tabulate `projector_transform_with_rule(mesh, l, radial_times_r, q, rule)`
    /// for `0 <= q <= q_max`. `step` must be positive and finite and `points`
    /// even, in `2..=RADIAL_TABLE_MAX_POINTS`. Errors are those of the
    /// quadrature at any node.
    pub fn new(
        mesh: &RadialMesh,
        l: usize,
        radial_times_r: &[f64],
        rule: RadialEvenRule,
        q_max: f64,
        step: f64,
        points: usize,
    ) -> Result<Self, RadialError> {
        let nodes = Self::nodes(q_max, step, points)?;
        let values = (0..nodes)
            .map(|i| projector_transform_with_rule(mesh, l, radial_times_r, i as f64 * step, rule))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_nodes(l, q_max, step, points, values)
    }
    /// Node count of a table for `(q_max, step, points)`; node `i` sits at
    /// `q = i as f64 * step`. Same argument checks as [`Self::new`].
    pub fn nodes(q_max: f64, step: f64, points: usize) -> Result<usize, RadialError> {
        if !(step.is_finite() && step > 0.0)
            || !(q_max.is_finite() && q_max >= 0.0)
            || !(2..=RADIAL_TABLE_MAX_POINTS).contains(&points)
            || !points.is_multiple_of(2)
        {
            return Err(RadialError::Argument("radial table step, q_max or points"));
        }
        let last = (q_max / step).ceil();
        if last >= 1e8 {
            return Err(RadialError::Argument("radial table too long"));
        }
        Ok(last as usize + points / 2 + 2)
    }
    /// A table from node values computed by the caller (for example split
    /// over ranks): `values[i]` must be the transform of angular momentum `l`
    /// at `q = i as f64 * step`, `values.len() == Self::nodes(q_max, step, points)`.
    pub fn from_nodes(
        l: usize,
        q_max: f64,
        step: f64,
        points: usize,
        values: Vec<f64>,
    ) -> Result<Self, RadialError> {
        if values.len() != Self::nodes(q_max, step, points)?
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(RadialError::Argument("radial table node values"));
        }
        let mut inv_denominator = [0.0; RADIAL_TABLE_MAX_POINTS];
        for (j, d) in inv_denominator.iter_mut().enumerate().take(points) {
            let mut p = 1.0;
            for k in 0..points {
                if k != j {
                    p *= j as f64 - k as f64;
                }
            }
            *d = 1.0 / p;
        }
        Ok(Self {
            inv_step: 1.0 / step,
            q_max,
            points,
            parity: if l.is_multiple_of(2) { 1.0 } else { -1.0 },
            inv_denominator,
            values,
        })
    }
    /// Largest q served by [`Self::eval`].
    pub fn q_max(&self) -> f64 {
        self.q_max
    }
    /// Node count (diagnostics).
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    /// Interpolated transform at `q`; `None` for q outside `[0, q_max]` or
    /// non-finite q. Allocation-free.
    #[inline]
    pub fn eval(&self, q: f64) -> Option<f64> {
        if !(0.0..=self.q_max).contains(&q) {
            return None;
        }
        let p = self.points;
        let x = q * self.inv_step;
        // Stencil i0 .. i0 + p - 1 with x in [i0 + p/2 - 1, i0 + p/2).
        let i0 = x.floor() as isize - (p / 2) as isize + 1;
        let t = x - i0 as f64;
        // Prefix and suffix products of (t - k).
        let mut left = [1.0; RADIAL_TABLE_MAX_POINTS];
        let mut right = [1.0; RADIAL_TABLE_MAX_POINTS];
        for k in 1..p {
            left[k] = left[k - 1] * (t - (k - 1) as f64);
        }
        for k in (0..p - 1).rev() {
            right[k] = right[k + 1] * (t - (k + 1) as f64);
        }
        let mut sum = 0.0;
        for j in 0..p {
            let i = i0 + j as isize;
            let f = if i < 0 {
                self.parity * self.values[i.unsigned_abs()]
            } else {
                self.values[i as usize]
            };
            sum += left[j] * right[j] * self.inv_denominator[j] * f;
        }
        Some(sum)
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;
    #[test]
    fn table_reproduces_nodes_interpolates_and_rejects_bad_input() {
        let n = 801;
        let h = 0.01;
        let mesh = RadialMesh::new((0..n).map(|i| i as f64 * h).collect(), vec![h; n]).unwrap();
        let f: Vec<_> = mesh.r().iter().map(|r| r * r * (-r * r).exp()).collect();
        let rule = RadialEvenRule::SimpsonQuadraticEnd;
        for l in 0..=3 {
            let t = RadialTransformTable::new(&mesh, l, &f, rule, 5.0, 0.01, 8).unwrap();
            for i in [0, 1, 7, 250, 500] {
                let q = i as f64 * 0.01;
                let exact = projector_transform_with_rule(&mesh, l, &f, q, rule).unwrap();
                assert!((t.eval(q).unwrap() - exact).abs() <= 1e-15 * exact.abs().max(1.0));
            }
            let mut worst = 0.0_f64;
            for i in 0..997 {
                let q = i as f64 * 0.005017;
                let exact = projector_transform_with_rule(&mesh, l, &f, q, rule).unwrap();
                worst = worst.max((t.eval(q).unwrap() - exact).abs());
            }
            assert!(worst < 1e-12, "l={l} worst={worst:e}");
            assert!(t.eval(5.0 + 1e-9).is_none());
            assert!(t.eval(-1e-9).is_none());
            assert!(t.eval(f64::NAN).is_none());
        }
        assert!(RadialTransformTable::new(&mesh, 0, &f, rule, 1.0, 0.0, 8).is_err());
        assert!(RadialTransformTable::new(&mesh, 0, &f, rule, 1.0, 0.01, 5).is_err());
        assert!(RadialTransformTable::new(&mesh, 0, &f, rule, f64::NAN, 0.01, 8).is_err());
    }
}

#[cfg(test)]
mod core_tests {
    use super::*;
    #[test]
    fn gaussian_core_fourier_oracle() {
        // rho = Q*(a/pi)^(3/2)*exp(-a*r^2); transform Q*exp(-q^2/(4a)).
        // Frozen MF06 relative cap 1e-10; both odd and even mesh lengths.
        for n in [2001, 2002] {
            let h = 0.005;
            let mesh = RadialMesh::new((0..n).map(|i| i as f64 * h).collect(), vec![h; n]).unwrap();
            for a in [0.5, 1.0, 2.0] {
                let rho: Vec<_> = mesh
                    .r()
                    .iter()
                    .map(|r| 3.0 * (a / PI).powf(1.5) * (-a * r * r).exp())
                    .collect();
                for q in [0.0, 0.3, 1.0, 3.0] {
                    let actual = spherical_density_transform(&mesh, &rho, q).unwrap();
                    let expected = 3.0 * (-q * q / (4.0 * a)).exp();
                    let error = (actual - expected).abs() / expected;
                    println!("core Gaussian n={n} a={a} q={q} relative_error={error:e}");
                    assert!(error <= 1e-10);
                }
            }
        }
    }
}

#[cfg(test)]
mod convention_tests {
    use super::*;
    #[test]
    fn polynomial_degree_and_odd_identity() {
        for n in 3..20 {
            for h in [0.125_f64, 1.0, 2.0] {
                for degree in 0..=3 {
                    let f = |i: usize| (i as f64 * h).powi(degree) * h;
                    let exact = ((n - 1) as f64 * h).powi(degree + 1) / f64::from(degree + 1);
                    let cubic = integrate_rule(n, f, RadialEvenRule::Simpson3_8);
                    let quadratic = integrate_rule(n, f, RadialEvenRule::SimpsonQuadraticEnd);
                    // Simpson panels integrate cubics; the one-interval quadratic
                    // interpolant integrates quadratics and has +h^4/4 cubic error.
                    let expected_error = if n % 2 == 0 && degree == 3 {
                        h.powi(4) / 4.0
                    } else {
                        0.0
                    };
                    assert!((cubic - exact).abs() < 1e-12 * exact.max(1.0));
                    assert!((quadratic - exact - expected_error).abs() < 1e-12 * exact.max(1.0));
                    if n % 2 == 1 {
                        assert_eq!(cubic.to_bits(), quadratic.to_bits());
                    }
                }
            }
        }
    }
    #[test]
    fn specified_last_interval_weights() {
        // Scale impulse samples by 12 so all expected arithmetic is exact binary.
        for n in [4, 6, 10] {
            for (offset, weight) in [(3, -1.0), (2, 8.0), (1, 5.0)] {
                let impulse = |i| if i == n - offset { 12.0 } else { 0.0 };
                let panel = integrate(n - 1, impulse);
                assert_eq!(
                    integrate_rule(n, impulse, RadialEvenRule::SimpsonQuadraticEnd) - panel,
                    weight
                );
            }
        }
        assert_eq!(
            integrate_rule(2, |i| i as f64, RadialEvenRule::SimpsonQuadraticEnd),
            0.5
        );
    }
}

// ------------------------------------------------------------------------
// USPP-S1 (ADR 0067 decision 3): radial primitives for augmentation charges.
// The l <= 3 functions above are unchanged (bit-identical NC numerics, and
// their l > 3 rejections stay tested); the extended functions below return
// the same bits for l <= 3 and add 4 <= l <= 7 (Bessel) and l <= 6 (harmonics).

/// Largest spherical Bessel order served by [`spherical_bessel_extended`].
pub const MAX_BESSEL_L: usize = 7;
/// Largest real-harmonic degree served by [`real_spherical_harmonic_extended`].
pub const MAX_HARMONIC_L: usize = 6;

impl RadialMesh {
    /// Integrate the first `values.len()` mesh points (at least two) with the
    /// rule of [`RadialMesh::integrate`].
    pub fn integrate_prefix(&self, values: &[f64]) -> Result<f64, RadialError> {
        if values.len() < 2 || values.len() > self.r.len() || values.iter().any(|x| !x.is_finite())
        {
            return Err(RadialError::Argument(
                "integrand length or non-finite values",
            ));
        }
        finite(integrate(values.len(), |i| values[i] * self.rab[i]))
    }
}

fn bessel_high(l: usize, x: f64) -> f64 {
    if l <= 3 {
        return bessel(l, x);
    }
    if x < (l + 4) as f64 {
        // Alternating power series; for x < l + 4 <= 11 the largest term stays
        // within a few units of the result's scale (no upward recurrence for x < l).
        let mut term = 1.0;
        for k in 1..=l {
            term *= x / (2 * k + 1) as f64;
        }
        let mut sum = term;
        for k in 1..200 {
            term *= -x * x / (2 * k * (2 * l + 2 * k + 1)) as f64;
            sum += term;
            if term.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        return sum;
    }
    // x >= l + 4 > l: upward recurrence from j0, j1 is stable.
    let (sin, cos) = x.sin_cos();
    let mut prev = sin / x;
    let mut cur = (prev - cos) / x;
    for k in 1..l {
        let next = (2 * k + 1) as f64 / x * cur - prev;
        prev = cur;
        cur = next;
    }
    cur
}

/// Spherical Bessel j_l(x) for l <= 7, finite x >= 0. Equal bit for bit to
/// [`spherical_bessel`] for l <= 3; for 4 <= l <= 7 a power series for
/// x < l + 4 and upward recurrence above.
pub fn spherical_bessel_extended(l: usize, x: f64) -> Result<f64, RadialError> {
    if l > MAX_BESSEL_L || !x.is_finite() || x < 0.0 {
        return Err(RadialError::Argument("j_l requires l <= 7, finite x >= 0"));
    }
    Ok(bessel_high(l, x))
}

/// `out[l] = spherical_bessel_extended(l, x)` for `l <= lmax <= 7`.
pub fn spherical_bessel_upto(lmax: usize, x: f64, out: &mut [f64]) -> Result<(), RadialError> {
    if lmax > MAX_BESSEL_L || out.len() <= lmax || !x.is_finite() || x < 0.0 {
        return Err(RadialError::Argument("j_l requires l <= 7, finite x >= 0"));
    }
    for (l, o) in out.iter_mut().enumerate().take(lmax + 1) {
        *o = bessel_high(l, x);
    }
    Ok(())
}

/// j_l'(x) for l <= 6: `-j_1` for l = 0, else `(l j_{l-1} - (l+1) j_{l+1}) / (2l+1)`
/// (finite at x = 0, no division by x).
pub fn spherical_bessel_derivative(l: usize, x: f64) -> Result<f64, RadialError> {
    if l + 1 > MAX_BESSEL_L || !x.is_finite() || x < 0.0 {
        return Err(RadialError::Argument("j_l' requires l <= 6, finite x >= 0"));
    }
    Ok(if l == 0 {
        -bessel_high(1, x)
    } else {
        (l as f64 * bessel_high(l - 1, x) - (l + 1) as f64 * bessel_high(l + 1, x))
            / (2 * l + 1) as f64
    })
}

/// Y_lm for 4 <= l <= 6 from cos(theta) = z, sin(theta) = s >= 0 and
/// sin/cos(|m| phi). Same recurrence as `real_spherical_harmonic`, but sin(theta)
/// is supplied as hypot(x, y)/|q| instead of sqrt((1-z)(1+z)), which keeps full
/// accuracy near the poles (the l <= 3 function, kept bit-identical, loses
/// about 1e-16/sin(theta) there).
fn harmonic_value(l: usize, m: isize, z: f64, s: f64, sin_a: f64, cos_a: f64) -> f64 {
    let a = m.unsigned_abs();
    let mut p = 1.0;
    for k in 1..=a {
        p *= -((2 * k - 1) as f64) * s;
    }
    if l > a {
        let mut prev = p;
        p *= (2 * a + 1) as f64 * z;
        for k in a + 2..=l {
            let next = ((2 * k - 1) as f64 * z * p - (k + a - 1) as f64 * prev) / (k - a) as f64;
            prev = p;
            p = next;
        }
    }
    let ratio = ((l - a + 1)..=l + a).fold(1.0, |v, k| v / k as f64);
    let norm = ((2 * l + 1) as f64 / (4.0 * PI) * ratio).sqrt();
    let angular = if m == 0 {
        1.0
    } else {
        let sign = if a.is_multiple_of(2) { 1.0 } else { -1.0 };
        2.0_f64.sqrt() * sign * if m < 0 { sin_a } else { cos_a }
    };
    norm * p * angular
}

/// Real harmonic Y_lm for l <= 6 with the convention of
/// [`real_spherical_harmonic`] (Condon-Shortley P_l^m and an extra (-1)^m in
/// the real combination; negative m sine, positive m cosine). Equal bit for
/// bit to [`real_spherical_harmonic`] for l <= 3.
pub fn real_spherical_harmonic_extended(
    l: usize,
    m: isize,
    direction: [f64; 3],
) -> Result<f64, RadialError> {
    if l <= 3 {
        return real_spherical_harmonic(l, m, direction);
    }
    if l > MAX_HARMONIC_L || m.unsigned_abs() > l || direction.iter().any(|v| !v.is_finite()) {
        return Err(RadialError::Argument("Y_lm index or direction"));
    }
    let norm = direction[0].hypot(direction[1]).hypot(direction[2]);
    if norm == 0.0 || !norm.is_finite() {
        return Err(RadialError::Argument("zero or unrepresentable direction"));
    }
    let z = (direction[2] / norm).clamp(-1.0, 1.0);
    let s = (direction[0].hypot(direction[1]) / norm).min(1.0);
    let phi = direction[1].atan2(direction[0]);
    let x = m.unsigned_abs() as f64 * phi;
    Ok(harmonic_value(
        l,
        m,
        z,
        s,
        std::hint::black_box(x).sin(),
        std::hint::black_box(x).cos(),
    ))
}

/// Every real harmonic up to `lmax <= 6` into `out[l*l + l + m]`; equal bit
/// for bit to [`real_spherical_harmonic_extended`] (and, for l <= 3, to
/// [`real_spherical_harmonics_upto`]).
pub fn real_spherical_harmonics_extended_upto(
    lmax: usize,
    direction: [f64; 3],
    out: &mut [f64],
) -> Result<(), RadialError> {
    if lmax > MAX_HARMONIC_L || out.len() < (lmax + 1) * (lmax + 1) {
        return Err(RadialError::Argument("Y_lm index or direction"));
    }
    real_spherical_harmonics_upto(lmax.min(3), direction, out)?;
    if lmax <= 3 {
        return Ok(());
    }
    let norm = direction[0].hypot(direction[1]).hypot(direction[2]);
    let z = (direction[2] / norm).clamp(-1.0, 1.0);
    let s = (direction[0].hypot(direction[1]) / norm).min(1.0);
    let phi = direction[1].atan2(direction[0]);
    let mut trig = [(0.0, 0.0); MAX_HARMONIC_L + 1];
    for (a, t) in trig.iter_mut().enumerate().take(lmax + 1).skip(1) {
        let x = a as f64 * phi;
        *t = (std::hint::black_box(x).sin(), std::hint::black_box(x).cos());
    }
    for l in 4..=lmax {
        for m in -(l as isize)..=l as isize {
            let (sa, ca) = trig[m.unsigned_abs()];
            out[(l * l + l).wrapping_add_signed(m)] = harmonic_value(l, m, z, s, sa, ca);
        }
    }
    Ok(())
}

/// Monomial expansion of the regular solid harmonic R_lm(q) = |q|^l Y_lm(q^),
/// as (coefficient, [x, y, z] exponents); index l*l + l + m, l <= 6.
type Monomials = Vec<(f64, [u32; 3])>;
fn solid_harmonic_polynomials() -> &'static [Monomials] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<Monomials>> = OnceLock::new();
    TABLE.get_or_init(|| {
        fn binom(n: u64, k: u64) -> f64 {
            (0..k).fold(1.0, |v, i| v * (n - i) as f64 / (i + 1) as f64)
        }
        fn fact(n: u64) -> f64 {
            (1..=n).fold(1.0, |v, i| v * i as f64)
        }
        type Poly = BTreeMap<[u32; 3], f64>;
        use std::collections::BTreeMap;
        fn mul(a: &Poly, b: &Poly) -> Poly {
            let mut out = Poly::new();
            for (ea, ca) in a {
                for (eb, cb) in b {
                    let e = [ea[0] + eb[0], ea[1] + eb[1], ea[2] + eb[2]];
                    *out.entry(e).or_insert(0.0) += ca * cb;
                }
            }
            out
        }
        let r2: Poly = [([2, 0, 0], 1.0), ([0, 2, 0], 1.0), ([0, 0, 2], 1.0)].into();
        let mut table = Vec::new();
        for l in 0..=MAX_HARMONIC_L as u64 {
            for m in -(l as i64)..=l as i64 {
                let a = m.unsigned_abs();
                // Re or Im of (x + i y)^a.
                let mut s = Poly::new();
                for j in 0..=a {
                    let even = j % 2 == 0;
                    if (m > 0 && !even) || (m < 0 && even) {
                        continue;
                    }
                    let sign = if (if even { j / 2 } else { (j - 1) / 2 }) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    s.insert([(a - j) as u32, j as u32, 0], sign * binom(a, j));
                }
                if m == 0 {
                    s = [([0, 0, 0], 1.0)].into();
                }
                // r^(l-a) d^a P_l(z/r) = sum_k d_k z^(l-2k-a) (r^2)^k.
                let mut zpart = Poly::new();
                let mut r2k: Poly = [([0, 0, 0], 1.0)].into();
                for k in 0..=(l - a) / 2 {
                    let p = l - 2 * k;
                    let d = (if k % 2 == 0 { 1.0 } else { -1.0 })
                        * binom(l, k)
                        * binom(2 * l - 2 * k, l)
                        * fact(p)
                        / fact(p - a)
                        / 2f64.powi(l as i32);
                    for (e, c) in &r2k {
                        *zpart
                            .entry([e[0], e[1], e[2] + (p - a) as u32])
                            .or_insert(0.0) += d * c;
                    }
                    r2k = mul(&r2k, &r2);
                }
                let norm = ((2 * l + 1) as f64 / (4.0 * PI) * fact(l - a) / fact(l + a)).sqrt()
                    * if m == 0 { 1.0 } else { 2f64.sqrt() };
                table.push(
                    mul(&s, &zpart)
                        .into_iter()
                        .filter(|(_, c)| *c != 0.0)
                        .map(|(e, c)| (norm * c, e))
                        .collect(),
                );
            }
        }
        table
    })
}

/// Gradient with respect to q of Y_lm(q / |q|), l <= 6, in Bohr (for q in
/// Bohr^-1): `grad Y = grad R_lm / |q|^l - l R_lm q / |q|^(l+2)` with the
/// regular solid harmonic R_lm (same phase convention). Tangential:
/// `q . grad Y = 0`. Zero or non-finite q is rejected.
pub fn real_spherical_harmonic_gradient(
    l: usize,
    m: isize,
    q: [f64; 3],
) -> Result<[f64; 3], RadialError> {
    if l > MAX_HARMONIC_L || m.unsigned_abs() > l || q.iter().any(|v| !v.is_finite()) {
        return Err(RadialError::Argument("Y_lm index or direction"));
    }
    let norm = q[0].hypot(q[1]).hypot(q[2]);
    if norm == 0.0 || !norm.is_finite() {
        return Err(RadialError::Argument("zero or unrepresentable direction"));
    }
    // Evaluate on the unit vector (scale invariance), then divide by |q|.
    let u = [q[0] / norm, q[1] / norm, q[2] / norm];
    let pow = |x: f64, e: u32| (0..e).fold(1.0, |v, _| v * x);
    let poly = &solid_harmonic_polynomials()[(l * l + l).wrapping_add_signed(m)];
    let mut value = 0.0;
    let mut grad = [0.0; 3];
    for (c, e) in poly {
        let (px, py, pz) = (pow(u[0], e[0]), pow(u[1], e[1]), pow(u[2], e[2]));
        value += c * px * py * pz;
        if e[0] > 0 {
            grad[0] += c * e[0] as f64 * pow(u[0], e[0] - 1) * py * pz;
        }
        if e[1] > 0 {
            grad[1] += c * e[1] as f64 * px * pow(u[1], e[1] - 1) * pz;
        }
        if e[2] > 0 {
            grad[2] += c * e[2] as f64 * px * py * pow(u[2], e[2] - 1);
        }
    }
    let mut out = [0.0; 3];
    for k in 0..3 {
        out[k] = (grad[k] - l as f64 * value * u[k]) / norm;
    }
    Ok(out)
}

/// Augmentation radial transform `4 pi int Q(r) j_L(q r) dr` for L <= 6. The
/// UPF Q_ij^L(r) already carries r^2, so no extra radial weight is applied.
/// `values` may be a prefix of the mesh (zero beyond).
pub fn augmentation_transform(
    mesh: &RadialMesh,
    l: usize,
    values: &[f64],
    q: f64,
) -> Result<f64, RadialError> {
    let n = values.len();
    if l > MAX_HARMONIC_L
        || !q.is_finite()
        || q < 0.0
        || n < 2
        || n > mesh.r.len()
        || values.iter().any(|x| !x.is_finite())
        || !(q * mesh.r[n - 1]).is_finite()
    {
        return Err(RadialError::Argument("augmentation samples, L or q"));
    }
    finite(
        4.0 * PI
            * integrate(n, |i| {
                values[i] * bessel_high(l, q * mesh.r[i]) * mesh.rab[i]
            }),
    )
}

/// `d/dq` of [`augmentation_transform`]: `4 pi int r Q(r) j_L'(q r) dr`.
pub fn augmentation_transform_slope(
    mesh: &RadialMesh,
    l: usize,
    values: &[f64],
    q: f64,
) -> Result<f64, RadialError> {
    let n = values.len();
    if l > MAX_HARMONIC_L
        || !q.is_finite()
        || q < 0.0
        || n < 2
        || n > mesh.r.len()
        || values.iter().any(|x| !x.is_finite())
        || !(q * mesh.r[n - 1]).is_finite()
    {
        return Err(RadialError::Argument("augmentation samples, L or q"));
    }
    finite(
        4.0 * PI
            * integrate(n, |i| {
                let r = mesh.r[i];
                let x = q * r;
                let d = if l == 0 {
                    -bessel_high(1, x)
                } else {
                    (l as f64 * bessel_high(l - 1, x) - (l + 1) as f64 * bessel_high(l + 1, x))
                        / (2 * l + 1) as f64
                };
                r * values[i] * d * mesh.rab[i]
            }),
    )
}
