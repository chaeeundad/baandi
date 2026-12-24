//! Ionic and Kleinman–Bylander terms, and a reusable Bloch Hamiltonian.
use dft_basis::{FftGridSpec, GVector, PlaneWaveBasis};
use dft_geometry::Cell;
use dft_numerics::pool::WorkerPool;
use dft_numerics::pool::analysis::{Piece, Span};
use dft_numerics::switches::{InitProfile, RunCounter as IC};
use dft_numerics::{
    Fft3d, FftPlan3d,
    fused::{FusedOperator, FusedPlan},
    linalg::ComplexMatrix,
};
use dft_solvers::{LinearOperator, SolverError};
use dft_upf::{Pseudopotential, radial::real_spherical_harmonic};
use ndarray::Array3;
use num_complex::Complex64;
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HamiltonianError {
    #[error("incompatible basis, grid, or vector dimensions")]
    Shape,
    #[error("nonfinite input or result")]
    NonFinite,
    #[error("volume must be finite and positive")]
    Volume,
    #[error("D couples different angular momenta")]
    AngularCoupling,
    #[error("Hamiltonian scratch is already borrowed")]
    Busy,
    #[error(transparent)]
    Basis(#[from] dft_basis::BasisError),
    #[error(transparent)]
    Fft(#[from] dft_numerics::FftError),
    #[error(transparent)]
    Radial(#[from] dft_upf::radial::RadialError),
}
fn finite(z: &Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
/// `finite(z) && |z|` and `2 |z|` finite. GK18: components below 2^1020 in
/// magnitude prove it without the two `hypot` calls (|z| < 2^1021 then); the
/// exact test decides everything else, so the outcome is unchanged.
fn norm_doubles_finite(z: &Complex64) -> bool {
    const SAFE: f64 = 1.123_558_209_288_947_4e307; // 2^1020
    (z.re.abs() < SAFE && z.im.abs() < SAFE)
        || (finite(z) && z.norm().is_finite() && (2.0 * z.norm()).is_finite())
}
fn volume(v: f64) -> Result<(), HamiltonianError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(HamiltonianError::Volume)
    }
}
fn phase(g: [f64; 3], position: [f64; 3]) -> Result<Complex64, HamiltonianError> {
    let angle: f64 = g.iter().zip(position).map(|(g, r)| g * r).sum();
    if !angle.is_finite() {
        return Err(HamiltonianError::NonFinite);
    }
    Ok(Complex64::from_polar(1.0, -angle))
}
/// Positions are Cartesian, in Bohr. Multiple entries may use the same potential.
pub struct Species<'a> {
    pub potential: &'a Pseudopotential,
    pub positions_bohr: &'a [[f64; 3]],
}
/// S(G) = sum_I exp(-i G.tau_I).
pub fn structure_factor(
    g: [f64; 3],
    positions_bohr: &[[f64; 3]],
) -> Result<Complex64, HamiltonianError> {
    positions_bohr.iter().map(|&r| phase(g, r)).sum()
}
thread_local! {
    static IONIC_FAST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Override `BAANDI_IONIC_FAST` on the calling thread (tests); `None` restores
/// the environment.
pub fn set_ionic_fast_override(on: Option<bool>) {
    IONIC_FAST_OVERRIDE.with(|o| o.set(on));
}
fn ionic_fast() -> bool {
    IONIC_FAST_OVERRIDE
        .with(|o| o.get())
        .unwrap_or_else(|| dft_numerics::switches::on(dft_numerics::switches::Id::IONIC_FAST))
}

/// Structure factor sum_I exp(-i G.tau_I) from per-ion, per-axis phase tables
/// (INIT-IONIC-FAST, `BAANDI_IONIC_FAST`): with b_k the Cartesian vectors of
/// the unit Miller indices of the list, G = sum_k m_k b_k and
/// exp(-i G.tau) = prod_k exp(-i m_k b_k.tau), two complex products per ion
/// and G instead of one sine/cosine pair. The tables depend only on the full
/// vector list and the positions, so every row block of a partition uses the
/// same tables (same bits for any partition). Rounding class against the
/// direct phase (about 1e-13 relative).
struct PhaseTables {
    unit: [[f64; 3]; 3],
    lo: [i32; 3],
    hi: [i32; 3],
    ions: usize,
    tables: [Vec<Complex64>; 3],
    /// (row -> offset or usize::MAX, row products), filled lazily.
    rows: RefCell<(Vec<usize>, Vec<Complex64>)>,
}
impl PhaseTables {
    /// None when a unit Miller vector is missing from the list or a phase is
    /// not finite (the caller then evaluates the direct phase).
    fn new(vectors: &[GVector], positions: &[[f64; 3]]) -> Option<Self> {
        let mut unit = [None; 3];
        let mut lo = [0i32; 3];
        let mut hi = [0i32; 3];
        for g in vectors {
            for k in 0..3 {
                lo[k] = lo[k].min(g.miller[k]);
                hi[k] = hi[k].max(g.miller[k]);
                let mut e = [0; 3];
                e[k] = 1;
                if g.miller == e {
                    unit[k] = Some(g.cartesian);
                }
            }
        }
        let unit = [unit[0]?, unit[1]?, unit[2]?];
        let ions = positions.len();
        let mut tables: [Vec<Complex64>; 3] = Default::default();
        for k in 0..3 {
            let theta: Vec<f64> = positions
                .iter()
                .map(|r| unit[k].iter().zip(r).map(|(b, x)| b * x).sum())
                .collect();
            if !theta.iter().all(|t: &f64| t.is_finite()) {
                return None;
            }
            let table = &mut tables[k];
            table.reserve((hi[k] - lo[k] + 1) as usize * ions);
            for m in lo[k]..=hi[k] {
                for t in &theta {
                    table.push(Complex64::from_polar(1.0, -f64::from(m) * t));
                }
            }
        }
        let row_count = (hi[0] - lo[0] + 1) as usize * (hi[1] - lo[1] + 1) as usize;
        Some(Self {
            unit,
            lo,
            hi,
            ions,
            tables,
            rows: RefCell::new((vec![usize::MAX; row_count], Vec::new())),
        })
    }
    /// None when G is not the Miller combination of the unit vectors (to
    /// 1e-14 (1 + |G|) per component) or outside the tables.
    #[inline]
    fn structure_factor(&self, g: &GVector) -> Option<Complex64> {
        let m = g.miller;
        let scale = 1e-14 * (1.0 + g.norm_squared.sqrt());
        for c in 0..3 {
            let rebuilt: f64 = (0..3).map(|k| f64::from(m[k]) * self.unit[k][c]).sum();
            // A NaN deviation also falls back.
            let within = (rebuilt - g.cartesian[c]).abs() <= scale;
            if !within {
                return None;
            }
        }
        let n = self.ions;
        if (0..3).any(|k| m[k] < self.lo[k] || m[k] > self.hi[k]) {
            return None;
        }
        // Row products T0[m0] T1[m1], filled on first use; (x y) z is the
        // association of x * y * z, so the cache does not change the bits.
        let len1 = (self.hi[1] - self.lo[1] + 1) as usize;
        let row = (m[0] - self.lo[0]) as usize * len1 + (m[1] - self.lo[1]) as usize;
        let mut cache = self.rows.borrow_mut();
        if cache.0[row] == usize::MAX {
            let at = cache.1.len();
            let r0 = &self.tables[0][(m[0] - self.lo[0]) as usize * n..][..n];
            let r1 = &self.tables[1][(m[1] - self.lo[1]) as usize * n..][..n];
            cache.1.extend(r0.iter().zip(r1).map(|(x, y)| x * y));
            cache.0[row] = at;
        }
        let at = cache.0[row];
        let xy = &cache.1[at..at + n];
        let z = &self.tables[2][(m[2] - self.lo[2]) as usize * n..][..n];
        let mut sum = Complex64::new(0.0, 0.0);
        for (a, b) in xy.iter().zip(z) {
            sum += a * b;
        }
        Some(sum)
    }
}

/// Structure factor of `g` for one species: from the tables when present and
/// applicable, else the direct sum.
#[inline]
fn species_structure_factor(
    tables: Option<&PhaseTables>,
    g: &GVector,
    positions_bohr: &[[f64; 3]],
) -> Result<Complex64, HamiltonianError> {
    match tables.and_then(|t| t.structure_factor(g)) {
        Some(s) => Ok(s),
        None => structure_factor(g.cartesian, positions_bohr),
    }
}

/// Coefficients in the supplied density-sphere order; zero outside that sphere.
/// The caller supplies the density basis belonging to its wavefunction basis/cell.
pub fn ionic_local(
    density: &PlaneWaveBasis,
    volume_bohr3: f64,
    species: &[Species<'_>],
) -> Result<Vec<Complex64>, HamiltonianError> {
    ionic_local_rows(density, volume_bohr3, species, 0..density.vectors().len())
}
/// Entries `rows` of [`ionic_local`] (density-sphere order). Every entry is
/// computed by the same per-G arithmetic as the full call (the form factor is a
/// pure function of |G|^2, the structure factor of G), so concatenating the
/// row ranges of any partition reproduces the full result bit for bit.
pub fn ionic_local_rows(
    density: &PlaneWaveBasis,
    volume_bohr3: f64,
    species: &[Species<'_>],
    rows: std::ops::Range<usize>,
) -> Result<Vec<Complex64>, HamiltonianError> {
    let profile = InitProfile::current();
    let _total = profile.map(|p| p.span(IC::InitIonicCalls, IC::InitIonicNanos));
    volume(volume_bohr3)?;
    let vectors = density.vectors().get(rows).ok_or(HamiltonianError::Shape)?;
    let mut result = vec![Complex64::default(); vectors.len()];
    let fast = ionic_fast();
    for s in species {
        let span = profile.map(|p| p.span(IC::InitPhaseTablesCalls, IC::InitPhaseTablesNanos));
        let tables = if fast {
            PhaseTables::new(density.vectors(), s.positions_bohr)
        } else {
            None
        };
        drop(span);
        let local = s.potential.local_transform(volume_bohr3, None)?;
        // Keep LocalTransform's endpoint and quadrature, but hoist only the
        // G-independent parenthesized expression. In particular, rab must
        // still multiply AFTER j0: reassociation would change the bits.
        let pp = s.potential;
        let n = pp
            .mesh()
            .r()
            .partition_point(|r| *r <= local.effective_r_max());
        let mesh = dft_upf::radial::RadialMesh::new(
            pp.mesh().r()[..n].to_vec(),
            pp.mesh().rab()[..n].to_vec(),
        )?;
        let short: Vec<_> = mesh
            .r()
            .iter()
            .zip(pp.local_hartree())
            .map(|(&r, &v)| r * r * v + pp.z_valence() * r * libm::erf(r))
            .collect();
        let mut integrand = vec![0.0; n];
        // At most one entry per G; reserve up front so misses never allocate.
        let mut cache = std::collections::HashMap::with_capacity(vectors.len());
        let mut last_shell: Option<(u64, f64)> = None;
        for (out, g) in result.iter_mut().zip(vectors) {
            let v = if g.miller == [0; 3] {
                local.alpha_z()?
            } else {
                let key = g.norm_squared.to_bits();
                // Density lists are sorted by |G|^2: the previous shell first
                // (same cached value, no hash; INIT-IONIC-FAST, bit-identical).
                if let Some((_, v)) = last_shell.filter(|(k, _)| *k == key) {
                    v
                } else if let Some(&v) = cache.get(&key) {
                    last_shell = Some((key, v));
                    v
                } else {
                    let q = g.norm_squared.sqrt();
                    if !q.is_finite() || q <= 0.0 || !(q * local.effective_r_max()).is_finite() {
                        return Err(dft_upf::radial::RadialError::Argument(
                            "G must be finite and positive",
                        )
                        .into());
                    }
                    for ((value, &base), &r) in integrand.iter_mut().zip(&short).zip(mesh.r()) {
                        *value = base * dft_upf::radial::spherical_bessel(0, q * r)?;
                    }
                    let v = 4.0 * std::f64::consts::PI / volume_bohr3
                        * (mesh.integrate(&integrand)?
                            - pp.z_valence() * (-q * q / 4.0).exp() / (q * q));
                    if !v.is_finite() {
                        return Err(dft_upf::radial::RadialError::Argument(
                            "unrepresentable result",
                        )
                        .into());
                    }
                    cache.insert(key, v);
                    last_shell = Some((key, v));
                    v
                }
            };
            *out += v * species_structure_factor(tables.as_ref(), g, s.positions_bohr)?;
        }
        if let Some(p) = profile {
            p.count(IC::InitIonicRows, vectors.len());
            p.count(IC::InitIonicShells, cache.len());
            p.count(IC::InitIonicRadialSamples, cache.len() * n);
            p.count(
                IC::InitIonicPhasePairs,
                vectors.len() * s.positions_bohr.len(),
            );
            p.count(IC::InitIonicTableSpecies, usize::from(tables.is_some()));
        }
    }
    if !result.iter().all(finite) {
        return Err(HamiltonianError::NonFinite);
    }
    Ok(result)
}
/// A single atom's projector columns, ordered by radial index then m=-l..l.
/// D is expanded only over channels with equal l and m.
///
// Process totals support the existing M2 profile harness (simulated ranks add
// up). RunConfig retains separate per-run totals for concurrent API runs.
static STATE_COUNTS: [std::sync::atomic::AtomicUsize; 4] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 4];
fn state_count(run: dft_numerics::switches::RunConfig, index: usize, value: usize) {
    use dft_numerics::switches::RunCounter;
    const IDS: [RunCounter; 4] = [
        RunCounter::StatesFullBuilds,
        RunCounter::StatesTableBytes,
        RunCounter::StatesReplicatedBytes,
        RunCounter::StatesRecipeBytes,
    ];
    STATE_COUNTS[index].fetch_add(value, std::sync::atomic::Ordering::Relaxed);
    run.count(IDS[index], value as u64);
}
/// Construction totals; byte counters accumulate over all operator generations,
/// not peak RSS. Full-build count excludes the ordinary eager constructor.
pub fn owned_state_stats() -> [(&'static str, usize); 4] {
    const NAMES: [&str; 4] = [
        "owned.states_full_builds",
        "owned.states_table_bytes",
        "owned.states_replicated_bytes",
        "owned.states_recipe_bytes",
    ];
    std::array::from_fn(|i| {
        (
            NAMES[i],
            STATE_COUNTS[i].load(std::sync::atomic::Ordering::Relaxed),
        )
    })
}

// Setup-only instrumentation. RunConfig is rank-local in real MPI; simulated
// ranks must enter distinct run scopes. No clock/atomic operation in the pair
// loop, and no clock at all unless PHASE_PROFILE is on.
struct PhaseValidation {
    run: dft_numerics::switches::RunConfig,
    timed: bool,
    fast: bool,
    safe_momenta: Option<bool>,
    accepts: u64,
    fallbacks: u64,
    calls: u64,
    pairs: u64,
    nanos: u64,
}
impl PhaseValidation {
    fn new() -> Self {
        let run = dft_numerics::switches::RunConfig::current();
        Self {
            run,
            timed: run.on(dft_numerics::switches::Id::PHASE_PROFILE),
            fast: run.on(dft_numerics::switches::Id::PHASE_VALIDATE),
            safe_momenta: None,
            accepts: 0,
            fallbacks: 0,
            calls: 0,
            pairs: 0,
            nanos: 0,
        }
    }
    fn validate(
        &mut self,
        momenta: &[GVector],
        positions: &[[f64; 3]],
    ) -> Result<(), HamiltonianError> {
        let start = self.timed.then(std::time::Instant::now);
        self.calls += 1;
        let result = self.validate_inner(momenta, positions);
        if let Some(start) = start {
            self.nanos += start.elapsed().as_nanos() as u64;
        }
        result
    }
    fn validate_inner(
        &mut self,
        momenta: &[GVector],
        positions: &[[f64; 3]],
    ) -> Result<(), HamiltonianError> {
        if self.fast {
            // The basis is immutable across species in this constructor. Scan
            // it once; scan each species' positions once. This only proves
            // success, never rejects: the original loop owns every error.
            let safe_g = *self.safe_momenta.get_or_insert_with(|| {
                phase_components_bounded(momenta.iter().flat_map(|g| g.cartesian))
            });
            let safe_r = phase_components_bounded(positions.iter().flatten().copied());
            if safe_g && safe_r {
                self.accepts += 1;
                return Ok(());
            }
            self.fallbacks += 1;
        }
        for (atom, &r) in positions.iter().enumerate() {
            for (row, g) in momenta.iter().enumerate() {
                let argument: f64 = g.cartesian.iter().zip(r).map(|(a, b)| a * b).sum();
                if !argument.is_finite() || r.iter().any(|v| !v.is_finite()) {
                    self.pairs += (atom * momenta.len() + row + 1) as u64;
                    return Err(HamiltonianError::NonFinite);
                }
            }
        }
        self.pairs += (positions.len() * momenta.len()) as u64;
        Ok(())
    }
}
// 2^500 is exactly represented. Each product is <= 2^1000, and
// |a*b + c*d + e*f| <= 3*2^1000 < 2^1002, safely below binary64 overflow,
// including intermediate rounded sums. No phase arithmetic is changed.
fn phase_components_bounded(components: impl Iterator<Item = f64>) -> bool {
    const LIMIT: f64 = f64::from_bits(1523_u64 << 52);
    let mut finite = true;
    let mut max_abs = 0.0_f64;
    for x in components {
        finite &= x.is_finite();
        max_abs = max_abs.max(x.abs());
    }
    finite && max_abs <= LIMIT
}
impl Drop for PhaseValidation {
    fn drop(&mut self) {
        use dft_numerics::switches::RunCounter as C;
        for (id, n) in [
            (C::PhaseValidateConstructors, 1),
            (C::PhaseValidateCalls, self.calls),
            (C::PhaseValidatePairs, self.pairs),
            (C::PhaseValidateFast, self.accepts),
            (C::PhaseValidateFallbacks, self.fallbacks),
            (C::PhaseValidateNanos, self.nanos),
        ] {
            self.run.count(id, n);
        }
    }
}

/// Atom-independent radial/angular factors, shared by atoms of one species.
/// Retaining these costs N_G times species channels, not atom channels.
struct ProjectorRecipeAtom {
    factors: Arc<Vec<Vec<Complex64>>>,
    position: [f64; 3],
}
struct ProjectorRecipe {
    momenta: Vec<GVector>,
    atoms: Vec<ProjectorRecipeAtom>,
    /// GK1B rows-only recipe: the factors hold only these (sorted) basis rows,
    /// in this order; `None` means the factors cover the whole basis.
    local: Option<Vec<usize>>,
}
impl ProjectorRecipe {
    /// Factor slot of basis row `i` (`None`: not held by a rows-only recipe).
    fn slot(&self, i: usize) -> Option<usize> {
        match &self.local {
            None => Some(i),
            Some(local) => local.binary_search(&i).ok(),
        }
    }
    /// Rows of all atoms' columns, column-major; `None` when a rows-only recipe
    /// does not hold one of `indices`. Values equal the full-basis recipe's
    /// bit for bit (same factor, same phase argument, same product).
    fn try_rows(&self, indices: &[usize]) -> Option<Vec<Complex64>> {
        let slots = indices
            .iter()
            .map(|&i| self.slot(i))
            .collect::<Option<Vec<_>>>()?;
        let channels: usize = self.atoms.iter().map(|a| a.factors.len()).sum();
        let mut out = Vec::with_capacity(indices.len() * channels);
        for atom in &self.atoms {
            let phases: Vec<_> = indices
                .iter()
                .map(|&i| {
                    // Bounds and finite phase arguments were checked at construction.
                    phase(self.momenta[i].cartesian, atom.position)
                        .expect("validated projector phase")
                })
                .collect();
            for col in atom.factors.iter() {
                out.extend(slots.iter().zip(&phases).map(|(&s, p)| col[s] * p));
            }
        }
        Some(out)
    }
    fn rows(&self, indices: &[usize]) -> Vec<Complex64> {
        if self.local.is_some() {
            return self
                .try_rows(indices)
                .expect("rows-only projector table: only owned rows are available");
        }
        let channels: usize = self.atoms.iter().map(|a| a.factors.len()).sum();
        let mut out = Vec::with_capacity(indices.len() * channels);
        for atom in &self.atoms {
            let phases: Vec<_> = indices
                .iter()
                .map(|&i| {
                    // Bounds and finite phase arguments were checked at construction.
                    phase(self.momenta[i].cartesian, atom.position)
                        .expect("validated projector phase")
                })
                .collect();
            for col in atom.factors.iter() {
                out.extend(indices.iter().zip(&phases).map(|(&i, p)| col[i] * p));
            }
        }
        out
    }
}
type SpeciesFactors = Arc<Vec<Vec<Complex64>>>;

/// Compact per-species projector factors + atom positions for a fixed set of
/// owned plane-wave rows. Materializing into a `rows x cols` column-major
/// matrix computes `factor[c][r] * exp(-i q_r . tau_I)` — bit-identical to
/// [`NonlocalOperator::projector_rows`] while avoiding `N_atoms` duplication
/// across all k points on a rank.
#[derive(Clone)]
pub struct CompactProjectorRows {
    rows: usize,
    cols: usize,
    owned_momenta: Vec<[f64; 3]>,
    atoms: Vec<(SpeciesFactors, [f64; 3])>,
    distinct_factor_cols: usize,
}

impl CompactProjectorRows {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// True when storing per-species factors is strictly smaller than storing
    /// the expanded per-atom `rows x cols` matrix.
    pub fn is_smaller_than_dense(&self) -> bool {
        self.cols > 0 && self.distinct_factor_cols < self.cols
    }

    /// Resident heap bytes of the compact representation (unique species
    /// factor columns + owned momenta).
    pub fn compact_bytes(&self) -> usize {
        self.distinct_factor_cols * self.rows * size_of::<Complex64>()
            + self.owned_momenta.len() * size_of::<[f64; 3]>()
    }

    /// Materialize the column-major `rows x cols` projector matrix into `dst`
    /// using `phases` as reusable scratch (zero heap allocation after warmup).
    /// Bit-identical to `NonlocalOperator::projector_rows` for the same rows.
    pub fn materialize_into(&self, dst: &mut [Complex64], phases: &mut Vec<Complex64>) {
        debug_assert_eq!(dst.len(), self.rows * self.cols);
        phases.resize(self.rows, Complex64::default());
        let mut offset = 0;
        for (factors, pos) in &self.atoms {
            for (dst_phase, &q) in phases.iter_mut().zip(&self.owned_momenta) {
                *dst_phase = phase(q, *pos).expect("validated projector phase");
            }
            for col in factors.iter() {
                let out = &mut dst[offset..offset + self.rows];
                for ((o, &f), &p) in out.iter_mut().zip(col.iter()).zip(phases.iter()) {
                    *o = f * p;
                }
                offset += self.rows;
            }
        }
    }
}

/// Full storage is shared and materialized at most once, even across atom views.
struct ProjectorTable {
    full: OnceLock<Vec<Complex64>>,
    recipe: Option<ProjectorRecipe>,
    owned_indices: Vec<usize>,
    owned: Vec<Complex64>,
    run: dft_numerics::switches::RunConfig,
}
impl std::ops::Deref for ProjectorTable {
    type Target = [Complex64];
    fn deref(&self) -> &Self::Target {
        self.full.get_or_init(|| {
            let recipe = self
                .recipe
                .as_ref()
                .expect("eager projector table initialized");
            let full = recipe.rows(&(0..recipe.momenta.len()).collect::<Vec<_>>());
            state_count(self.run, 0, 1);
            state_count(self.run, 1, full.len() * size_of::<Complex64>());
            full
        })
    }
}

/// INIT-PACKED: the columns of all atoms of one operator live in a single
/// column-major table (`rows` x total channels, channels in atom order), the
/// matrix the P48C block path multiplies. An atom holds a shared handle to
/// that table and its channel range, so the block path reads the table itself
/// instead of a second packed copy (same values, same bits).
#[derive(Clone)]
pub struct AtomProjectors {
    table: Arc<ProjectorTable>,
    rows: usize,
    start: usize,
    count: usize,
    coupling: Vec<f64>,
}
impl AtomProjectors {
    /// Number of channels, without materializing columns.
    pub fn channel_count(&self) -> usize {
        self.count
    }
    /// This atom's projector columns (each `rows` long, the basis length).
    pub fn columns(&self) -> ProjectorColumns<'_> {
        ProjectorColumns {
            data: &self.table[self.start * self.rows..(self.start + self.count) * self.rows],
            rows: self.rows,
            count: self.count,
        }
    }
    pub fn coupling_hartree(&self) -> &[f64] {
        &self.coupling
    }
}
/// Borrowed view of one atom's projector columns (contiguous, column-major).
#[derive(Clone, Copy)]
pub struct ProjectorColumns<'a> {
    data: &'a [Complex64],
    rows: usize,
    count: usize,
}
impl<'a> ProjectorColumns<'a> {
    /// Number of channels.
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Channel `j` (panics when out of range, as slice indexing).
    pub fn column(&self, j: usize) -> &'a [Complex64] {
        assert!(j < self.count, "projector channel out of range");
        &self.data[j * self.rows..(j + 1) * self.rows]
    }
    pub fn iter(&self) -> ProjectorColumnIter<'a> {
        ProjectorColumnIter {
            data: self.data,
            rows: self.rows,
            next: 0,
            end: self.count,
        }
    }
}
impl std::ops::Index<usize> for ProjectorColumns<'_> {
    type Output = [Complex64];
    fn index(&self, j: usize) -> &[Complex64] {
        self.column(j)
    }
}
impl<'a> IntoIterator for ProjectorColumns<'a> {
    type Item = &'a [Complex64];
    type IntoIter = ProjectorColumnIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a> IntoIterator for &ProjectorColumns<'a> {
    type Item = &'a [Complex64];
    type IntoIter = ProjectorColumnIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
/// Iterator over the columns of `ProjectorColumns`.
#[derive(Clone)]
pub struct ProjectorColumnIter<'a> {
    data: &'a [Complex64],
    rows: usize,
    next: usize,
    end: usize,
}
impl<'a> Iterator for ProjectorColumnIter<'a> {
    type Item = &'a [Complex64];
    fn next(&mut self) -> Option<&'a [Complex64]> {
        (self.next < self.end).then(|| {
            self.next += 1;
            &self.data[(self.next - 1) * self.rows..self.next * self.rows]
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.end - self.next, Some(self.end - self.next))
    }
}
impl ExactSizeIterator for ProjectorColumnIter<'_> {}
impl DoubleEndedIterator for ProjectorColumnIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        (self.next < self.end).then(|| {
            self.end -= 1;
            &self.data[self.end * self.rows..(self.end + 1) * self.rows]
        })
    }
}
/// Band vectors sharing one pass over a projector column in `expectation_values`.
const EXPECTATION_BLOCK: usize = 4;
/// P48C (`BAANDI_NONLOCAL_BLOCK=on`): fixed column panel of the block
/// nonlocal. A band block of width m is applied in ceil(m / 32) panels of at
/// most 32 bands (the last one narrower); each panel is two GEMMs whose shapes
/// depend only on the basis size, the projector count and the panel width.
/// A data-layout constant like the 256-row GEMM panel: it never depends on a
/// material, a thread budget or a run, so the bits of a band depend only on
/// the band block, not on how panels are distributed over workers.
const NONLOCAL_BAND_PANEL: usize = 32;
/// P48C shape gate of `BAANDI_NONLOCAL_BLOCK=auto` (the default): the block
/// path is used when the packed projector matrix of one k point,
/// n_pw x n_projectors x 16 bytes, is at least a quarter of a fixed 1 MiB L2
/// (256 KiB). Below it the fixed GEMM call and packing cost outweighs the
/// BLAS-1 per-band loops (dev08 2026-11-13: tiny cells lost 1 to 1.5 % at
/// T=8). A data-size rule with a fixed hardware-shape constant, the same style
/// as P48D's `ORTHO_PANEL_DOUBLES` (1 MiB is the smallest per-core L2 of the
/// measurement hosts); it never depends on a material, a thread budget or the
/// host, so the path choice (and every rounded bit) is the same everywhere.
pub const NONLOCAL_BLOCK_GATE_BYTES: usize = (1 << 20) / 4;

/// P48C auto-gate decision from shapes only: `true` when the packed projector
/// matrix of `basis_len` plane waves by `projectors` channels reaches
/// `NONLOCAL_BLOCK_GATE_BYTES`.
pub fn nonlocal_block_gate(basis_len: usize, projectors: usize) -> bool {
    basis_len
        .saturating_mul(projectors)
        .saturating_mul(size_of::<Complex64>())
        >= NONLOCAL_BLOCK_GATE_BYTES
}

/// O(N_G * N_projectors) storage, never an N_G by N_G matrix.
/// INIT-PACKED: one column-major table B (`rows` x p, channels in atom order,
/// each atom's channels as in `AtomProjectors::columns`), shared by the
/// per-band path (column views) and the P48C block path (the whole matrix).
pub struct NonlocalOperator {
    basis: Vec<GVector>,
    table: Arc<ProjectorTable>,
    rows: usize,
    atoms: Vec<AtomProjectors>,
    max_channels: usize,
    /// P48C block path enabled (it reads `table` directly).
    block: bool,
}
impl NonlocalOperator {
    /// Shared tail of the constructors. `table` holds the columns of every
    /// atom in order (`rows` per column); `atoms` gives each atom's channel
    /// count and coupling. The block path is chosen by the
    /// `BAANDI_NONLOCAL_BLOCK` mode.
    fn assemble(
        basis: Vec<GVector>,
        table: Vec<Complex64>,
        rows: usize,
        atoms: Vec<(usize, Vec<f64>)>,
        max_channels: usize,
    ) -> Self {
        let run = dft_numerics::switches::RunConfig::current();
        let bytes = table.len() * size_of::<Complex64>();
        state_count(run, 1, bytes);
        state_count(run, 2, bytes);
        let table = Arc::new(ProjectorTable {
            full: OnceLock::from(table),
            recipe: None,
            owned_indices: Vec::new(),
            owned: Vec::new(),
            run: dft_numerics::switches::RunConfig::current(),
        });
        let mut start = 0;
        let atoms = atoms
            .into_iter()
            .map(|(count, coupling)| {
                let atom = AtomProjectors {
                    table: table.clone(),
                    rows,
                    start,
                    count,
                    coupling,
                };
                start += count;
                atom
            })
            .collect();
        assert_eq!(start * rows, table.len(), "projector table shape");
        let mut op = Self {
            basis,
            table,
            rows,
            atoms,
            max_channels,
            block: false,
        };
        op.set_block_mode(dft_numerics::switches::choice(
            dft_numerics::switches::Id::NONLOCAL_BLOCK,
        ));
        op
    }
    /// Operator from explicit per-atom columns (each column `rows` long) and
    /// row-major couplings, packed into the shared table in atom order. Test
    /// fixtures and synthetic operators; the physical constructors fill the
    /// table directly.
    pub fn from_columns(
        basis: Vec<GVector>,
        atoms: Vec<(Vec<Vec<Complex64>>, Vec<f64>)>,
        max_channels: usize,
    ) -> Self {
        let rows = atoms
            .iter()
            .flat_map(|(columns, _)| columns.first())
            .map(Vec::len)
            .next()
            .unwrap_or(basis.len());
        let mut table = Vec::new();
        let mut meta = Vec::with_capacity(atoms.len());
        for (columns, coupling) in atoms {
            for col in &columns {
                assert_eq!(col.len(), rows, "projector columns must share one length");
                table.extend_from_slice(col);
            }
            meta.push((columns.len(), coupling));
        }
        Self::assemble(basis, table, rows, meta, max_channels)
    }
    /// Total projector channels (columns of the packed matrix).
    pub fn projector_count(&self) -> usize {
        self.atoms.iter().map(|a| a.count).sum()
    }
    /// Apply a `BAANDI_NONLOCAL_BLOCK` mode: `on` always uses the block path,
    /// `off` never, `auto` (any other value) uses it when
    /// `nonlocal_block_gate(n_pw, n_projectors)` holds. Depends on shapes only.
    pub fn set_block_mode(&mut self, mode: &str) {
        let on = match mode {
            "on" => true,
            "off" => false,
            _ => nonlocal_block_gate(self.basis.len(), self.projector_count()),
        };
        self.set_block(on);
    }
    /// Enable or disable the P48C block path. INIT-PACKED: the block path
    /// reads the shared projector table, so this only sets the flag (no copy).
    /// Test and experiment hook; the engine uses the `BAANDI_NONLOCAL_BLOCK`
    /// mode read at construction.
    pub fn set_block(&mut self, on: bool) {
        self.block = on;
    }
    /// Whether band blocks of width >= 2 use the P48C two-GEMM path.
    pub fn block_enabled(&self) -> bool {
        self.block
    }
    /// Bytes of the projector matrix the block path multiplies (zero when the
    /// block path is off). Since INIT-PACKED this is the shared table itself,
    /// not an additional copy.
    pub fn block_bytes(&self) -> usize {
        if self.block {
            self.rows * self.projector_count() * size_of::<Complex64>()
        } else {
            0
        }
    }
    /// Per-worker scratch of one band panel: projections and weights
    /// (p x 32 each) and the image (n x 32); zero when the block path is off.
    fn block_scratch_len(&self) -> usize {
        if self.block {
            (2 * self.projector_count() + self.basis.len()) * NONLOCAL_BAND_PANEL
        } else {
            0
        }
    }
    /// Y += B D B^H X for one panel of `w` <= 32 bands: `x` and `y` are the
    /// contiguous n x w column-major panels. Pk = B^H X and the image B W are
    /// single sequential GEMMs of fixed shape; W = D Pk uses each atom's
    /// coupling block with the per-band order of `add` (sum over j ascending).
    /// Rounding class against `add` (different summation order).
    fn add_block_panel(
        &self,
        x: &[Complex64],
        y: &mut [Complex64],
        w: usize,
        scratch: &mut [Complex64],
    ) -> Result<(), HamiltonianError> {
        if !self.block {
            return Err(HamiltonianError::Shape);
        }
        let n = self.basis.len();
        let p = self.projector_count();
        if self.rows != n || self.table.len() != n * p {
            return Err(HamiltonianError::Shape);
        }
        if x.len() != n * w || y.len() != n * w || w > NONLOCAL_BAND_PANEL {
            return Err(HamiltonianError::Shape);
        }
        if p == 0 {
            return Ok(());
        }
        let (projections, rest) = scratch.split_at_mut(p * NONLOCAL_BAND_PANEL);
        let (weights, image) = rest.split_at_mut(p * NONLOCAL_BAND_PANEL);
        let (projections, weights, image) = (
            &mut projections[..p * w],
            &mut weights[..p * w],
            &mut image[..n * w],
        );
        dft_numerics::linalg::complex_gemm_slices_into(&self.table, n, p, true, x, w, projections)
            .map_err(|_| HamiltonianError::Shape)?;
        for band in 0..w {
            let pk = &projections[band * p..(band + 1) * p];
            let wk = &mut weights[band * p..(band + 1) * p];
            let mut start = 0;
            for atom in &self.atoms {
                let nc = atom.count;
                for i in 0..nc {
                    wk[start + i] = (0..nc)
                        .map(|j| atom.coupling[i * nc + j] * pk[start + j])
                        .sum();
                }
                start += nc;
            }
        }
        dft_numerics::linalg::complex_gemm_slices_into(&self.table, n, p, false, weights, w, image)
            .map_err(|_| HamiltonianError::Shape)?;
        for (out, v) in y.iter_mut().zip(image.iter()) {
            *out += v;
        }
        Ok(())
    }
    /// Build projectors at q=k+G from the basis momenta, including exp(-i q.tau).
    /// Gamma uses exactly the same radial/angular and structure-factor path.
    pub fn new(
        basis: &PlaneWaveBasis,
        volume_bohr3: f64,
        species: &[Species<'_>],
    ) -> Result<Self, HamiltonianError> {
        let profile = InitProfile::current();
        let _total = profile.map(|p| p.span(IC::InitProjectorsCalls, IC::InitProjectorsNanos));
        volume(volume_bohr3)?;
        let mut atoms = Vec::new();
        let mut max_channels = 0;
        // Exact capacity: no reallocation while the table is filled.
        let channels_total: usize = species
            .iter()
            .map(|s| {
                s.positions_bohr.len()
                    * s.potential
                        .projectors()
                        .iter()
                        .map(|p| 2 * p.l() + 1)
                        .sum::<usize>()
            })
            .sum();
        let mut packed = Vec::with_capacity(channels_total * basis.momenta().len());
        for s in species {
            let pp = s.potential;
            let np = pp.projectors().len();
            for i in 0..np {
                for j in 0..np {
                    if pp.projectors()[i].l() != pp.projectors()[j].l()
                        && pp.dij_hartree()[i * np + j] != 0.0
                    {
                        return Err(HamiltonianError::AngularCoupling);
                    }
                }
            }
            let channels: Vec<_> = pp
                .projectors()
                .iter()
                .enumerate()
                .flat_map(|(i, p)| {
                    let l = p.l() as isize;
                    (-l..=l).map(move |m| (i, p.l(), m))
                })
                .collect();
            let nc = channels.len();
            max_channels = max_channels.max(nc);
            let factor_span = profile.map(|p| p.span(IC::InitFactorsCalls, IC::InitFactorsNanos));
            let mut table = vec![vec![Complex64::default(); basis.momenta().len()]; nc];
            // Exact squared-momentum keys only; no shell rounding or interpolation.
            // Flat preallocated storage avoids allocation on cache misses, including
            // generic k where nearly every momentum can have a different norm.
            let ng = basis.momenta().len();
            let mut radial_cache = std::collections::HashMap::with_capacity(ng);
            let mut radial_values = vec![0.0; ng * np];
            for (ig, g) in basis.momenta().iter().enumerate() {
                let next = radial_cache.len();
                let slot = match radial_cache.entry(g.norm_squared.to_bits()) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        for i in 0..np {
                            radial_values[next * np + i] =
                                pp.projector_transform(i, g.norm_squared.sqrt())?;
                        }
                        entry.insert(next);
                        next
                    }
                };
                let radial = &radial_values[slot * np..(slot + 1) * np];
                // Direction at zero is arbitrary: all l>0 radial transforms vanish.
                let direction = if g.norm_squared == 0.0 {
                    [0.0, 0.0, 1.0]
                } else {
                    g.cartesian
                };
                for (c, &(i, l, m)) in channels.iter().enumerate() {
                    table[c][ig] = Complex64::new(0.0, -1.0).powu(l as u32)
                        * real_spherical_harmonic(l, m, direction)?
                        * radial[i]
                        / volume_bohr3.sqrt();
                }
            }
            drop(factor_span);
            if let Some(p) = profile {
                p.count(IC::InitFactorRows, ng);
                p.count(IC::InitFactorShells, radial_cache.len());
                p.count(IC::InitRadialTransforms, radial_cache.len() * np);
                p.count(
                    IC::InitRadialSamples,
                    radial_cache.len()
                        * pp.projectors()
                            .iter()
                            .map(|v| v.cutoff_index())
                            .sum::<usize>(),
                );
                p.count(IC::InitHarmonics, ng * nc);
                p.count(IC::InitFactorBytes, ng * nc * size_of::<Complex64>());
            }
            let _assembly = profile.map(|p| {
                p.span(
                    IC::InitProjectorAssemblyCalls,
                    IC::InitProjectorAssemblyNanos,
                )
            });
            let mut coupling = vec![0.0; nc * nc];
            for (a, &(i, l, m)) in channels.iter().enumerate() {
                for (b, &(j, ll, mm)) in channels.iter().enumerate() {
                    if l == ll && m == mm {
                        coupling[a * nc + b] = pp.dij_hartree()[i * np + j];
                    }
                }
            }
            for &r in s.positions_bohr {
                let phases = basis
                    .momenta()
                    .iter()
                    .map(|g| phase(g.cartesian, r))
                    .collect::<Result<Vec<_>, _>>()?;
                // INIT-PACKED: the atom's columns go straight into the shared
                // table (the same products p * phase as the former columns).
                let first = packed.len();
                for col in &table {
                    packed.extend(col.iter().zip(&phases).map(|(p, phase)| p * phase));
                }
                if !packed[first..].iter().all(finite) {
                    return Err(HamiltonianError::NonFinite);
                }
                atoms.push((nc, coupling.clone()));
            }
        }
        if let Some(p) = profile {
            p.count(
                IC::InitProjectorBytes,
                packed.len() * size_of::<Complex64>(),
            );
            p.count(
                IC::InitProjectorPhasePairs,
                basis.momenta().len()
                    * species
                        .iter()
                        .map(|s| s.positions_bohr.len())
                        .sum::<usize>(),
            );
        }
        Ok(Self::assemble(
            basis.momenta().to_vec(),
            packed,
            basis.momenta().len(),
            atoms,
            max_channels,
        ))
    }
    /// Whether this operator was constructed with owned rows.
    pub fn has_owned_rows(&self) -> bool {
        self.table.recipe.is_some()
    }
    /// Retained complex table bytes, excluding the reconstruction factors.
    pub fn table_bytes(&self) -> usize {
        (self.table.owned.len() + self.table.full.get().map_or(0, Vec::len))
            * size_of::<Complex64>()
    }
    /// Full columns have been materialized (diagnostic, does not trigger a build).
    pub fn full_table_built(&self) -> bool {
        self.table.full.get().is_some()
    }
    /// Owned representative value; no access to the lazy full storage.
    pub fn owned_value(&self, column: usize, row: usize) -> Option<Complex64> {
        let local = self.table.owned_indices.binary_search(&row).ok()?;
        self.table
            .owned
            .get(column * self.table.owned_indices.len() + local)
            .copied()
    }
    /// Compact per-species projector factors for `indices` when this operator
    /// was constructed with a rows-only recipe matching `indices`. Returns
    /// `None` otherwise so callers can fall back to `projector_rows`.
    pub fn compact_projector_rows(&self, indices: &[usize]) -> Option<CompactProjectorRows> {
        let recipe = self.table.recipe.as_ref()?;
        if recipe.local.as_deref() != Some(indices) {
            return None;
        }
        let owned_momenta: Vec<[f64; 3]> = indices
            .iter()
            .map(|&i| recipe.momenta[i].cartesian)
            .collect();
        let mut atoms = Vec::with_capacity(recipe.atoms.len());
        let mut seen: Vec<*const Vec<Vec<Complex64>>> = Vec::new();
        let mut distinct_factor_cols = 0usize;
        let mut cols = 0usize;
        for atom in &recipe.atoms {
            let ptr = Arc::as_ptr(&atom.factors);
            if !seen.contains(&ptr) {
                seen.push(ptr);
                distinct_factor_cols += atom.factors.len();
            }
            cols += atom.factors.len();
            atoms.push((Arc::clone(&atom.factors), atom.position));
        }
        Some(CompactProjectorRows {
            rows: indices.len(),
            cols,
            owned_momenta,
            atoms,
            distinct_factor_cols,
        })
    }

    /// Reconstruct a temporary row tile, column-major. Used only at atomic start.
    pub fn projector_rows(&self, indices: &[usize]) -> Result<Vec<Complex64>, HamiltonianError> {
        if indices.iter().any(|&i| i >= self.rows) {
            return Err(HamiltonianError::Shape);
        }
        Ok(if let Some(recipe) = &self.table.recipe {
            if recipe.local.is_some() {
                // GK18: the owned rows were formed at construction by the same
                // `try_rows(owned_indices)`; asking for exactly those rows (the
                // k start's operator) returns that tile instead of forming the
                // phases and products again.
                if indices == self.table.owned_indices.as_slice() {
                    self.table.owned.clone()
                } else {
                    recipe.try_rows(indices).ok_or(HamiltonianError::Shape)?
                }
            } else {
                recipe.rows(indices)
            }
        } else {
            let mut out = Vec::with_capacity(indices.len() * self.projector_count());
            for col in self.table.chunks_exact(self.rows) {
                out.extend(indices.iter().map(|&i| col[i]));
            }
            out
        })
    }
    /// Apply atom-local D to projector overlaps without reading any column.
    pub fn couple_projections(
        &self,
        x: &[Complex64],
        y: &mut [Complex64],
    ) -> Result<(), HamiltonianError> {
        let p = self.projector_count();
        if x.len() != y.len() || (p == 0 && !x.is_empty()) || (p != 0 && !x.len().is_multiple_of(p))
        {
            return Err(HamiltonianError::Shape);
        }
        if p == 0 {
            return Ok(());
        }
        for (x, y) in x.chunks_exact(p).zip(y.chunks_exact_mut(p)) {
            for atom in &self.atoms {
                for i in 0..atom.count {
                    y[atom.start + i] = (0..atom.count)
                        .map(|j| atom.coupling[i * atom.count + j] * x[atom.start + j])
                        .sum();
                }
            }
        }
        Ok(())
    }
    pub fn atoms(&self) -> &[AtomProjectors] {
        &self.atoms
    }
    fn add(&self, x: &[Complex64], y: &mut [Complex64], scratch: &mut [Complex64]) {
        let (projections, weights) = scratch.split_at_mut(self.max_channels);
        for atom in &self.atoms {
            let nc = atom.count;
            if nc == 0 {
                continue;
            }
            for (p, col) in projections.iter_mut().zip(atom.columns()) {
                *p = col.iter().zip(x).map(|(b, c)| b.conj() * c).sum();
            }
            for (i, weight) in weights[..nc].iter_mut().enumerate() {
                *weight = (0..nc)
                    .map(|j| atom.coupling[i * nc + j] * projections[j])
                    .sum();
            }
            // Original loop structure (one pass over y per projector channel).
            // A 256-element blocked traversal (P10I) was measured 2.9x slower in
            // this function on dev08 (0.929 s versus 0.323 s, MKL T=1 si8).
            for (col, &weight) in atom.columns().iter().zip(&weights[..nc]) {
                for (out, b) in y.iter_mut().zip(col) {
                    *out += b * weight;
                }
            }
        }
    }
    /// Re <x|V_nl|x> for every vector of `bands`, from the projections alone (no
    /// back-application, no output vector). Up to `EXPECTATION_BLOCK` vectors share
    /// each pass over a projector column, and each vector keeps its own two
    /// accumulators per column, so a value never depends on how the bands are
    /// grouped or on the thread count. Rounding differs from `apply` followed by a
    /// dot product (different summation order); the difference is a few ulp.
    pub fn expectation_values(
        &self,
        bands: &[&[Complex64]],
        out: &mut [f64],
    ) -> Result<(), HamiltonianError> {
        if bands.len() != out.len() || bands.iter().any(|x| x.len() != self.basis.len()) {
            return Err(HamiltonianError::Shape);
        }
        let mut done = 0;
        while done < bands.len() {
            let take = (bands.len() - done).min(EXPECTATION_BLOCK);
            let (group, result) = (&bands[done..done + take], &mut out[done..done + take]);
            match take {
                4 => self.expectation_block::<4>(group, result),
                3 => self.expectation_block::<3>(group, result),
                2 => self.expectation_block::<2>(group, result),
                _ => self.expectation_block::<1>(group, result),
            }
            done += take;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(HamiltonianError::NonFinite);
        }
        Ok(())
    }
    fn expectation_block<const B: usize>(&self, bands: &[&[Complex64]], out: &mut [f64]) {
        let mut energy = [0.0_f64; B];
        let mut projections = vec![[Complex64::default(); B]; self.max_channels];
        for atom in &self.atoms {
            let nc = atom.count;
            for (p, col) in projections.iter_mut().zip(atom.columns()) {
                let mut re = [0.0_f64; B];
                let mut im = [0.0_f64; B];
                let n = col.len();
                let xs: [&[Complex64]; B] = std::array::from_fn(|k| &bands[k][..n]);
                for (g, b) in col.iter().enumerate() {
                    for k in 0..B {
                        let c = xs[k][g];
                        re[k] += b.re * c.re + b.im * c.im;
                        im[k] += b.re * c.im - b.im * c.re;
                    }
                }
                for k in 0..B {
                    p[k] = Complex64::new(re[k], im[k]);
                }
            }
            // E_k += Re sum_ij conj(p_i) D_ij p_j (D is real).
            for i in 0..nc {
                for j in 0..nc {
                    let d = atom.coupling[i * nc + j];
                    if d == 0.0 {
                        continue;
                    }
                    for k in 0..B {
                        energy[k] += d * (projections[i][k].conj() * projections[j][k]).re;
                    }
                }
            }
        }
        out.copy_from_slice(&energy);
    }
    /// Projection storage required by `apply_into`.
    pub fn scratch_len(&self) -> usize {
        2 * self.max_channels
    }
    /// Caller-owned projection scratch; no allocation per orbital.
    pub fn apply_into(
        &self,
        x: &[Complex64],
        y: &mut [Complex64],
        scratch: &mut [Complex64],
    ) -> Result<(), HamiltonianError> {
        if x.len() != self.basis.len() || y.len() != x.len() || scratch.len() != self.scratch_len()
        {
            return Err(HamiltonianError::Shape);
        }
        if !x.iter().all(finite) {
            return Err(HamiltonianError::NonFinite);
        }
        y.fill(Complex64::default());
        self.add(x, y, scratch);
        if !y.iter().all(finite) {
            return Err(HamiltonianError::NonFinite);
        }
        Ok(())
    }
    pub fn apply(&self, x: &[Complex64], y: &mut [Complex64]) -> Result<(), HamiltonianError> {
        if x.len() != self.basis.len() || y.len() != x.len() {
            return Err(HamiltonianError::Shape);
        }
        if !x.iter().all(finite) {
            return Err(HamiltonianError::NonFinite);
        }
        y.fill(Complex64::default());
        self.add(x, y, &mut vec![Complex64::default(); 2 * self.max_channels]);
        if !y.iter().all(finite) {
            return Err(HamiltonianError::NonFinite);
        }
        Ok(())
    }
}

/// Filter represented Fourier coefficients to the density sphere, then invert.
/// Already aliased samples cannot be recovered by filtering.
pub fn truncate_to_density_sphere(
    values: &Array3<f64>,
    density: &PlaneWaveBasis,
) -> Result<Array3<f64>, HamiltonianError> {
    let dims = [values.shape()[0], values.shape()[1], values.shape()[2]];
    let grid = FftGridSpec::new(density, density, Some(dims))?;
    if !values.iter().all(|x| x.is_finite()) {
        return Err(HamiltonianError::NonFinite);
    }
    let mut fft = FftPlan3d::new(dims)?;
    let mut real = Array3::from_shape_fn(dims, |idx| Complex64::new(values[idx], 0.0));
    let mut reciprocal = Array3::zeros(dims);
    fft.to_reciprocal(&real, &mut reciprocal)?;
    for (z, index) in reciprocal.iter_mut().zip(grid.fft_to_g()) {
        if index.is_none() {
            *z = Complex64::default();
        }
    }
    fft.to_real(&reciprocal, &mut real)?;
    Ok(real.mapv(|z| z.re))
}
struct Worker {
    scratch: std::sync::Mutex<Scratch>,
}
struct Scratch {
    fft: FusedPlan,
    projections: Vec<Complex64>,
    /// P48C band-panel scratch (empty when the block path is off).
    block: Vec<Complex64>,
}
/// Immutable physical data with interior scratch reuse; intentionally not Sync.
/// Local grid values are in Ha and must use the internally derived grid dimensions.
pub struct Hamiltonian {
    identity: Arc<()>,
    data: HamiltonianData,
    scratch: RefCell<Vec<Worker>>,
    atomic_weights: RefCell<Option<ComplexMatrix>>,
    pool: Arc<WorkerPool>,
}
struct HamiltonianData {
    grid: FftGridSpec,
    kinetic: Vec<f64>,
    potential: Array3<f64>,
    nonlocal: NonlocalOperator,
}
impl Hamiltonian {
    /// Bloch Hamiltonian for the supplied basis: |k+G|^2/2 + V_local + V_NL(k).
    /// FFTs act on the periodic part; local samples are on the common density grid.
    pub fn new(
        cell: &Cell,
        basis: &PlaneWaveBasis,
        potential: Array3<f64>,
        nonlocal: NonlocalOperator,
    ) -> Result<Self, HamiltonianError> {
        if basis.momenta() != nonlocal.basis {
            return Err(HamiltonianError::Shape);
        }
        let dims = [
            potential.shape()[0],
            potential.shape()[1],
            potential.shape()[2],
        ];
        let grid = FftGridSpec::new(basis, &basis.density_basis(cell)?, Some(dims))?;
        Self::new_with_grid(basis, grid, potential, nonlocal)
    }
    /// As `new` with the FFT grid of `basis` built by the caller as
    /// `FftGridSpec::new(basis, density, Some(dims))` for a density sphere
    /// equal to `basis.density_basis(cell)` (INIT-REUSE: the engine's k grid),
    /// so the sphere is not built again. Checked in O(N_G): the grid has the
    /// potential's dimensions and maps every basis vector to the FFT index
    /// `FftGridSpec::map_miller` gives it (otherwise `Shape`).
    pub fn new_with_grid(
        basis: &PlaneWaveBasis,
        grid: FftGridSpec,
        potential: Array3<f64>,
        nonlocal: NonlocalOperator,
    ) -> Result<Self, HamiltonianError> {
        if basis.momenta() != nonlocal.basis {
            return Err(HamiltonianError::Shape);
        }
        let dims = [
            potential.shape()[0],
            potential.shape()[1],
            potential.shape()[2],
        ];
        if grid.dims() != dims
            || grid.g_to_fft().len() != basis.vectors().len()
            || basis
                .vectors()
                .iter()
                .zip(grid.g_to_fft())
                .any(|(g, &at)| FftGridSpec::map_miller(g.miller, dims).ok() != Some(at))
        {
            return Err(HamiltonianError::Shape);
        }
        if !potential.iter().all(|x| x.is_finite()) {
            return Err(HamiltonianError::NonFinite);
        }
        let scratch = RefCell::new(vec![Worker {
            scratch: std::sync::Mutex::new(Scratch {
                fft: FusedPlan::new(dims, grid.g_to_fft())?,
                projections: vec![Complex64::default(); 2 * nonlocal.max_channels],
                block: vec![Complex64::default(); nonlocal.block_scratch_len()],
            }),
        }]);
        Ok(Self {
            identity: Arc::new(()),
            data: HamiltonianData {
                grid,
                kinetic: basis
                    .momenta()
                    .iter()
                    .map(|g| 0.5 * g.norm_squared)
                    .collect(),
                potential: if potential.is_standard_layout() {
                    potential
                } else {
                    potential.as_standard_layout().into_owned()
                },
                nonlocal,
            },
            scratch,
            atomic_weights: RefCell::new(None),
            pool: WorkerPool::new(1).map_err(|_| HamiltonianError::Busy)?,
        })
    }
    /// Set the intra-k budget once during construction. Zero means one.
    /// Numerical buffers and persistent workers are reused.
    pub fn with_band_threads(self, threads: usize) -> Result<Self, HamiltonianError> {
        let pool = WorkerPool::new(threads).map_err(|_| HamiltonianError::Busy)?;
        self.with_band_pool(threads, pool)
    }
    /// Share the SCF executor; the band budget limits tasks, not pool size.
    pub fn with_band_pool(
        mut self,
        threads: usize,
        executor: Arc<WorkerPool>,
    ) -> Result<Self, HamiltonianError> {
        self.pool = executor;
        let dims = self.data.grid.dims();
        let pool = self.scratch.get_mut();
        for _ in pool.len()..threads.max(1) {
            pool.push(Worker {
                scratch: std::sync::Mutex::new(Scratch {
                    fft: FusedPlan::new(dims, self.data.grid.g_to_fft())?,
                    projections: vec![Complex64::default(); 2 * self.data.nonlocal.max_channels],
                    block: vec![Complex64::default(); self.data.nonlocal.block_scratch_len()],
                }),
            });
        }
        pool.truncate(threads.max(1));
        Ok(self)
    }
    /// Replace only the effective local samples, retaining FFT and projector plans.
    /// Invalid input leaves the previous potential intact.
    pub fn set_local_potential(&mut self, potential: Array3<f64>) -> Result<(), HamiltonianError> {
        if potential.shape() != self.data.potential.shape() {
            return Err(HamiltonianError::Shape);
        }
        if !potential.iter().all(|v| v.is_finite()) {
            return Err(HamiltonianError::NonFinite);
        }
        self.data.potential = if potential.is_standard_layout() {
            potential
        } else {
            potential.as_standard_layout().into_owned()
        };
        Ok(())
    }
    /// Copy local samples into retained storage, without replacing its allocation.
    pub fn copy_local_potential(
        &mut self,
        potential: &Array3<f64>,
    ) -> Result<(), HamiltonianError> {
        if potential.shape() != self.data.potential.shape() {
            return Err(HamiltonianError::Shape);
        }
        if potential.iter().any(|v| !v.is_finite()) {
            return Err(HamiltonianError::NonFinite);
        }
        self.data.potential.assign(potential);
        Ok(())
    }
    /// Stable identity of the immutable cell/basis/kinetic/projector data.
    /// Potential updates preserve it; constructing another operator creates a
    /// distinct token. Retaining the token prevents address-reuse ambiguity.
    pub fn operator_identity(&self) -> Arc<()> {
        self.identity.clone()
    }
    /// Read-only basis identity for isolated operator adapters.
    pub fn basis_momenta(&self) -> &[GVector] {
        &self.data.nonlocal.basis
    }
    /// Read-only FFT mapping for isolated operator adapters.
    pub fn fft_grid(&self) -> &FftGridSpec {
        &self.data.grid
    }
    /// Real potential in standard contiguous grid order, in Hartree.
    pub fn local_potential_values(&self) -> &[f64] {
        self.data
            .potential
            .as_slice()
            .expect("Hamiltonian stores standard layout")
    }
    /// P48C test and experiment hook: enable or disable the block nonlocal
    /// path regardless of `BAANDI_NONLOCAL_BLOCK` (and of its auto gate), resizing every worker's
    /// panel scratch (allocation here, never during application).
    pub fn set_nonlocal_block(&mut self, on: bool) -> Result<(), HamiltonianError> {
        self.data.nonlocal.set_block(on);
        let len = self.data.nonlocal.block_scratch_len();
        for worker in self.scratch.get_mut().iter_mut() {
            let scratch = worker
                .scratch
                .get_mut()
                .map_err(|_| HamiltonianError::Busy)?;
            scratch.block = vec![Complex64::default(); len];
        }
        Ok(())
    }
    /// Read-only access for term-by-term orbital energy audits.
    pub fn nonlocal(&self) -> &NonlocalOperator {
        &self.data.nonlocal
    }
    pub fn kinetic_diagonal(&self) -> &[f64] {
        &self.data.kinetic
    }
}
impl HamiltonianData {
    /// `nonlocal = false` leaves the nonlocal term to the P48C block phase.
    fn apply_with(
        &self,
        x: &[Complex64],
        y: &mut [Complex64],
        scratch: &mut Scratch,
        nonlocal: bool,
    ) -> Result<(), HamiltonianError> {
        if x.len() != self.kinetic.len() || y.len() != x.len() {
            return Err(HamiltonianError::Shape);
        }
        if !x.iter().all(finite) {
            return Err(HamiltonianError::NonFinite);
        }
        // P0.2 work timers: complex local applies count as "other" wave transforms.
        let clock = dft_numerics::work_timers::start();
        scratch.fft.apply_local(
            x,
            self.potential.as_slice().ok_or(HamiltonianError::Shape)?,
            y,
        )?;
        if clock.is_some() {
            use dft_numerics::work_timers::{Slot, add, stop};
            stop(clock, Slot::OtherNs);
            add(Slot::OtherTransforms, 1);
            add(Slot::OtherColumns, 1);
        }
        for (i, value) in y.iter_mut().enumerate() {
            *value += self.kinetic[i] * x[i];
        }
        if nonlocal {
            self.nonlocal.add(x, y, &mut scratch.projections);
        }
        if !y.iter().all(finite) {
            return Err(HamiltonianError::NonFinite);
        }
        Ok(())
    }
}
fn application(error: HamiltonianError) -> SolverError {
    SolverError::Application(error.to_string())
}
impl LinearOperator for Hamiltonian {
    fn worker_pool(&self) -> Option<Arc<WorkerPool>> {
        Some(self.pool.clone())
    }
    fn inner_threads(&self) -> usize {
        self.scratch.borrow().len()
    }
    fn dimension(&self) -> usize {
        self.data.kinetic.len()
    }
    fn apply(&self, x: &[Complex64], y: &mut [Complex64]) -> Result<(), SolverError> {
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| application(HamiltonianError::Busy))?;
        self.data
            .apply_with(
                x,
                y,
                scratch[0]
                    .scratch
                    .get_mut()
                    .map_err(|_| application(HamiltonianError::Busy))?,
                true,
            )
            .map_err(application)
    }
    fn apply_block(&self, x: &ComplexMatrix, y: &mut ComplexMatrix) -> Result<(), SolverError> {
        if let Some(weights) = self.atomic_weights.borrow().as_ref() {
            return self.apply_atomic_weights(x, y, weights);
        }
        if x.rows() != self.dimension() || y.rows() != x.rows() || y.cols() != x.cols() {
            return Err(application(HamiltonianError::Shape));
        }
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| application(HamiltonianError::Busy))?;
        // P48C: blocks of two or more bands take the nonlocal term out of the
        // per-band phase and apply it once per fixed band panel afterwards.
        // Single-column calls keep the per-band path bit for bit.
        let block = self.data.nonlocal.block_enabled() && x.cols() >= 2;
        {
            let _region = Span::region("hamiltonian", scratch.len().min(x.cols()).max(1));
            self.local_phase(&mut scratch, x, y, !block)?;
        }
        if block {
            self.nonlocal_block(&mut scratch, x, y)?;
        }
        Ok(())
    }
}

impl Hamiltonian {
    /// Scope an atomic-start application with precomputed D B^H X. The callback
    /// must call `apply_block` only with that X block. Ordinary applications
    /// after the callback (including error/unwind) use the normal table again.
    /// This setup-only bridge preserves the existing split Ritz implementation.
    pub fn with_atomic_weights<T>(
        &self,
        weights: ComplexMatrix,
        f: impl FnOnce() -> T,
    ) -> Result<T, SolverError> {
        if weights.rows() != self.nonlocal().projector_count() {
            return Err(application(HamiltonianError::Shape));
        }
        let mut slot = self
            .atomic_weights
            .try_borrow_mut()
            .map_err(|_| application(HamiltonianError::Busy))?;
        if slot.is_some() {
            return Err(application(HamiltonianError::Busy));
        }
        *slot = Some(weights);
        drop(slot);
        struct Reset<'a>(&'a RefCell<Option<ComplexMatrix>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                *self.0.borrow_mut() = None;
            }
        }
        let _reset = Reset(&self.atomic_weights);
        Ok(f())
    }
    fn apply_atomic_weights(
        &self,
        x: &ComplexMatrix,
        y: &mut ComplexMatrix,
        weights: &ComplexMatrix,
    ) -> Result<(), SolverError> {
        if weights.cols() != x.cols() {
            return Err(application(HamiltonianError::Shape));
        }
        self.apply_local_block(x, y)?;
        let p = self.nonlocal().projector_count();
        if p == 0 {
            return Ok(());
        }
        // Bounded reconstruction scratch; no full atom-by-G table. Every rank
        // back-applies its own column block, then split_gram forms its columns
        // of Q^H H Q without gathering a full H Q.
        const ROWS: usize = 256;
        for first in (0..x.rows()).step_by(ROWS) {
            let end = (first + ROWS).min(x.rows());
            let indices: Vec<_> = (first..end).collect();
            let beta = self
                .nonlocal()
                .projector_rows(&indices)
                .map_err(application)?;
            let mut image = vec![Complex64::default(); indices.len() * x.cols()];
            dft_numerics::linalg::complex_gemm_slices_into(
                &beta,
                indices.len(),
                p,
                false,
                weights.as_slice(),
                x.cols(),
                &mut image,
            )?;
            for b in 0..x.cols() {
                for i in 0..indices.len() {
                    y[(first + i, b)] += image[b * indices.len() + i];
                }
            }
        }
        Ok(())
    }

    /// Kinetic and local image only, for the row-distributed atomic nonlocal product.
    pub fn apply_local_block(
        &self,
        x: &ComplexMatrix,
        y: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        if x.rows() != self.dimension() || y.rows() != x.rows() || y.cols() != x.cols() {
            return Err(application(HamiltonianError::Shape));
        }
        let mut scratch = self
            .scratch
            .try_borrow_mut()
            .map_err(|_| application(HamiltonianError::Busy))?;
        self.local_phase(&mut scratch, x, y, false)
    }

    /// Kinetic + local (and, with `nonlocal`, the per-band nonlocal) term of
    /// every column, distributed over the worker slots exactly as before P48C.
    fn local_phase(
        &self,
        scratch: &mut [Worker],
        x: &ComplexMatrix,
        y: &mut ComplexMatrix,
        nonlocal: bool,
    ) -> Result<(), SolverError> {
        if scratch.len() == 1 || x.cols() <= 1 {
            for j in 0..x.cols() {
                let _piece = Piece::new();
                self.data
                    .apply_with(
                        x.column(j),
                        y.column_mut(j),
                        scratch[0]
                            .scratch
                            .get_mut()
                            .map_err(|_| application(HamiltonianError::Busy))?,
                        nonlocal,
                    )
                    .map_err(|e| SolverError::Application(format!("band index {j}: {e}")))?;
            }
            return Ok(());
        }
        let output = y.as_mut_slice();
        if scratch.len() < self.pool.workers_created() || x.cols() <= scratch.len() {
            // With outer k parallelism, use disjoint static scratch. A modulo
            // mapping of the entire pool onto a smaller inner budget causes
            // lock collisions even when another scratch slot is free.
            let count = scratch.len().min(x.cols());
            let data = &self.data;
            let scratch = &mut scratch[..count];
            return self
                .pool
                .install(|| apply_static_workers(data, scratch, x, output, 0, x.cols(), nonlocal));
        }
        let scratch = &scratch[..];
        let data = &self.data;
        self.pool
            .install(|| apply_workers(data, scratch, x, output, 0, x.cols(), nonlocal))
    }

    /// P48C block phase: Y += B D B^H X in fixed panels of
    /// `NONLOCAL_BAND_PANEL` bands. Panels are split statically over the worker
    /// slots; a panel's arithmetic never depends on which slot runs it, so the
    /// result is identical at every thread budget.
    fn nonlocal_block(
        &self,
        scratch: &mut [Worker],
        x: &ComplexMatrix,
        y: &mut ComplexMatrix,
    ) -> Result<(), SolverError> {
        let (n, m) = (x.rows(), x.cols());
        let panels = m.div_ceil(NONLOCAL_BAND_PANEL);
        let count = scratch.len().min(panels).max(1);
        let _region = Span::region("nonlocal_block", count);
        let data = &self.data;
        let workers = &mut scratch[..count];
        let input = x.as_slice();
        let output = y.as_mut_slice();
        if count == 1 {
            nonlocal_panels(data, workers, input, output, n, m, 0, panels)
        } else {
            self.pool
                .install(|| nonlocal_panels(data, workers, input, output, n, m, 0, panels))
        }
        .map_err(application)?;
        for j in 0..m {
            if !y.column(j).iter().all(finite) {
                return Err(SolverError::Application(format!(
                    "band index {j}: {}",
                    HamiltonianError::NonFinite
                )));
            }
        }
        Ok(())
    }
}

// P48C: panels [first, end) of the band block; `y` holds exactly their columns.
#[allow(clippy::too_many_arguments)] // block operands plus a fixed panel range
fn nonlocal_panels(
    data: &HamiltonianData,
    workers: &mut [Worker],
    x: &[Complex64],
    y: &mut [Complex64],
    n: usize,
    m: usize,
    first: usize,
    end: usize,
) -> Result<(), HamiltonianError> {
    if workers.len() == 1 {
        let scratch = workers[0]
            .scratch
            .get_mut()
            .map_err(|_| HamiltonianError::Busy)?;
        let mut offset = 0;
        for panel in first..end {
            let _piece = Piece::new();
            let column = panel * NONLOCAL_BAND_PANEL;
            let w = NONLOCAL_BAND_PANEL.min(m - column);
            data.nonlocal.add_block_panel(
                &x[column * n..(column + w) * n],
                &mut y[offset..offset + w * n],
                w,
                &mut scratch.block,
            )?;
            offset += w * n;
        }
        return Ok(());
    }
    let left_count = workers.len() / 2;
    let middle = first + (end - first) * left_count / workers.len();
    let (left, right) = workers.split_at_mut(left_count);
    let (left_output, right_output) = y.split_at_mut((middle - first) * NONLOCAL_BAND_PANEL * n);
    let (left, right) = WorkerPool::join(
        || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                nonlocal_panels(data, left, x, left_output, n, m, first, middle)
            }))
        },
        || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                nonlocal_panels(data, right, x, right_output, n, m, middle, end)
            }))
        },
    );
    left.map_err(|_| HamiltonianError::Busy)??;
    right.map_err(|_| HamiltonianError::Busy)?
}

// Disjoint column-major output slices need neither a mutex nor a copy.
// Joins precede error propagation in ascending band order.
fn apply_workers(
    data: &HamiltonianData,
    workers: &[Worker],
    x: &ComplexMatrix,
    y: &mut [Complex64],
    first: usize,
    end: usize,
    nonlocal: bool,
) -> Result<(), SolverError> {
    // One fixed band per piece. Scratch belongs to a worker slot and is
    // allocated at Hamiltonian construction, never per band. No nested work
    // runs while holding a slot. Modulo bounds concurrency under outer-k work.
    if end - first == 1 {
        let slot = WorkerPool::current_worker_index().unwrap_or(0) % workers.len();
        let mut scratch = workers[slot]
            .scratch
            .lock()
            .map_err(|_| application(HamiltonianError::Busy))?;
        let _piece = Piece::new();
        return data
            .apply_with(x.column(first), y, &mut scratch, nonlocal)
            .map_err(|e| SolverError::Application(format!("band index {first}: {e}")));
    }
    let middle = first + (end - first) / 2;
    let (left_output, right_output) = y.split_at_mut((middle - first) * x.rows());
    let (left, right) = WorkerPool::join(
        || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                apply_workers(data, workers, x, left_output, first, middle, nonlocal)
            }))
        },
        || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                apply_workers(data, workers, x, right_output, middle, end, nonlocal)
            }))
        },
    );
    left.map_err(|_| SolverError::Application(format!("band index {first}: worker panicked")))??;
    right.map_err(|_| SolverError::Application(format!("band index {middle}: worker panicked")))?
}

fn apply_static_workers(
    data: &HamiltonianData,
    workers: &mut [Worker],
    x: &ComplexMatrix,
    y: &mut [Complex64],
    first: usize,
    end: usize,
    nonlocal: bool,
) -> Result<(), SolverError> {
    if workers.len() == 1 {
        let _piece = Piece::new();
        let scratch = workers[0]
            .scratch
            .get_mut()
            .map_err(|_| application(HamiltonianError::Busy))?;
        for j in first..end {
            let offset = (j - first) * x.rows();
            data.apply_with(
                x.column(j),
                &mut y[offset..offset + x.rows()],
                scratch,
                nonlocal,
            )
            .map_err(|e| SolverError::Application(format!("band index {j}: {e}")))?;
        }
        return Ok(());
    }
    let left_count = workers.len() / 2;
    let middle = first + (end - first) * left_count / workers.len();
    let (left, right) = workers.split_at_mut(left_count);
    let (left_output, right_output) = y.split_at_mut((middle - first) * x.rows());
    let (left, right) = WorkerPool::join(
        || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                apply_static_workers(data, left, x, left_output, first, middle, nonlocal)
            }))
        },
        || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                apply_static_workers(data, right, x, right_output, middle, end, nonlocal)
            }))
        },
    );
    left.map_err(|_| SolverError::Application(format!("band index {first}: worker panicked")))??;
    right.map_err(|_| SolverError::Application(format!("band index {middle}: worker panicked")))?
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    #[test]
    fn scratch_addresses_survive_blocks_and_errors() {
        let cell = Cell::from_user_rows_bohr([[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]]).unwrap();
        let basis = PlaneWaveBasis::new(&cell, dft_units::Hartree(2.5)).unwrap();
        let grid = FftGridSpec::new(&basis, &basis.density_basis(&cell).unwrap(), None).unwrap();
        let h = Hamiltonian::new(
            &cell,
            &basis,
            Array3::zeros(grid.dims()),
            NonlocalOperator::new(&basis, cell.volume_bohr3(), &[]).unwrap(),
        )
        .unwrap()
        .with_band_threads(3)
        .unwrap();
        let addresses = || {
            h.scratch
                .borrow()
                .iter()
                .map(|w| {
                    let scratch = w.scratch.lock().unwrap();
                    (
                        &scratch.fft as *const FusedPlan as usize,
                        scratch.projections.as_ptr() as usize,
                    )
                })
                .collect::<Vec<_>>()
        };
        let before = addresses();
        let mut x = ComplexMatrix::zeros(basis.vectors().len(), 5).unwrap();
        let mut y = x.clone();
        for _ in 0..3 {
            h.apply_block(&x, &mut y).unwrap();
            assert_eq!(before, addresses());
        }
        x.column_mut(1)[0].re = f64::NAN;
        assert!(h.apply_block(&x, &mut y).is_err());
        assert_eq!(before, addresses());
    }
}

#[cfg(test)]
mod fused_tests {
    use super::*;
    use dft_numerics::SpherePattern;
    use std::{hint::black_box, time::Instant};
    struct Legacy {
        fft: FftPlan3d,
        pattern: SpherePattern,
        reciprocal: Array3<Complex64>,
        real: Array3<Complex64>,
        projections: Vec<Complex64>,
    }
    impl Legacy {
        fn new(h: &Hamiltonian) -> Self {
            let dims = h.data.grid.dims();
            Self {
                fft: FftPlan3d::new(dims).unwrap(),
                pattern: SpherePattern::from_indices(dims, h.data.grid.g_to_fft()).unwrap(),
                reciprocal: Array3::zeros(dims),
                real: Array3::zeros(dims),
                projections: vec![Complex64::default(); 2 * h.data.nonlocal.max_channels],
            }
        }
        fn apply(&mut self, h: &Hamiltonian, x: &[Complex64], y: &mut [Complex64]) {
            assert!(x.iter().all(finite));
            self.reciprocal.fill(Complex64::default());
            for (&i, &z) in h.data.grid.g_to_fft().iter().zip(x) {
                self.reciprocal[i] = z;
            }
            self.fft
                .to_real_pruned(&self.reciprocal, &self.pattern, &mut self.real)
                .unwrap();
            for (z, &v) in self.real.iter_mut().zip(&h.data.potential) {
                *z *= v;
            }
            self.fft
                .to_reciprocal_pruned(&self.real, &self.pattern, &mut self.reciprocal)
                .unwrap();
            for (i, &idx) in h.data.grid.g_to_fft().iter().enumerate() {
                y[i] = self.reciprocal[idx] + h.data.kinetic[i] * x[i];
            }
            h.data.nonlocal.add(x, y, &mut self.projections);
            assert!(y.iter().all(finite));
        }
    }
    fn vector(n: usize, seed: usize) -> Vec<Complex64> {
        (0..n)
            .map(|i| {
                Complex64::new(
                    ((i * 17 + seed) as f64).sin(),
                    ((i * 31 + seed) as f64).cos(),
                )
            })
            .collect()
    }
    fn bits(v: &[Complex64]) -> Vec<(u64, u64)> {
        v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    }
    fn synthetic(shape: [usize; 3], k: [f64; 3], channels: usize) -> Hamiltonian {
        let cell =
            Cell::from_user_rows_bohr([[5., 0., 0.], [0.7, 6., 0.], [0.2, 0.3, 7.]]).unwrap();
        let basis = PlaneWaveBasis::at_k(&cell, dft_units::Hartree(2.), k).unwrap();
        let mut nonlocal = NonlocalOperator::from_columns(
            basis.momenta().to_vec(),
            vec![(
                (0..channels)
                    .map(|i| vector(basis.vectors().len(), i))
                    .collect(),
                (0..channels * channels)
                    .map(|i| {
                        if i / channels == i % channels {
                            0.03
                        } else {
                            0.01
                        }
                    })
                    .collect(),
            )],
            channels,
        );
        nonlocal.set_block(false);
        let potential = Array3::from_shape_vec(
            shape,
            vector(shape.iter().product(), 4)
                .iter()
                .map(|z| z.re)
                .collect(),
        )
        .unwrap();
        Hamiltonian::new(&cell, &basis, potential, nonlocal).unwrap()
    }

    /// INIT-REUSE: `new_with_grid` with the caller's k grid gives the same
    /// operator as `new` (apply bits equal, Gamma and general k) and rejects a
    /// grid of other dimensions or of another basis.
    #[test]
    fn new_with_grid_matches_new_and_checks_the_grid() {
        let cell =
            Cell::from_user_rows_bohr([[5., 0., 0.], [0.7, 6., 0.], [0.2, 0.3, 7.]]).unwrap();
        for k in [[0.; 3], [0.25, -0.25, 0.125]] {
            let basis = PlaneWaveBasis::at_k(&cell, dft_units::Hartree(2.), k).unwrap();
            let density = basis.density_basis(&cell).unwrap();
            let dims = FftGridSpec::new(&basis, &density, None).unwrap().dims();
            let grid = FftGridSpec::new(&basis, &density, Some(dims)).unwrap();
            let potential = Array3::from_shape_vec(
                dims,
                vector(dims.iter().product(), 4)
                    .iter()
                    .map(|z| z.re)
                    .collect(),
            )
            .unwrap();
            let nonlocal = || NonlocalOperator::new(&basis, cell.volume_bohr3(), &[]).unwrap();
            let a = Hamiltonian::new(&cell, &basis, potential.clone(), nonlocal()).unwrap();
            let b = Hamiltonian::new_with_grid(&basis, grid.clone(), potential.clone(), nonlocal())
                .unwrap();
            let n = basis.vectors().len();
            let x = vector(n, 9);
            let (mut ya, mut yb) = (vec![Complex64::default(); n], vec![Complex64::default(); n]);
            a.apply(&x, &mut ya).unwrap();
            b.apply(&x, &mut yb).unwrap();
            assert_eq!(bits(&ya), bits(&yb), "k {k:?}");
            let bigger = [dims[0] + 2, dims[1], dims[2]];
            let other = FftGridSpec::new(&basis, &density, Some(bigger)).unwrap();
            assert!(matches!(
                Hamiltonian::new_with_grid(&basis, other, potential.clone(), nonlocal()),
                Err(HamiltonianError::Shape)
            ));
            let shifted =
                PlaneWaveBasis::at_k(&cell, dft_units::Hartree(2.), [0.5, 0., 0.]).unwrap();
            let wrong = FftGridSpec::new(&shifted, &density, Some(dims)).unwrap();
            assert!(matches!(
                Hamiltonian::new_with_grid(&basis, wrong, potential, nonlocal()),
                Err(HamiltonianError::Shape)
            ));
        }
    }
    // Independent pre-P10J traversal oracle, retained for bitwise comparison.
    fn legacy_nonlocal(
        op: &NonlocalOperator,
        x: &[Complex64],
        y: &mut [Complex64],
        p: &mut [Complex64],
    ) {
        for atom in &op.atoms {
            let nc = atom.columns().len();
            for (p, col) in p.iter_mut().zip(atom.columns()) {
                *p = col.iter().zip(x).map(|(b, c)| b.conj() * c).sum();
            }
            for (i, col) in atom.columns().iter().enumerate() {
                let weight: Complex64 = (0..nc).map(|j| atom.coupling[i * nc + j] * p[j]).sum();
                for (out, b) in y.iter_mut().zip(col) {
                    *out += b * weight;
                }
            }
        }
    }

    fn nonlocal_fixture(atoms: usize, rows: usize, channels: usize) -> NonlocalOperator {
        let mut op = NonlocalOperator::from_columns(
            Vec::new(),
            (0..atoms)
                .map(|a| {
                    (
                        (0..channels)
                            .map(|c| vector(rows, a * channels + c))
                            .collect(),
                        (0..channels * channels)
                            .map(|i| if i % (channels + 1) == 0 { 0.7 } else { 0.03 })
                            .collect(),
                    )
                })
                .collect(),
            channels,
        );
        op.set_block(false);
        op
    }

    #[test]
    fn nonlocal_traversal_preserves_bits() {
        for (atoms, rows, channels) in [
            (4, 257, 1),
            (8, 513, 3),
            (8, 1537, 4),
            (20, 769, 9),
            (3, 259, 0),
        ] {
            let op = nonlocal_fixture(atoms, rows, channels);
            let x = vector(rows, 71);
            let mut a = vector(rows, 31);
            let mut b = a.clone();
            let mut scratch = vec![Complex64::default(); 2 * channels];
            legacy_nonlocal(&op, &x, &mut a, &mut scratch);
            op.add(&x, &mut b, &mut scratch);
            assert_eq!(bits(&a), bits(&b));
        }
    }

    #[test]
    fn expectation_blocks_match_apply_and_ignore_grouping() {
        for (atoms, rows, channels) in [(4, 257, 1), (8, 513, 3), (5, 1537, 4), (3, 259, 0)] {
            let op = nonlocal_fixture(atoms, rows, channels);
            let owned: Vec<_> = (0..7).map(|b| vector(rows, 100 + b)).collect();
            let bands: Vec<&[Complex64]> = owned.iter().map(|v| v.as_slice()).collect();
            // Reference: back-application followed by the dot product.
            let mut scratch = vec![Complex64::default(); 2 * channels];
            let reference: Vec<f64> = bands
                .iter()
                .map(|x| {
                    let mut y = vec![Complex64::default(); rows];
                    op.add(x, &mut y, &mut scratch);
                    x.iter().zip(&y).map(|(c, v)| (c.conj() * v).re).sum()
                })
                .collect();
            let mut alone = [0.0; 7];
            for b in 0..7 {
                op.expectation_block::<1>(&bands[b..b + 1], &mut alone[b..b + 1]);
            }
            let mut grouped = [0.0; 7];
            op.expectation_block::<4>(&bands[..4], &mut grouped[..4]);
            op.expectation_block::<3>(&bands[4..], &mut grouped[4..]);
            for b in 0..7 {
                // Grouping never changes a band's bits.
                assert_eq!(alone[b].to_bits(), grouped[b].to_bits());
                let scale = reference[b].abs().max(1.0);
                assert!(
                    (alone[b] - reference[b]).abs() <= 1e-12 * scale * (rows as f64).sqrt(),
                    "{atoms} {rows} {channels} band {b}: {} vs {}",
                    alone[b],
                    reference[b]
                );
            }
        }
    }

    #[test]
    #[ignore] // cargo test --release -p dft-physics nonlocal_traversal -- --ignored --nocapture
    fn nonlocal_traversal() {
        println!("atoms,rows,channels,old_us,new_us");
        for (atoms, rows, channels) in [
            (4, 257, 1),
            (2, 769, 4),
            (4, 1025, 4),
            (4, 4097, 4),
            (8, 2969, 4),
            (8, 4097, 3),
            (20, 16385, 9),
        ] {
            let op = nonlocal_fixture(atoms, rows, channels);
            let x = vector(rows, 71);
            let mut a = vector(rows, 31);
            let mut b = a.clone();
            let mut scratch = vec![Complex64::default(); 2 * channels];
            legacy_nonlocal(&op, &x, &mut a, &mut scratch);
            op.add(&x, &mut b, &mut scratch);
            assert_eq!(bits(&a), bits(&b));
            let mut times = [0.0; 2];
            for (mode, time) in times.iter_mut().enumerate() {
                let mut samples = Vec::new();
                for _ in 0..5 {
                    let start = Instant::now();
                    for _ in 0..50 {
                        b.fill(Complex64::default());
                        if mode == 0 {
                            legacy_nonlocal(black_box(&op), &x, &mut b, &mut scratch);
                        } else {
                            black_box(&op).add(&x, &mut b, &mut scratch);
                        }
                        black_box(&b);
                    }
                    samples.push(start.elapsed().as_secs_f64() * 1e6 / 50.0);
                }
                samples.sort_by(f64::total_cmp);
                *time = samples[2];
            }
            println!("{atoms},{rows},{channels},{:.3},{:.3}", times[0], times[1]);
        }
    }

    #[test]
    fn ordered_complete_hamiltonian_shapes_and_projectors() {
        for shape in [
            [24, 24, 24],
            [25, 25, 25],
            [27, 27, 27],
            [36, 36, 36],
            [15, 20, 24],
            [15, 17, 19],
        ] {
            for (k, channels) in [([0.; 3], 0), ([0.25, -0.25, 0.125], 3), ([0.125; 3], 5)] {
                let h = synthetic(shape, k, channels);
                let mut old = Legacy::new(&h);
                let x = vector(h.dimension(), 12);
                let mut expected = x.clone();
                let mut actual = x.clone();
                old.apply(&h, &x, &mut expected);
                h.apply(&x, &mut actual).unwrap();
                assert_eq!(bits(&actual), bits(&expected));
            }
        }
    }
    #[test]
    #[ignore = "P10C_SI_UPF=/external/Si.upf cargo test --release -p dft-physics complete_hamiltonian_timing -- --ignored --nocapture"]
    fn complete_hamiltonian_timing() {
        let pp =
            dft_upf::from_file(std::env::var("P10C_SI_UPF").expect("external Si UPF required"))
                .unwrap();
        let a = 10.261212856717933;
        let primitive = Cell::from_user_rows_bohr([
            [0., a / 2., a / 2.],
            [a / 2., 0., a / 2.],
            [a / 2., a / 2., 0.],
        ])
        .unwrap();
        let conventional =
            Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., a]]).unwrap();
        let mut cases = Vec::new();
        for (label, cell, sites, k) in [
            (
                "Si-Gamma",
                primitive.clone(),
                vec![[0.; 3], [0.25; 3]],
                [0.; 3],
            ),
            ("Si-shifted", primitive, vec![[0.; 3], [0.25; 3]], [0.25; 3]),
            (
                "Si8",
                conventional,
                vec![
                    [0.; 3],
                    [0.25; 3],
                    [0., 0.5, 0.5],
                    [0.5, 0., 0.5],
                    [0.5, 0.5, 0.],
                    [0.25, 0.75, 0.75],
                    [0.75, 0.25, 0.75],
                    [0.75, 0.75, 0.25],
                ],
                [0.; 3],
            ),
        ] {
            let basis = PlaneWaveBasis::at_k(&cell, dft_units::Hartree(15.), k).unwrap();
            let grid =
                FftGridSpec::new(&basis, &basis.density_basis(&cell).unwrap(), None).unwrap();
            let positions: Vec<_> = sites
                .iter()
                .map(|&r| cell.fractional_to_cartesian_bohr(r))
                .collect();
            let nonlocal = NonlocalOperator::new(
                &basis,
                cell.volume_bohr3(),
                &[Species {
                    potential: &pp,
                    positions_bohr: &positions,
                }],
            )
            .unwrap();
            let potential = Array3::from_shape_vec(
                grid.dims(),
                vector(grid.dims().iter().product(), 4)
                    .iter()
                    .map(|z| z.re)
                    .collect(),
            )
            .unwrap();
            cases.push((
                label,
                Hamiltonian::new(&cell, &basis, potential, nonlocal).unwrap(),
            ));
        }
        cases.push((
            "synthetic-skew-3-projectors",
            synthetic([15, 20, 24], [0.25, -0.25, 0.125], 3),
        ));
        for (label, h) in cases {
            let mut old = Legacy::new(&h);
            let x = vector(h.dimension(), 17);
            let mut out = x.clone();
            let mut expected = x.clone();
            old.apply(&h, &x, &mut expected);
            h.apply(&x, &mut out).unwrap();
            assert_eq!(bits(&expected), bits(&out));
            let mut before = Vec::new();
            let mut after = Vec::new();
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..128 {
                    old.apply(&h, black_box(&x), &mut out);
                    black_box(&out);
                }
                before.push(t.elapsed().as_secs_f64() * 1e6 / 128.);
                let t = Instant::now();
                for _ in 0..128 {
                    h.apply(black_box(&x), &mut out).unwrap();
                    black_box(&out);
                }
                after.push(t.elapsed().as_secs_f64() * 1e6 / 128.);
            }
            println!(
                "{label} shape={:?} npw={} before_us={before:?} after_us={after:?}",
                h.data.grid.dims(),
                h.dimension()
            );
        }
    }
}

pub fn ionic_local_with_conventions(
    density: &PlaneWaveBasis,
    volume_bohr3: f64,
    species: &[Species<'_>],
    local_mesh: dft_upf::radial::LocalMesh,
    rule: dft_upf::radial::RadialEvenRule,
) -> Result<Vec<Complex64>, HamiltonianError> {
    ionic_local_with_conventions_rows(
        density,
        volume_bohr3,
        species,
        local_mesh,
        rule,
        0..density.vectors().len(),
    )
}

/// Entries `rows` of [`ionic_local_with_conventions`], bit-identical to the
/// same entries of the full call (see [`ionic_local_rows`]).
pub fn ionic_local_with_conventions_rows(
    density: &PlaneWaveBasis,
    volume_bohr3: f64,
    species: &[Species<'_>],
    local_mesh: dft_upf::radial::LocalMesh,
    rule: dft_upf::radial::RadialEvenRule,
    rows: std::ops::Range<usize>,
) -> Result<Vec<Complex64>, HamiltonianError> {
    if local_mesh == dft_upf::radial::LocalMesh::Baandi
        && rule == dft_upf::radial::RadialEvenRule::Simpson3_8
    {
        return ionic_local_rows(density, volume_bohr3, species, rows);
    }

    let profile = InitProfile::current();
    let _total = profile.map(|p| p.span(IC::InitIonicCalls, IC::InitIonicNanos));
    volume(volume_bohr3)?;
    let vectors = density.vectors().get(rows).ok_or(HamiltonianError::Shape)?;
    let mut result = vec![Complex64::default(); vectors.len()];
    let fast = ionic_fast();
    for s in species {
        let span = profile.map(|p| p.span(IC::InitPhaseTablesCalls, IC::InitPhaseTablesNanos));
        let tables = if fast {
            PhaseTables::new(density.vectors(), s.positions_bohr)
        } else {
            None
        };
        drop(span);
        let local = s
            .potential
            .local_transform_with_conventions(volume_bohr3, local_mesh, rule)?;
        // Keep LocalTransform's endpoint and quadrature, but hoist only the
        // G-independent parenthesized expression. In particular, rab must
        // still multiply AFTER j0: reassociation would change the bits.
        let pp = s.potential;
        let n = pp
            .mesh()
            .r()
            .partition_point(|r| *r <= local.effective_r_max());
        let mesh = dft_upf::radial::RadialMesh::new(
            pp.mesh().r()[..n].to_vec(),
            pp.mesh().rab()[..n].to_vec(),
        )?;
        let short: Vec<_> = mesh
            .r()
            .iter()
            .zip(pp.local_hartree())
            .map(|(&r, &v)| r * r * v + pp.z_valence() * r * libm::erf(r))
            .collect();
        let mut integrand = vec![0.0; n];
        // At most one entry per G; reserve up front so misses never allocate.
        let mut cache = std::collections::HashMap::with_capacity(vectors.len());
        let mut last_shell: Option<(u64, f64)> = None;
        for (out, g) in result.iter_mut().zip(vectors) {
            let v = if g.miller == [0; 3] {
                local.alpha_z()?
            } else {
                let key = g.norm_squared.to_bits();
                // Density lists are sorted by |G|^2: the previous shell first
                // (same cached value, no hash; INIT-IONIC-FAST, bit-identical).
                if let Some((_, v)) = last_shell.filter(|(k, _)| *k == key) {
                    v
                } else if let Some(&v) = cache.get(&key) {
                    last_shell = Some((key, v));
                    v
                } else {
                    let q = g.norm_squared.sqrt();
                    if !q.is_finite() || q <= 0.0 || !(q * local.effective_r_max()).is_finite() {
                        return Err(dft_upf::radial::RadialError::Argument(
                            "G must be finite and positive",
                        )
                        .into());
                    }
                    for ((value, &base), &r) in integrand.iter_mut().zip(&short).zip(mesh.r()) {
                        *value = base * dft_upf::radial::spherical_bessel(0, q * r)?;
                    }
                    let v = 4.0 * std::f64::consts::PI / volume_bohr3
                        * (mesh.integrate_with_rule(&integrand, rule)?
                            - pp.z_valence() * (-q * q / 4.0).exp() / (q * q));
                    if !v.is_finite() {
                        return Err(dft_upf::radial::RadialError::Argument(
                            "unrepresentable result",
                        )
                        .into());
                    }
                    cache.insert(key, v);
                    last_shell = Some((key, v));
                    v
                }
            };
            *out += v * species_structure_factor(tables.as_ref(), g, s.positions_bohr)?;
        }
        if let Some(p) = profile {
            p.count(IC::InitIonicRows, vectors.len());
            p.count(IC::InitIonicShells, cache.len());
            p.count(IC::InitIonicRadialSamples, cache.len() * n);
            p.count(
                IC::InitIonicPhasePairs,
                vectors.len() * s.positions_bohr.len(),
            );
            p.count(IC::InitIonicTableSpecies, usize::from(tables.is_some()));
        }
    }
    if !result.iter().all(finite) {
        return Err(HamiltonianError::NonFinite);
    }
    Ok(result)
}

impl NonlocalOperator {
    pub fn new_with_rule(
        basis: &PlaneWaveBasis,
        volume_bohr3: f64,
        species: &[Species<'_>],
        rule: dft_upf::radial::RadialEvenRule,
    ) -> Result<Self, HamiltonianError> {
        Self::new_selected(basis, volume_bohr3, species, rule, None, false, None)
    }
    /// Build only selected full-sphere rows; full columns remain available lazily.
    /// `indices` must be sorted and unique. The engine selects the owned Gamma
    /// representatives; arbitrary rows are supported for construction tests.
    pub fn new_owned_with_rule(
        basis: &PlaneWaveBasis,
        volume_bohr3: f64,
        species: &[Species<'_>],
        rule: dft_upf::radial::RadialEvenRule,
        indices: &[usize],
    ) -> Result<Self, HamiltonianError> {
        if indices.windows(2).any(|p| p[0] >= p[1])
            || indices.last().is_some_and(|&i| i >= basis.momenta().len())
        {
            return Err(HamiltonianError::Shape);
        }
        Self::new_selected(
            basis,
            volume_bohr3,
            species,
            rule,
            Some(indices),
            false,
            None,
        )
    }
    /// GK1B: like [`Self::new_owned_with_rule`], but the radial/angular
    /// factors are evaluated and kept for the `indices` rows only (per-rank
    /// work and memory scale with the owned rows, not the k sphere). Owned
    /// values are bit-identical to `new_owned_with_rule`. Full columns are not
    /// available: [`AtomProjectors::columns`] panics and
    /// [`AtomProjectors::projector_rows`] returns `Shape` for a row outside
    /// `indices`. Errors (non-finite factors, radial failures) are detected on
    /// owned rows only, so they are rank-local: distributed callers must agree
    /// on the outcome collectively before entering further collectives.
    pub fn new_owned_rows_only_with_rule(
        basis: &PlaneWaveBasis,
        volume_bohr3: f64,
        species: &[Species<'_>],
        rule: dft_upf::radial::RadialEvenRule,
        indices: &[usize],
    ) -> Result<Self, HamiltonianError> {
        if indices.windows(2).any(|p| p[0] >= p[1])
            || indices.last().is_some_and(|&i| i >= basis.momenta().len())
        {
            return Err(HamiltonianError::Shape);
        }
        Self::new_selected(
            basis,
            volume_bohr3,
            species,
            rule,
            Some(indices),
            true,
            None,
        )
    }
    /// GK14: [`Self::new_owned_rows_only_with_rule`] with the projector radial
    /// transforms read from run tables instead of the quadrature.
    /// `tables[s][i]` is the table of projector `i` of `species[s]` (same
    /// `rule`); a species whose entry does not have one table per projector,
    /// and any |k+G| beyond a table's range, uses the direct quadrature. The
    /// result approximates the quadrature operator to the table's measured
    /// error (not bit-identical).
    pub fn new_owned_rows_only_tabulated(
        basis: &PlaneWaveBasis,
        volume_bohr3: f64,
        species: &[Species<'_>],
        rule: dft_upf::radial::RadialEvenRule,
        indices: &[usize],
        tables: &[Vec<dft_upf::radial::RadialTransformTable>],
    ) -> Result<Self, HamiltonianError> {
        if indices.windows(2).any(|p| p[0] >= p[1])
            || indices.last().is_some_and(|&i| i >= basis.momenta().len())
        {
            return Err(HamiltonianError::Shape);
        }
        Self::new_selected(
            basis,
            volume_bohr3,
            species,
            rule,
            Some(indices),
            true,
            Some(tables),
        )
    }
    fn new_selected(
        basis: &PlaneWaveBasis,
        volume_bohr3: f64,
        species: &[Species<'_>],
        rule: dft_upf::radial::RadialEvenRule,
        selected: Option<&[usize]>,
        rows_only: bool,
        tables: Option<&[Vec<dft_upf::radial::RadialTransformTable>]>,
    ) -> Result<Self, HamiltonianError> {
        // Factor rows: the owned rows (rows-only) or the whole basis.
        let factor_rows = if rows_only { selected } else { None };
        if selected.is_none() && rule == dft_upf::radial::RadialEvenRule::Simpson3_8 {
            return Self::new(basis, volume_bohr3, species);
        }

        let profile = InitProfile::current();
        let _total = profile.map(|p| p.span(IC::InitProjectorsCalls, IC::InitProjectorsNanos));
        if let Some(p) = profile {
            p.count(IC::InitOwnedConstructors, usize::from(selected.is_some()));
        }
        volume(volume_bohr3)?;
        let mut atoms = Vec::new();
        let mut max_channels = 0;
        // Exact capacity: no reallocation while the table is filled.
        let channels_total: usize = species
            .iter()
            .map(|s| {
                s.positions_bohr.len()
                    * s.potential
                        .projectors()
                        .iter()
                        .map(|p| 2 * p.l() + 1)
                        .sum::<usize>()
            })
            .sum();
        let mut packed = Vec::with_capacity(if selected.is_none() {
            channels_total * basis.momenta().len()
        } else {
            0
        });
        let mut validation = selected.map(|_| PhaseValidation::new());
        let mut recipe_atoms = Vec::new();
        let mut recipe_bytes = 0;
        for (si, s) in species.iter().enumerate() {
            let pp = s.potential;
            let np = pp.projectors().len();
            let tabulated = tables.and_then(|t| t.get(si)).filter(|t| t.len() == np);
            for i in 0..np {
                for j in 0..np {
                    if pp.projectors()[i].l() != pp.projectors()[j].l()
                        && pp.dij_hartree()[i * np + j] != 0.0
                    {
                        return Err(HamiltonianError::AngularCoupling);
                    }
                }
            }
            let channels: Vec<_> = pp
                .projectors()
                .iter()
                .enumerate()
                .flat_map(|(i, p)| {
                    let l = p.l() as isize;
                    (-l..=l).map(move |m| (i, p.l(), m))
                })
                .collect();
            let nc = channels.len();
            max_channels = max_channels.max(nc);
            let factor_span = profile.map(|p| p.span(IC::InitFactorsCalls, IC::InitFactorsNanos));
            // Exact squared-momentum keys only; no shell rounding or interpolation.
            // Flat preallocated storage avoids allocation on cache misses, including
            // generic k where nearly every momentum can have a different norm.
            let ng = factor_rows.map_or(basis.momenta().len(), <[usize]>::len);
            let mut table = vec![vec![Complex64::default(); ng]; nc];
            let mut radial_cache = std::collections::HashMap::with_capacity(ng);
            let mut radial_values = vec![0.0; ng * np];
            // GK16: one real harmonic per distinct (l, m) and row instead of
            // one per channel (species with several projectors per l repeat
            // the same (l, m)); prefactor and volume root hoisted. Same
            // function, same arguments, same product order: bit-identical.
            let keys: Vec<usize> = channels
                .iter()
                .map(|&(_, l, m)| (l * l + l).wrapping_add_signed(m))
                .collect();
            let mut distinct: Vec<(usize, usize, isize)> = Vec::new();
            for (&key, &(_, l, m)) in keys.iter().zip(&channels) {
                if !distinct.iter().any(|d| d.0 == key) {
                    distinct.push((key, l, m));
                }
            }
            let prefactor: Vec<Complex64> = channels
                .iter()
                .map(|&(_, l, _)| Complex64::new(0.0, -1.0).powu(l as u32))
                .collect();
            let volume_root = volume_bohr3.sqrt();
            let lmax = distinct.iter().map(|d| d.1).max().unwrap_or(0);
            let mut harmonics = vec![0.0; (lmax + 1) * (lmax + 1)];
            for ig in 0..ng {
                let g = &basis.momenta()[factor_rows.map_or(ig, |rows| rows[ig])];
                let next = radial_cache.len();
                let slot = if let Some(tab) = tabulated {
                    // GK14: interpolation per row, no shell hash (at generic
                    // k nearly every |k+G| is distinct).
                    let q = g.norm_squared.sqrt();
                    for (i, t) in tab.iter().enumerate() {
                        radial_values[ig * np + i] = match t.eval(q) {
                            Some(v) => v,
                            None => pp.projector_transform_with_rule(i, q, rule)?,
                        };
                    }
                    ig
                } else {
                    match radial_cache.entry(g.norm_squared.to_bits()) {
                        std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            for i in 0..np {
                                radial_values[next * np + i] = pp.projector_transform_with_rule(
                                    i,
                                    g.norm_squared.sqrt(),
                                    rule,
                                )?;
                            }
                            entry.insert(next);
                            next
                        }
                    }
                };
                let radial = &radial_values[slot * np..(slot + 1) * np];
                // Direction at zero is arbitrary: all l>0 radial transforms vanish.
                let direction = if g.norm_squared == 0.0 {
                    [0.0, 0.0, 1.0]
                } else {
                    g.cartesian
                };
                // GK18: all harmonics of the direction at once (shared
                // direction terms; each value bit-identical to the single call).
                if !distinct.is_empty() {
                    dft_upf::radial::real_spherical_harmonics_upto(
                        lmax,
                        direction,
                        &mut harmonics,
                    )?;
                }
                for (c, &(i, _, _)) in channels.iter().enumerate() {
                    table[c][ig] = prefactor[c] * harmonics[keys[c]] * radial[i] / volume_root;
                }
            }
            drop(factor_span);
            if let Some(p) = profile {
                p.count(IC::InitFactorRows, ng);
                p.count(IC::InitFactorShells, radial_cache.len());
                p.count(IC::InitRadialTransforms, radial_cache.len() * np);
                p.count(
                    IC::InitRadialSamples,
                    radial_cache.len()
                        * pp.projectors()
                            .iter()
                            .map(|v| v.cutoff_index())
                            .sum::<usize>(),
                );
                p.count(IC::InitHarmonics, ng * nc);
                p.count(IC::InitFactorBytes, ng * nc * size_of::<Complex64>());
            }
            let _assembly = profile.map(|p| {
                p.span(
                    IC::InitProjectorAssemblyCalls,
                    IC::InitProjectorAssemblyNanos,
                )
            });
            let mut coupling = vec![0.0; nc * nc];
            for (a, &(i, l, m)) in channels.iter().enumerate() {
                for (b, &(j, ll, mm)) in channels.iter().enumerate() {
                    if l == ll && m == mm {
                        coupling[a * nc + b] = pp.dij_hartree()[i * np + j];
                    }
                }
            }
            if selected.is_some() {
                // Check all immutable factors and phase arguments once, before
                // any rank enters a collective. No transcendental per-atom work
                // is needed for rows belonging to other ranks.
                if !table.iter().flatten().all(norm_doubles_finite) {
                    return Err(HamiltonianError::NonFinite);
                }
                recipe_bytes += nc * ng * size_of::<Complex64>();
                let factors = Arc::new(table);
                validation
                    .as_mut()
                    .expect("owned validation")
                    .validate(basis.momenta(), s.positions_bohr)?;
                for &r in s.positions_bohr {
                    recipe_atoms.push(ProjectorRecipeAtom {
                        factors: factors.clone(),
                        position: r,
                    });
                    atoms.push((nc, coupling.clone()));
                }
                continue;
            }
            for &r in s.positions_bohr {
                let phases = basis
                    .momenta()
                    .iter()
                    .map(|g| phase(g.cartesian, r))
                    .collect::<Result<Vec<_>, _>>()?;
                // INIT-PACKED: the atom's columns go straight into the shared
                // table (the same products p * phase as the former columns).
                let first = packed.len();
                for col in &table {
                    packed.extend(col.iter().zip(&phases).map(|(p, phase)| p * phase));
                }
                if !packed[first..].iter().all(finite) {
                    return Err(HamiltonianError::NonFinite);
                }
                atoms.push((nc, coupling.clone()));
            }
        }
        if let Some(indices) = selected {
            let recipe = ProjectorRecipe {
                momenta: basis.momenta().to_vec(),
                atoms: recipe_atoms,
                local: factor_rows.map(<[usize]>::to_vec),
            };
            let span =
                profile.map(|p| p.span(IC::InitOwnedRowsBuildCalls, IC::InitOwnedRowsBuildNanos));
            let owned = recipe.rows(indices);
            drop(span);
            if let Some(p) = profile {
                p.count(IC::InitProjectorBytes, owned.len() * size_of::<Complex64>());
                p.count(
                    IC::InitProjectorPhasePairs,
                    indices.len() * recipe.atoms.len(),
                );
            }
            let run = dft_numerics::switches::RunConfig::current();
            state_count(run, 1, owned.len() * size_of::<Complex64>());
            state_count(
                run,
                2,
                channels_total * basis.momenta().len() * size_of::<Complex64>(),
            );
            state_count(run, 3, recipe_bytes);
            let table = Arc::new(ProjectorTable {
                full: OnceLock::new(),
                recipe: Some(recipe),
                owned_indices: indices.to_vec(),
                owned,
                run,
            });
            let mut start = 0;
            let atoms = atoms
                .into_iter()
                .map(|(count, coupling)| {
                    let atom = AtomProjectors {
                        table: table.clone(),
                        rows: basis.momenta().len(),
                        start,
                        count,
                        coupling,
                    };
                    start += count;
                    atom
                })
                .collect();
            let mut op = Self {
                basis: basis.momenta().to_vec(),
                table,
                rows: basis.momenta().len(),
                atoms,
                max_channels,
                block: false,
            };
            op.set_block_mode(dft_numerics::switches::choice(
                dft_numerics::switches::Id::NONLOCAL_BLOCK,
            ));
            return Ok(op);
        }
        if let Some(p) = profile {
            p.count(
                IC::InitProjectorBytes,
                packed.len() * size_of::<Complex64>(),
            );
            p.count(
                IC::InitProjectorPhasePairs,
                basis.momenta().len()
                    * species
                        .iter()
                        .map(|s| s.positions_bohr.len())
                        .sum::<usize>(),
            );
        }
        Ok(Self::assemble(
            basis.momenta().to_vec(),
            packed,
            basis.momenta().len(),
            atoms,
            max_channels,
        ))
    }
}

#[cfg(test)]
mod block_tests {
    //! P48C: block nonlocal (two GEMMs per fixed band panel) against the
    //! per-band path; thread-count independence; width-1 bit identity.
    use super::*;

    fn vector(n: usize, seed: usize) -> Vec<Complex64> {
        (0..n)
            .map(|i| {
                Complex64::new(
                    ((i * 17 + seed) as f64).sin(),
                    ((i * 31 + seed) as f64).cos(),
                )
            })
            .collect()
    }
    fn bits(v: &[Complex64]) -> Vec<(u64, u64)> {
        v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    }
    /// Skewed cell at a general k; atoms with 4, 0, 9 and 1 channels and
    /// off-diagonal couplings inside each atom (mixed projector structure).
    fn hamiltonian(threads: usize, block: bool) -> Hamiltonian {
        let cell =
            Cell::from_user_rows_bohr([[5., 0., 0.], [0.7, 6., 0.], [0.2, 0.3, 7.]]).unwrap();
        let basis =
            PlaneWaveBasis::at_k(&cell, dft_units::Hartree(4.), [0.25, -0.25, 0.125]).unwrap();
        let n = basis.vectors().len();
        let channels = [4usize, 0, 9, 1];
        let atoms = channels
            .iter()
            .enumerate()
            .map(|(a, &nc)| {
                (
                    (0..nc)
                        .map(|c| vector(n, 7 * a + c).into_iter().map(|z| z * 0.05).collect())
                        .collect(),
                    (0..nc * nc)
                        .map(|i| {
                            if i / nc == i % nc {
                                0.7 - 0.1 * a as f64
                            } else if (i / nc + i % nc) % 3 == 0 {
                                0.03
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                )
            })
            .collect();
        let mut nonlocal = NonlocalOperator::from_columns(basis.momenta().to_vec(), atoms, 9);
        nonlocal.set_block(false);
        let grid = FftGridSpec::new(&basis, &basis.density_basis(&cell).unwrap(), None).unwrap();
        let potential = Array3::from_shape_vec(
            grid.dims(),
            vector(grid.dims().iter().product(), 4)
                .iter()
                .map(|z| 0.1 * z.re)
                .collect(),
        )
        .unwrap();
        let mut h = Hamiltonian::new(&cell, &basis, potential, nonlocal)
            .unwrap()
            .with_band_threads(threads)
            .unwrap();
        h.set_nonlocal_block(block).unwrap();
        h
    }
    fn block(n: usize, width: usize) -> ComplexMatrix {
        let mut x = ComplexMatrix::zeros(n, width).unwrap();
        for j in 0..width {
            x.column_mut(j).copy_from_slice(&vector(n, 1000 + 13 * j));
        }
        x
    }

    #[test]
    fn block_nonlocal_matches_per_band_and_is_thread_independent() {
        let reference = hamiltonian(1, false);
        let n = reference.dimension();
        let mut worst = 0.0_f64;
        for width in [1, 2, 7, 33, 64] {
            let x = block(n, width);
            let mut expected = ComplexMatrix::zeros(n, width).unwrap();
            reference.apply_block(&x, &mut expected).unwrap();
            // Nonlocal image alone (per band), the scale of the rounding change.
            let mut image = vec![Complex64::default(); n];
            let mut first: Option<Vec<(u64, u64)>> = None;
            for threads in [1, 2, 4, 8] {
                let h = hamiltonian(threads, true);
                assert!(h.nonlocal().block_enabled());
                let mut y = ComplexMatrix::zeros(n, width).unwrap();
                h.apply_block(&x, &mut y).unwrap();
                let b = bits(y.as_slice());
                match &first {
                    None => first = Some(b),
                    Some(f) => assert_eq!(f, &b, "width {width} T={threads}"),
                }
                if width == 1 {
                    assert_eq!(bits(expected.as_slice()), bits(y.as_slice()));
                }
                for j in 0..width {
                    reference.nonlocal().apply(x.column(j), &mut image).unwrap();
                    let scale = image.iter().map(|z| z.norm()).fold(0.0, f64::max);
                    for (a, e) in y.column(j).iter().zip(expected.column(j)) {
                        let relative = (a - e).norm() / scale;
                        worst = worst.max(relative);
                        assert!(
                            relative <= 1e-14,
                            "width {width} T={threads} band {j}: {relative:e}"
                        );
                    }
                }
            }
        }
        println!("P48C block vs per-band: max |dy| / max|V_nl x| = {worst:e}");
    }

    #[test]
    fn block_nonlocal_is_relative_per_entry() {
        // Per entry against |y_i| as well (y = T + V_loc + V_nl applied).
        let reference = hamiltonian(1, false);
        let h = hamiltonian(4, true);
        let n = reference.dimension();
        let x = block(n, 7);
        let mut expected = ComplexMatrix::zeros(n, 7).unwrap();
        let mut y = ComplexMatrix::zeros(n, 7).unwrap();
        reference.apply_block(&x, &mut expected).unwrap();
        h.apply_block(&x, &mut y).unwrap();
        let mut worst = 0.0_f64;
        for (a, e) in y.as_slice().iter().zip(expected.as_slice()) {
            if e.norm() > 0.0 {
                worst = worst.max((a - e).norm() / e.norm());
            }
        }
        println!("P48C per-entry relative max = {worst:e}");
        assert!(worst <= 1e-14, "{worst:e}");
    }

    #[test]
    fn block_nonlocal_rejects_nonfinite_and_reports_memory() {
        let h = hamiltonian(2, true);
        let n = h.dimension();
        let mut x = block(n, 5);
        let mut y = ComplexMatrix::zeros(n, 5).unwrap();
        x.column_mut(3)[2].re = f64::NAN;
        assert!(h.apply_block(&x, &mut y).is_err());
        let off = hamiltonian(2, false);
        assert!(!off.nonlocal().block_enabled());
        assert_eq!(off.nonlocal().block_bytes(), 0);
        let p: usize = h.nonlocal().atoms().iter().map(|a| a.columns().len()).sum();
        assert_eq!(h.nonlocal().block_bytes(), n * p * 16);
    }

    /// Operator with a dummy basis of `n` vectors and `atoms` x `channels`
    /// projector columns, packed copy not built.
    fn shaped(n: usize, atoms: usize, channels: usize) -> NonlocalOperator {
        let mut op = NonlocalOperator::from_columns(
            vec![
                GVector {
                    miller: [0; 3],
                    cartesian: [0.0; 3],
                    norm_squared: 0.0,
                };
                n
            ],
            (0..atoms)
                .map(|a| {
                    (
                        (0..channels).map(|c| vector(n, a * channels + c)).collect(),
                        vec![0.0; channels * channels],
                    )
                })
                .collect(),
            channels,
        );
        op.set_block(false);
        op
    }

    #[test]
    fn auto_gate_depends_only_on_shapes() {
        // 256 KiB = 16384 complex entries: n p = 16384 is the first gated shape.
        assert_eq!(NONLOCAL_BLOCK_GATE_BYTES, 262_144);
        assert!(nonlocal_block_gate(2048, 8));
        assert!(!nonlocal_block_gate(2047, 8));
        assert!(!nonlocal_block_gate(749, 8)); // si2, 30 Ry: 95,872 B
        assert!(nonlocal_block_gate(1495, 21)); // MgO, 80 Ry: 502,320 B
        assert!(!nonlocal_block_gate(0, 0));
        for (n, atoms, channels, expected) in [(2048, 2, 4, true), (2047, 2, 4, false)] {
            let mut op = shaped(n, atoms, channels);
            for mode in ["auto", "off", "on", "auto"] {
                op.set_block_mode(mode);
                let want = match mode {
                    "on" => true,
                    "off" => false,
                    _ => expected,
                };
                assert_eq!(op.block_enabled(), want, "n {n} mode {mode}");
            }
        }
        // The decision is made on the operator before any thread budget
        // exists and is unchanged by the Hamiltonian's band threads.
        for threads in [1, 2, 4, 8] {
            let mut h = hamiltonian(threads, false);
            let n = h.dimension();
            let p = h.nonlocal().projector_count();
            let expected = nonlocal_block_gate(n, p);
            assert!(!expected, "fixture must be below the gate (n {n}, p {p})");
            h.data.nonlocal.set_block_mode("auto");
            assert_eq!(h.nonlocal().block_enabled(), expected, "T={threads}");
        }
    }

    #[test]
    fn below_gate_auto_is_bit_identical_to_off() {
        for threads in [1, 2, 4, 8] {
            let off = hamiltonian(threads, false);
            let mut auto = hamiltonian(threads, false);
            auto.data.nonlocal.set_block_mode("auto");
            assert!(!auto.nonlocal().block_enabled());
            assert_eq!(auto.nonlocal().block_bytes(), 0);
            let n = off.dimension();
            for width in [1, 2, 7, 33, 64] {
                let x = block(n, width);
                let mut expected = ComplexMatrix::zeros(n, width).unwrap();
                let mut y = ComplexMatrix::zeros(n, width).unwrap();
                off.apply_block(&x, &mut expected).unwrap();
                auto.apply_block(&x, &mut y).unwrap();
                assert_eq!(
                    bits(expected.as_slice()),
                    bits(y.as_slice()),
                    "width {width} T={threads}"
                );
            }
        }
    }

    /// Mac observation only (dev08 decides): nonlocal of m bands, per-band
    /// `add` against the block panels; GFLOP/s of the block path counts
    /// 16 n p m real flops (two complex GEMMs).
    #[test]
    #[ignore = "cargo test --release -p dft-physics --lib nonlocal_block_microbench -- --ignored --nocapture"]
    fn nonlocal_block_microbench() {
        use std::{hint::black_box, time::Instant};
        println!("label,n,p,m,per_band_us,block_us,ratio,block_gflops,per_band_gflops");
        for (label, atoms, channels, n) in [
            ("si2-k30Ry", 2, 4, 749),
            ("mgo-40-class", 2, 13, 1495),
            ("si16-class", 16, 4, 5990),
            ("si64-class", 64, 4, 23960),
        ] {
            let mut op = NonlocalOperator::from_columns(
                vec![
                    GVector {
                        miller: [0; 3],
                        cartesian: [0.0; 3],
                        norm_squared: 0.0,
                    };
                    n
                ],
                (0..atoms)
                    .map(|a| {
                        (
                            (0..channels).map(|c| vector(n, a * channels + c)).collect(),
                            (0..channels * channels)
                                .map(|i| if i % (channels + 1) == 0 { 0.7 } else { 0.03 })
                                .collect(),
                        )
                    })
                    .collect(),
                channels,
            );
            op.set_block(true);
            let p = atoms * channels;
            let mut scratch = vec![Complex64::default(); op.block_scratch_len()];
            let mut small = vec![Complex64::default(); 2 * channels];
            for m in [4usize, 8, 16, 32] {
                let x: Vec<Complex64> = (0..m).flat_map(|j| vector(n, 500 + j)).collect();
                let mut y = vec![Complex64::default(); n * m];
                let reps = (2e8 / (16.0 * (n * p * m) as f64)).ceil() as usize;
                let mut times = [0.0; 2];
                for (mode, time) in times.iter_mut().enumerate() {
                    let mut samples = Vec::new();
                    for _ in 0..5 {
                        let start = Instant::now();
                        for _ in 0..reps {
                            if mode == 0 {
                                for j in 0..m {
                                    black_box(&op).add(
                                        &x[j * n..(j + 1) * n],
                                        &mut y[j * n..(j + 1) * n],
                                        &mut small,
                                    );
                                }
                            } else {
                                black_box(&op)
                                    .add_block_panel(&x, &mut y, m, &mut scratch)
                                    .unwrap();
                            }
                            black_box(&y);
                        }
                        samples.push(start.elapsed().as_secs_f64() * 1e6 / reps as f64);
                    }
                    samples.sort_by(f64::total_cmp);
                    *time = samples[2];
                }
                let flops = 16.0 * (n * p * m) as f64;
                println!(
                    "{label},{n},{p},{m},{:.2},{:.2},{:.2},{:.2},{:.2}",
                    times[0],
                    times[1],
                    times[0] / times[1],
                    flops / times[1] / 1e3,
                    flops / times[0] / 1e3
                );
            }
        }
    }
}

#[cfg(test)]
mod norm_check_tests {
    use super::*;

    /// GK18: the fast finite-norm test decides exactly as the two-hypot test.
    #[test]
    fn norm_doubles_finite_matches_the_hypot_test() {
        let exact =
            |z: &Complex64| finite(z) && z.norm().is_finite() && (2.0 * z.norm()).is_finite();
        let edge = [
            0.0,
            -0.0,
            1.0,
            -3.5e-300,
            1.123_558_209_288_947_4e307,
            8.9e307,
            8.99e307,
            1.2e308,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &a in &edge {
            for &b in &edge {
                for z in [
                    Complex64::new(a, b),
                    Complex64::new(-a, b),
                    Complex64::new(b, -a),
                ] {
                    assert_eq!(norm_doubles_finite(&z), exact(&z), "{z:?}");
                }
            }
        }
    }
}

#[cfg(test)]
mod phase_validation_tests {
    use super::*;
    use dft_numerics::switches::{RunConfig, RunCounter as C};
    use dft_units::Hartree;
    use dft_upf::radial::RadialEvenRule;

    fn pseudo(ls: &[usize], n: usize) -> dft_upf::Pseudopotential {
        pseudo_scaled(ls, n, 1.0)
    }
    fn pseudo_scaled(ls: &[usize], n: usize, scale: f64) -> dft_upf::Pseudopotential {
        let a = |f: &dyn Fn(f64) -> f64| {
            (0..n)
                .map(|i| format!("{:.17e}", f(i as f64 * 0.15)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut beta = String::new();
        for (j, &l) in ls.iter().enumerate() {
            let i = j + 1;
            beta.push_str(&format!("<PP_BETA.{i} index=\"{i}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{n}\">{}</PP_BETA.{i}>",a(&|r| scale*r.powi(l as i32+1)*(-r*r/(1.+j as f64*0.1)).exp())));
        }
        let dij = (0..ls.len())
            .flat_map(|i| {
                (0..ls.len()).map(move |j| {
                    if i == j {
                        1. + i as f64 * 0.1
                    } else if ls[i] == ls[j] {
                        0.2
                    } else {
                        0.
                    }
                })
            })
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        dft_upf::parse_upf(&format!(r#"<UPF version="2.0.1"><PP_INFO>Synthetic R3 fixture</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="4" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="3" l_max_rho="0" l_local="-1" mesh_size="{n}" number_of_wfc="0" number_of_proj="{}"/>
<PP_MESH dx="0.15" mesh="{n}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>{dij}</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,ls.len(),a(&|r|r),a(&|_|0.15),a(&|r| -2.0 / (1.0 + r)),a(&|_|0.)).replace("<PP_NONLOCAL><PP_DIJ></PP_DIJ></PP_NONLOCAL>", "<PP_NONLOCAL/>")).unwrap()
    }

    fn config(fast: bool, timed: bool) -> RunConfig {
        RunConfig::from_pairs(&[
            ("phase_validate", if fast { "on" } else { "off" }),
            ("phase_profile", if timed { "on" } else { "off" }),
        ])
        .unwrap()
    }
    /// GK1B: rows-only factors give the owned table and owned projector rows
    /// of `new_owned_with_rule` bit for bit, never build the full table, and
    /// refuse rows they do not hold.
    #[test]
    fn rows_only_owned_tables_are_bit_identical() {
        let pp = pseudo_scaled(&[0, 1, 1, 2, 3], 41, 1.);
        let pq = pseudo_scaled(&[0, 2], 37, 0.7);
        let pa = [[0.2, 0.3, 0.4], [1.2, -0.4, 0.7]];
        let pb = [[3.1, 2.2, -0.9]];
        let species = [
            Species {
                potential: &pp,
                positions_bohr: &pa,
            },
            Species {
                potential: &pq,
                positions_bohr: &pb,
            },
        ];
        let cell = Cell::from_user_rows_bohr([[6., 0., 0.], [1., 5., 0.], [0.3, 0.2, 7.]]).unwrap();
        for k in [[0.; 3], [0.25, 0., 0.], [0.13, -0.21, 0.07]] {
            let basis = PlaneWaveBasis::at_k(&cell, Hartree(2.), k).unwrap();
            let n = basis.momenta().len();
            for rule in [
                RadialEvenRule::Simpson3_8,
                RadialEvenRule::SimpsonQuadraticEnd,
            ] {
                for ranks in [1, 3] {
                    for rank in 0..ranks {
                        let indices: Vec<_> = (rank..n).step_by(ranks).collect();
                        let v = cell.volume_bohr3();
                        let a = NonlocalOperator::new_owned_with_rule(
                            &basis, v, &species, rule, &indices,
                        )
                        .unwrap();
                        let b = NonlocalOperator::new_owned_rows_only_with_rule(
                            &basis, v, &species, rule, &indices,
                        )
                        .unwrap();
                        assert_eq!(bits(&a.table.owned), bits(&b.table.owned));
                        assert_eq!(a.projector_count(), b.projector_count());
                        for (x, y) in a.atoms.iter().zip(&b.atoms) {
                            assert_eq!(x.coupling, y.coupling);
                        }
                        assert_eq!(
                            bits(&a.projector_rows(&indices).unwrap()),
                            bits(&b.projector_rows(&indices).unwrap())
                        );
                        assert!(b.table.full.get().is_none());
                        if ranks > 1 {
                            let other = (rank + 1) % ranks;
                            assert!(matches!(
                                b.projector_rows(&[other]),
                                Err(HamiltonianError::Shape)
                            ));
                        }
                    }
                }
            }
        }
    }
    /// GK16: the selected-row factors (one harmonic per distinct (l, m) per
    /// row, hoisted prefactors) equal the eager constructor's per-channel
    /// formula bit for bit, with repeated l among the projectors.
    #[test]
    fn selected_factors_match_eager_per_channel_formula() {
        let pp = pseudo_scaled(&[0, 1, 1, 2, 3, 2], 41, 1.);
        let pq = pseudo_scaled(&[0, 2, 0], 37, 0.7);
        let pa = [[0.2, 0.3, 0.4], [1.2, -0.4, 0.7]];
        let pb = [[3.1, 2.2, -0.9]];
        let species = [
            Species {
                potential: &pp,
                positions_bohr: &pa,
            },
            Species {
                potential: &pq,
                positions_bohr: &pb,
            },
        ];
        let cell = Cell::from_user_rows_bohr([[6., 0., 0.], [1., 5., 0.], [0.3, 0.2, 7.]]).unwrap();
        for k in [[0.; 3], [0.25, 0., 0.], [0.13, -0.21, 0.07]] {
            let basis = PlaneWaveBasis::at_k(&cell, Hartree(2.), k).unwrap();
            let all: Vec<_> = (0..basis.momenta().len()).collect();
            let v = cell.volume_bohr3();
            let eager = NonlocalOperator::new(&basis, v, &species).unwrap();
            for build in [
                NonlocalOperator::new_owned_with_rule,
                NonlocalOperator::new_owned_rows_only_with_rule,
            ] {
                let selected =
                    build(&basis, v, &species, RadialEvenRule::Simpson3_8, &all).unwrap();
                assert_eq!(
                    bits(&eager.projector_rows(&all).unwrap()),
                    bits(&selected.projector_rows(&all).unwrap())
                );
            }
        }
    }
    #[test]
    fn init_profile_preserves_owned_and_eager_projectors() {
        let pp = pseudo_scaled(&[0, 1, 1, 2, 3], 41, 1.);
        let positions = [[0.2, 0.3, 0.4], [1.2, -0.4, 0.7]];
        let species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];
        let mut compared = 0;
        for rows in [
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [[6., 0., 0.], [1., 5., 0.], [0.3, 0.2, 7.]],
            [[5., 0., 0.], [0., 5., 0.], [0., 0., 12.]],
            [[4., 0., 0.], [0., 8., 0.], [0., 0., 5.]],
        ] {
            let cell = Cell::from_user_rows_bohr(rows).unwrap();
            for k in [[0.; 3], [0.13, -0.21, 0.07]] {
                let basis = PlaneWaveBasis::at_k(&cell, Hartree(0.7), k).unwrap();
                for rule in [
                    RadialEvenRule::Simpson3_8,
                    RadialEvenRule::SimpsonQuadraticEnd,
                ] {
                    for ranks in [1, 2, 4] {
                        for rank in 0..ranks {
                            let indices: Vec<_> =
                                (rank..basis.momenta().len()).step_by(ranks).collect();
                            let build = |enabled, timed, owned| {
                                let run = RunConfig::from_pairs(&[
                                    ("init_profile", if enabled { "on" } else { "off" }),
                                    ("stage_timers", if timed { "on" } else { "off" }),
                                ])
                                .unwrap();
                                let _scope = run.enter();
                                let op = if owned {
                                    NonlocalOperator::new_owned_with_rule(
                                        &basis,
                                        cell.volume_bohr3(),
                                        &species,
                                        rule,
                                        &indices,
                                    )
                                } else {
                                    NonlocalOperator::new_with_rule(
                                        &basis,
                                        cell.volume_bohr3(),
                                        &species,
                                        rule,
                                    )
                                }
                                .unwrap();
                                (op, run)
                            };
                            for owned in [false, true] {
                                let (reference, off) = build(false, false, owned);
                                for timed in [false, true] {
                                    let (op, run) = build(true, timed, owned);
                                    assert_eq!(bits(&reference.table.owned), bits(&op.table.owned));
                                    assert_eq!(op.full_table_built(), !owned);
                                    let counters = run.counters();
                                    assert_eq!(counters[C::InitProjectorsCalls as usize], 1);
                                    assert_eq!(counters[C::InitFactorsCalls as usize], 1);
                                    assert_eq!(
                                        counters[C::InitOwnedConstructors as usize],
                                        u64::from(owned)
                                    );
                                    let rows = if owned {
                                        indices.len()
                                    } else {
                                        basis.momenta().len()
                                    };
                                    assert_eq!(
                                        counters[C::InitProjectorPhasePairs as usize],
                                        (2 * rows) as u64
                                    );
                                    assert_eq!(
                                        counters[C::InitProjectorBytes as usize],
                                        (rows * op.projector_count() * 16) as u64
                                    );
                                    assert_eq!(
                                        counters[C::InitProjectorsNanos as usize] > 0,
                                        timed
                                    );
                                    assert_eq!(bits(&reference.table), bits(&op.table));
                                    // Lazy materialization is outside the constructor instrumentation.
                                    assert_eq!(
                                        &run.counters()[C::InitPreflightCalls as usize..],
                                        &counters[C::InitPreflightCalls as usize..]
                                    );
                                    compared += 1;
                                }
                                assert!(
                                    off.counters()[C::InitPreflightCalls as usize..]
                                        .iter()
                                        .all(|&n| n == 0)
                                );
                            }
                        }
                    }
                }
            }
        }
        println!("INIT profile: {compared} owned/eager constructor comparisons bit-identical");
    }
    fn bits(v: &[Complex64]) -> Vec<(u64, u64)> {
        v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    }
    // Independent copy of the pre-change loop, including its empty-set and
    // intermediate-overflow behavior (mathematical cancellation is insufficient).
    fn original(g: &[GVector], positions: &[[f64; 3]]) -> Result<(), HamiltonianError> {
        for &r in positions {
            for g in g {
                let argument: f64 = g.cartesian.iter().zip(r).map(|(a, b)| a * b).sum();
                if !argument.is_finite() || r.iter().any(|v| !v.is_finite()) {
                    return Err(HamiltonianError::NonFinite);
                }
            }
        }
        Ok(())
    }
    #[test]
    fn phase_validation_range_and_original_errors() {
        let bound = 2.0_f64.powi(500);
        let above = f64::from_bits(bound.to_bits() + 1);
        let mut cases = vec![
            ([0., -0., 0.], [-0., 0., -0.], true, true),
            ([bound; 3], [bound; 3], true, true),
            ([above, 0., 0.], [1., 0., 0.], true, false),
            ([1., 0., 0.], [above, 0., 0.], true, false),
            ([1e-200; 3], [1e200; 3], true, false),
            ([1e200; 3], [1e-200; 3], true, false),
            ([1., -1., 0.], [f64::MAX; 3], true, false),
            ([f64::MAX, -f64::MAX, 0.], [1.; 3], true, false),
            ([f64::MAX; 3], [0.; 3], true, false),
            ([2., -2., 0.], [f64::MAX; 3], false, false),
            ([f64::MAX; 3], [1.; 3], false, false),
            ([bound, -bound, bound], [bound; 3], true, true),
        ];
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for axis in 0..3 {
                let mut v = [1.; 3];
                v[axis] = value;
                cases.push((v, [1.; 3], false, false));
                cases.push(([1.; 3], v, false, false));
            }
        }
        for (g, r, valid, accepted) in cases {
            let momenta = vec![GVector {
                miller: [0; 3],
                cartesian: g,
                norm_squared: 0.,
            }];
            assert_eq!(original(&momenta, &[r]).is_ok(), valid);
            for fast in [false, true] {
                let run = config(fast, false);
                let _scope = run.enter();
                let mut validation = PhaseValidation::new();
                let result = validation.validate(&momenta, &[r]);
                assert_eq!(
                    result.as_ref().err().map(ToString::to_string),
                    original(&momenta, &[r])
                        .as_ref()
                        .err()
                        .map(ToString::to_string)
                );
                assert_eq!(validation.accepts, u64::from(fast && accepted));
                assert_eq!(validation.fallbacks, u64::from(fast && !accepted));
                assert_eq!(validation.pairs, u64::from(!fast || !accepted));
                if valid {
                    let recipe = ProjectorRecipe {
                        momenta: momenta.clone(),
                        atoms: vec![ProjectorRecipeAtom {
                            factors: Arc::new(vec![vec![Complex64::new(0.3, -0.2)]]),
                            position: r,
                        }],
                        local: None,
                    };
                    let expected = Complex64::new(0.3, -0.2) * phase(g, r).unwrap();
                    assert_eq!(bits(&recipe.rows(&[0])), bits(&[expected]));
                }
                drop(validation);
                assert_eq!(run.counters()[C::PhaseValidateNanos as usize], 0);
            }
        }
        // Preserve the old vacuous acceptance, even for invalid unused data.
        let run = config(true, false);
        let _scope = run.enter();
        assert!(
            PhaseValidation::new()
                .validate(&[], &[[f64::NAN; 3]])
                .is_ok()
        );
        let g = [GVector {
            miller: [0; 3],
            cartesian: [f64::NAN; 3],
            norm_squared: 0.,
        }];
        assert!(PhaseValidation::new().validate(&g, &[]).is_ok());
        // A failure counts the actual prefix, including the offending pair.
        let g = [GVector {
            miller: [0; 3],
            cartesian: [1.; 3],
            norm_squared: 3.,
        }];
        let mut v = PhaseValidation::new();
        assert!(v.validate(&g, &[[0.; 3], [f64::NAN; 3]]).is_err());
        assert_eq!(v.pairs, 2);
    }

    #[test]
    fn phase_validation_constructor_bits_errors_and_lazy_table() {
        let pp = pseudo(&[0, 1, 1], 41);
        let qq = pseudo(&[0, 2], 41);
        let local = pseudo(&[], 41);
        let mut compared = 0;
        for rows in [
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [[6., 0.4, 0.2], [1., 7., 0.3], [0.5, 0.7, 8.]],
            [[4., 0., 0.], [0., 5., 0.], [0., 0., 14.]],
            [[7., 0., 0.], [0., 8., 0.], [0.3, 0., 18.]],
        ] {
            let cell = Cell::from_user_rows_bohr(rows).unwrap();
            for k in [[0.; 3], [0.25, -0.125, 0.375]] {
                let basis = PlaneWaveBasis::at_k(&cell, Hartree(0.6), k).unwrap();
                for rule in [
                    RadialEvenRule::Simpson3_8,
                    RadialEvenRule::SimpsonQuadraticEnd,
                ] {
                    for special in [
                        [-0., 0., -0.],
                        [1e160, -1e160, 1e160],
                        [f64::NAN, 0., 0.],
                        [f64::INFINITY, 0., 0.],
                        [f64::MAX; 3],
                    ] {
                        let positions = [[0.1, 0.2, 0.3], special];
                        let species = [
                            Species {
                                potential: &pp,
                                positions_bohr: &positions,
                            },
                            Species {
                                potential: &qq,
                                positions_bohr: &[[0.2, 0.4, 0.7]],
                            },
                            Species {
                                potential: &local,
                                positions_bohr: &[[-0., 0., -0.]],
                            },
                        ];
                        // Empty and sparse selections must still validate all rows.
                        for indices in [vec![], (0..basis.momenta().len()).step_by(3).collect()] {
                            let build = |fast| {
                                let run = config(fast, false);
                                let _scope = run.enter();
                                (
                                    NonlocalOperator::new_owned_with_rule(
                                        &basis,
                                        cell.volume_bohr3(),
                                        &species,
                                        rule,
                                        &indices,
                                    ),
                                    run,
                                )
                            };
                            let (a, ra) = build(false);
                            let (b, rb) = build(true);
                            match (a, b) {
                                (Ok(a), Ok(b)) => {
                                    assert!(
                                        a.table.full.get().is_none()
                                            && b.table.full.get().is_none()
                                    );
                                    assert_eq!(bits(&a.table.owned), bits(&b.table.owned));
                                    assert_eq!(
                                        a.atoms.iter().map(|a| &a.coupling).collect::<Vec<_>>(),
                                        b.atoms.iter().map(|a| &a.coupling).collect::<Vec<_>>()
                                    );
                                    assert_eq!(ra.counters()[C::StatesFullBuilds as usize], 0);
                                    assert_eq!(rb.counters()[C::StatesFullBuilds as usize], 0);
                                    let full_a: &[Complex64] = &a.table;
                                    let full_b: &[Complex64] = &b.table;
                                    assert_eq!(bits(full_a), bits(full_b));
                                    compared += full_a.len();
                                    assert_eq!(ra.counters()[C::StatesFullBuilds as usize], 1);
                                    assert_eq!(rb.counters()[C::StatesFullBuilds as usize], 1);
                                    assert_eq!(bits(&b.table), bits(full_b));
                                    assert_eq!(rb.counters()[C::StatesFullBuilds as usize], 1);
                                }
                                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                                _ => panic!("different validation verdicts"),
                            }
                        }
                    }
                }
            }
        }
        println!("phase validation: {compared} complex coefficients bit-identical");
    }

    #[test]
    fn phase_validation_preserves_prior_constructor_errors() {
        let pp = pseudo_scaled(&[0], 41, 1e155);
        let cell = Cell::from_user_rows_bohr([[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]).unwrap();
        let basis = PlaneWaveBasis::new(&cell, Hartree(0.6)).unwrap();
        let species = [Species {
            potential: &pp,
            positions_bohr: &[[f64::NAN, 0., 0.]],
        }];
        for fast in [false, true] {
            let run = config(fast, false);
            let _scope = run.enter();
            // Shape precedes volume; volume precedes factors and positions.
            let build = |vol, indices: &[usize]| {
                NonlocalOperator::new_owned_with_rule(
                    &basis,
                    vol,
                    &species,
                    RadialEvenRule::Simpson3_8,
                    indices,
                )
            };
            assert!(matches!(
                build(0., &[basis.momenta().len()]),
                Err(HamiltonianError::Shape)
            ));
            assert!(matches!(build(0., &[]), Err(HamiltonianError::Volume)));
            // Overflowing factors must still be rejected, even with no
            // selected rows. This happens before phase validation.
            assert!(matches!(
                build(1e-310, &[]),
                Err(HamiltonianError::NonFinite)
            ));
            assert_eq!(run.counters()[C::PhaseValidateCalls as usize], 0);
        }
    }

    #[test]
    #[ignore = "DFT_SI_UPF=/external/Si.upf cargo test --release -p dft-physics --lib phase_validation_si64 -- --ignored --nocapture --test-threads=1"]
    fn phase_validation_si64() {
        let path = std::env::var("DFT_SI_UPF").expect("external Si UPF required");
        let pp = dft_upf::parse_upf(&std::fs::read_to_string(path).unwrap()).unwrap();
        let a = 20.522425713435865;
        let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., a]]).unwrap();
        let base = [
            [0., 0., 0.],
            [0., 0.5, 0.5],
            [0.5, 0., 0.5],
            [0.5, 0.5, 0.],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ];
        let mut positions = Vec::new();
        for x in 0..2 {
            for y in 0..2 {
                for z in 0..2 {
                    for p in base {
                        positions.push(cell.fractional_to_cartesian_bohr([
                            (p[0] + x as f64) / 2.,
                            (p[1] + y as f64) / 2.,
                            (p[2] + z as f64) / 2.,
                        ]));
                    }
                }
            }
        }
        let species = [Species {
            potential: &pp,
            positions_bohr: &positions,
        }];
        let bases: Vec<_> = [15., 7.5]
            .into_iter()
            .map(|e| PlaneWaveBasis::new(&cell, Hartree(e)).unwrap())
            .collect();
        assert_eq!(
            bases.iter().map(|b| b.momenta().len()).collect::<Vec<_>>(),
            [23871, 8409]
        );
        let mode = std::env::var("PHASE_VALIDATE_BENCH").unwrap_or_else(|_| "off".into());
        // Full-owned selection for the constructor-only one-thread experiment.
        // Index creation, file parsing and bases are outside constructor wall.
        let indices: Vec<Vec<_>> = bases
            .iter()
            .map(|b| (0..b.momenta().len()).collect())
            .collect();
        let modes = if mode == "cross" {
            vec!["off", "off", "on", "on", "off"]
        } else {
            vec![mode.as_str()]
        };
        let runs: Vec<_> = modes
            .iter()
            .map(|m| {
                RunConfig::from_pairs(&[("phase_validate", m), ("phase_profile", "on")]).unwrap()
            })
            .collect();
        for sample in 0..13 {
            for (arm, (&mode, &run)) in modes.iter().zip(&runs).enumerate() {
                let _scope = run.enter();
                let before = run.counters();
                let start = std::time::Instant::now();
                for (basis, indices) in bases.iter().zip(&indices) {
                    let op = NonlocalOperator::new_owned_with_rule(
                        basis,
                        cell.volume_bohr3(),
                        &species,
                        RadialEvenRule::Simpson3_8,
                        indices,
                    )
                    .unwrap();
                    assert!(op.table.full.get().is_none());
                    std::hint::black_box(op);
                }
                let wall = start.elapsed().as_secs_f64();
                let after = run.counters();
                let delta = |c: C| after[c as usize] - before[c as usize];
                println!(
                    "PHASE_VALIDATE sample={sample} arm={arm} mode={mode} constructors={} calls={} pairs={} fast={} fallback={} seconds={:.9} constructor_seconds={wall:.9}",
                    delta(C::PhaseValidateConstructors),
                    delta(C::PhaseValidateCalls),
                    delta(C::PhaseValidatePairs),
                    delta(C::PhaseValidateFast),
                    delta(C::PhaseValidateFallbacks),
                    delta(C::PhaseValidateNanos) as f64 * 1e-9
                );
            }
        }
    }
}
