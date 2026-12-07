//! Exact per-k X/HX/potential cache. Verification borrows without publishing.
use super::{kept_hx::Report, numerical};
use crate::{
    model::ScfError,
    refstart::{KStartState, StartHx},
};
use dft_mpi::Collective;
use dft_numerics::linalg::ComplexMatrix;
use dft_physics::{data::Complex64, distributed_complex::DistributedComplexHamiltonian};
use std::sync::{Arc, Weak};

/// Exact bit-for-bit equality over IEEE-754 `Complex64` entries (including
/// signed zero and NaN payloads). Never uses a hash.
pub(super) fn exact_matrix_bits_eq(a: &ComplexMatrix, b: &ComplexMatrix) -> bool {
    a.rows() == b.rows()
        && a.cols() == b.cols()
        && a.as_slice()
            .iter()
            .zip(b.as_slice())
            .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

/// Proof of the `X` matrix for which a cached `H X` was computed:
/// - `Immutable(Weak<ComplexMatrix>)`: zero-copy proof that `X` is the exact
///   same immutable `Arc<ComplexMatrix>` allocation still held by the caller.
///   Because `ComplexMatrix` has no interior mutability and `Weak` prevents
///   `Arc::get_mut` and control-block reuse (ABA), a live `upgrade()` +
///   `Arc::ptr_eq` guarantees identical immutable bits with zero extra memory.
/// - `Exact(ComplexMatrix)`: exact bit-for-bit fallback copy, used only if a
///   restored checkpoint carried an `X` distinct from `state.orbitals.0[k]`.
enum KeptX {
    Immutable(Weak<ComplexMatrix>),
    Exact(ComplexMatrix),
}

impl KeptX {
    fn matches(&self, x: &Arc<ComplexMatrix>) -> bool {
        match self {
            Self::Immutable(weak) => weak.upgrade().is_some_and(|kept| Arc::ptr_eq(&kept, x)),
            Self::Exact(stored) => exact_matrix_bits_eq(stored, x),
        }
    }
}

struct Entry {
    identity: Arc<()>,
    epoch: u64,
    x: KeptX,
    hx: ComplexMatrix,
    potential: Arc<[f64]>,
    /// GK17: leading columns of x whose real-space planes are in `slabs[k]`
    /// (stored by the density pass of the map that produced x); 0 = none.
    slab_bands: usize,
}
pub(super) struct KeptHx {
    enabled: bool,
    preserve: bool,
    entries: Vec<Option<Entry>>,
    hits: usize,
    columns: usize,
    /// GK17 `K_KEPT_SLABS`: per-rank slab budget in bytes (None = off).
    slab_budget: Option<usize>,
    /// Per k: planes of the leading bands of the entry's x (operator layout).
    slabs: Vec<Vec<Complex64>>,
    slab_high: usize,
}
impl KeptHx {
    pub fn new(enabled: bool) -> Self {
        use dft_numerics::switches::{Id, number, on};
        let slab_budget = on(Id::K_KEPT_SLABS).then(|| {
            number(Id::K_KEPT_SLAB_MB).map_or(0, |mb| (mb as usize).saturating_mul(1 << 20))
        });
        Self {
            enabled,
            preserve: false,
            entries: Vec::new(),
            hits: 0,
            columns: 0,
            slab_budget,
            slabs: Vec::new(),
            slab_high: 0,
        }
    }
    /// GK17: slab sink for the density pass of k: the buffer and the number of
    /// leading bands to keep. `band_bytes` must be the same on every rank that
    /// shares the k solve (the caller passes 16 x grid points / ranks rounded
    /// up), and `local_k` the k count of this rank, so the band count (which
    /// decides the transforms, hence the collectives, of the next update) is
    /// rank-independent. Nothing is kept while verification borrows the cache.
    pub fn slab_sink(
        &mut self,
        k: usize,
        local_k: usize,
        bands: usize,
        band_bytes: usize,
        plane_points: usize,
    ) -> (&mut [Complex64], usize) {
        let keep = match self.slab_budget {
            Some(budget) if self.enabled && !self.preserve && band_bytes > 0 => {
                bands.min(budget / local_k.max(1) / band_bytes)
            }
            _ => 0,
        };
        if self.slabs.len() <= k {
            self.slabs.resize_with(k + 1, Vec::new);
        }
        let store = &mut self.slabs[k];
        store.resize(keep * plane_points, Complex64::default());
        let held: usize = self.slabs.iter().map(|v| 16 * v.len()).sum();
        self.slab_high = self.slab_high.max(held);
        (&mut self.slabs[k][..], keep)
    }
    /// `retain` for an x whose leading `slab_bands` planes the density pass
    /// just stored through [`Self::slab_sink`] for the same k.
    pub fn retain_with_slabs(
        &mut self,
        k: usize,
        state: &KStartState,
        x: &Arc<ComplexMatrix>,
        hx: ComplexMatrix,
        potential: Arc<[f64]>,
        slab_bands: usize,
    ) {
        self.retain(k, state, x, hx, potential);
        if let Some(Some(e)) = self.entries.get_mut(k) {
            e.slab_bands = slab_bands;
        }
    }
    /// GF1: the density pass of the spin/FD map stored the leading
    /// `slab_bands` planes of k's retained x (retained before the density).
    pub fn mark_slabs(&mut self, k: usize, slab_bands: usize) {
        if let Some(Some(e)) = self.entries.get_mut(k) {
            e.slab_bands = slab_bands;
        }
    }
    pub fn preserve_input(&mut self, p: bool) {
        self.preserve = p;
    }
    pub fn invalidate(&mut self) {
        for e in &mut self.entries {
            *e = None;
        }
    }
    pub fn release_storage(&mut self) {
        self.entries.clear();
        self.slabs.clear();
    }
    pub fn prepare<K: Collective>(
        &mut self,
        k: usize,
        comm: &K,
        op: &mut DistributedComplexHamiltonian,
        x: &Arc<ComplexMatrix>,
        potential: &Arc<[f64]>,
    ) -> Result<Option<ComplexMatrix>, ScfError> {
        if !self.enabled {
            return Ok(None);
        }
        if self.entries.len() <= k {
            self.entries.resize_with(k + 1, || None);
        }
        let old = self.entries[k].take();
        let hit = old.as_ref().is_some_and(|e| {
            Arc::ptr_eq(&e.identity, &op.identity())
                && op.owned_epoch().is_some_and(|v| v > e.epoch)
                && op.owned_potential_ptr_eq(potential)
                && e.potential.len() == potential.len()
                && e.hx.rows() == x.rows()
                && e.hx.cols() == x.cols()
                && e.x.matches(x)
        });
        let delta: Vec<_> = match (&old, hit) {
            (Some(e), true) => potential
                .iter()
                .zip(e.potential.iter())
                .map(|(a, b)| a - b)
                .collect(),
            _ => Vec::new(),
        };
        // The zero-change count (GK10B redo on the same potential) rides in
        // the same sum as the miss count.
        let local_nonzero = f64::from(delta.iter().any(|d| *d != 0.));
        let mut flags = [0.; 2];
        comm.tree_sum_f64(&[f64::from(!hit), local_nonzero], &mut flags)
            .map_err(numerical)?;
        if flags[0] != 0. {
            return Ok(None);
        }
        let e = old.expect("global hit");
        let slab_bands = e.slab_bands;
        let mut hx = if self.preserve {
            let hx = e.hx.clone();
            self.entries[k] = Some(e);
            hx
        } else {
            e.hx
        };
        // A zero change on every rank adds nothing: skip its transforms.
        if flags[1] != 0. {
            // GK17: the planes stored with this exact x skip the inverse
            // transform of the leading bands (same bits; rank-independent
            // band count, see `slab_sink`).
            let kept = slab_bands;
            if kept > 0
                && op.kept_planes_exact()
                && self.slabs.get(k).is_some_and(|v| !v.is_empty())
            {
                op.add_local_change_kept(comm, x, &delta, &mut hx, &self.slabs[k], kept)
                    .map_err(numerical)?;
            } else {
                op.add_local_change(comm, x, &delta, &mut hx)
                    .map_err(numerical)?;
            }
        }
        self.hits += 1;
        self.columns += x.cols();
        Ok(Some(hx))
    }
    pub fn retain(
        &mut self,
        k: usize,
        state: &KStartState,
        x: &Arc<ComplexMatrix>,
        hx: ComplexMatrix,
        potential: Arc<[f64]>,
    ) {
        if !self.enabled || self.preserve {
            return;
        }
        let op = &state.blocks[k].operator;
        let Some(epoch) = op.owned_epoch() else {
            return;
        };
        if !op.owned_potential_ptr_eq(&potential) || hx.rows() != x.rows() || hx.cols() != x.cols()
        {
            return;
        }
        if self.entries.len() <= k {
            self.entries.resize_with(k + 1, || None);
        }
        self.entries[k] = Some(Entry {
            identity: op.identity(),
            epoch,
            x: KeptX::Immutable(Arc::downgrade(x)),
            hx,
            potential,
            slab_bands: 0,
        });
    }
    /// Seed `KeptHx` from a `refstart::StartHx` only when `state.orbitals.0[k]`
    /// is still the exact same immutable `Arc<ComplexMatrix>` buffer and the
    /// operator still holds the exact same identity, epoch, and potential.
    pub fn retain_start_hx(&mut self, k: usize, state: &KStartState, start: StartHx) {
        if !self.enabled || self.preserve {
            return;
        }
        let Some(block) = state.blocks.get(k) else {
            return;
        };
        let Some(current_x) = state.orbitals.0.get(k) else {
            return;
        };
        let op = &block.operator;
        let valid = Arc::ptr_eq(&start.identity, &op.identity())
            && op.owned_epoch() == Some(start.epoch)
            && op.owned_potential_ptr_eq(&start.potential)
            && start
                .x
                .upgrade()
                .is_some_and(|kept| Arc::ptr_eq(&kept, current_x))
            && start.hx.rows() == current_x.rows()
            && start.hx.cols() == current_x.cols();
        if !valid {
            return;
        }
        if self.entries.len() <= k {
            self.entries.resize_with(k + 1, || None);
        }
        self.entries[k] = Some(Entry {
            identity: start.identity,
            epoch: start.epoch,
            x: KeptX::Immutable(start.x),
            hx: start.hx,
            potential: start.potential,
            slab_bands: 0,
        });
    }
    pub fn report<K: Collective>(&self, comm: &K) -> Result<Report, ScfError> {
        Ok(Report {
            cache_hits: self.hits,
            full_h_starting_columns_replaced: self.columns,
            delta_v_columns: self.columns,
            // GK17: this rank's own high-water (other ranks' slots stay 0;
            // no collective is spent on a report field).
            retained_slab_bytes_per_rank: (0..comm.size())
                .map(|r| if r == comm.rank() { self.slab_high } else { 0 })
                .collect(),
        })
    }
}

impl KeptHx {
    pub(super) fn checkpoint(
        &mut self,
        io: &mut super::checkpoint::Exchange<'_>,
        state: &KStartState,
    ) -> Result<(), ScfError> {
        use super::checkpoint::invalid;
        io.same(&self.enabled)?;
        io.value(&mut self.preserve)?;
        if self.preserve {
            return Err(invalid("k HX capture during verification"));
        }
        let mut data = if io.loading() {
            Vec::new()
        } else {
            self.entries
                .iter()
                .enumerate()
                .map(|(k, e)| {
                    e.as_ref().and_then(|e| {
                        let x_clone = match &e.x {
                            KeptX::Immutable(weak) => {
                                let x = state.orbitals.0.get(k)?;
                                weak.upgrade()
                                    .is_some_and(|kept| Arc::ptr_eq(&kept, x))
                                    .then(|| (**x).clone())?
                            }
                            KeptX::Exact(stored) => stored.clone(),
                        };
                        Some((x_clone, e.hx.clone(), (e.potential.to_vec(), e.epoch)))
                    })
                })
                .collect()
        };
        io.value(&mut data)?;
        if data.len() > state.blocks.len() {
            return Err(invalid("k HX block count"));
        }
        if io.loading() {
            self.entries.clear();
        }
        for (k, entry) in data.into_iter().enumerate() {
            let op = &state.blocks[k].operator;
            let restored = if let Some((x, hx, (potential, epoch))) = entry {
                let bands = state.orbitals.0[k].cols();
                if x.rows() != op.local_rows().len()
                    || x.cols() != bands
                    || hx.rows() != x.rows()
                    || hx.cols() != bands
                    || potential.len() != op.plane_points()
                    || x.as_slice()
                        .iter()
                        .chain(hx.as_slice())
                        .any(|v| !v.re.is_finite() || !v.im.is_finite())
                {
                    return Err(invalid("k HX shape/values"));
                }
                io.finite(&potential)?;
                let kept_x = if exact_matrix_bits_eq(&x, &state.orbitals.0[k]) {
                    KeptX::Immutable(Arc::downgrade(&state.orbitals.0[k]))
                } else {
                    KeptX::Exact(x)
                };
                Some(Entry {
                    identity: op.identity(),
                    x: kept_x,
                    hx,
                    potential: Arc::from(potential),
                    epoch,
                    // Planes are not checkpointed: the restarted map runs
                    // both transforms (same bits).
                    slab_bands: 0,
                })
            } else {
                None
            };
            if io.loading() {
                self.entries.push(restored);
            }
        }
        io.value(&mut self.hits)?;
        io.value(&mut self.columns)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refscf::metric::Serial;
    use crate::{
        GammaReal, ScfOptions, SpeciesPotential, Verification,
        refstart::{StartInput, extend_k_orbitals, start_kpoints},
    };
    use dft_geometry::{Atom, Cell, kpoints::KPoint};

    fn synthetic_upf() -> dft_upf::Pseudopotential {
        let n = 41usize;
        let fmt = |f: &dyn Fn(f64) -> f64| -> String {
            (0..n)
                .map(|i| format!("{:.17e}", f(i as f64 * 0.15)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let beta = format!(
            "<PP_BETA.1 index=\"1\" angular_momentum=\"0\" cutoff_radius=\"6\" cutoff_radius_index=\"{n}\">{}</PP_BETA.1>",
            fmt(&|r| r * (-r * r).exp())
        );
        let wfc = format!(
            "<PP_CHI.1 index=\"1\" label=\"1S\" l=\"0\" occupation=\"2.0\">{}</PP_CHI.1>",
            fmt(&|r| r * (-0.8 * r).exp())
        );
        dft_upf::parse_upf(&format!(
            r#"<UPF version="2.0.1"><PP_INFO>Synthetic k_kept fixture</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="2" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="0" l_max_rho="0" l_local="-1" mesh_size="{n}" number_of_wfc="1" number_of_proj="1"/>
<PP_MESH dx="0.15" mesh="{n}" xmin="0" rmax="6" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta}<PP_DIJ>0.5</PP_DIJ></PP_NONLOCAL><PP_PSWFC>{wfc}</PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
            fmt(&|r| r),
            fmt(&|_| 0.15),
            fmt(&|r| -2.0 / (1.0 + r)),
            fmt(&|r| 2.0 * r * r * (-1.5 * r).exp()),
        ))
        .unwrap()
    }

    fn test_state(bands: usize) -> (KStartState, Arc<[f64]>, Arc<[f64]>, ComplexMatrix) {
        let cell = Cell::from_user_rows_bohr([[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]).unwrap();
        let atoms = [Atom::new("Xx", [0.1, 0.2, 0.3])];
        let pp = synthetic_upf();
        let potentials = [SpeciesPotential {
            label: "Xx",
            potential: &pp,
        }];
        let options = ScfOptions {
            cutoff_hartree: 2.0,
            bands: Some(bands),
            verification: Verification::Off,
            gamma_real: GammaReal::Off,
            ..ScfOptions::strict_reference()
        };
        let points = [KPoint {
            fractional: [0.1, 0.2, 0.0],
            weight: 1.0,
        }];
        let mut state = start_kpoints(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &potentials,
                options: &options,
            },
            &points,
            &Serial,
        )
        .unwrap();
        assert!(
            !state.start_hx.is_empty(),
            "start_kpoints must populate start_hx for norm-conserving k start"
        );
        let pot1 = Arc::clone(&state.start_hx[0].potential);
        let pp_len = state.blocks[0].operator.plane_points();
        let pot2: Arc<[f64]> = Arc::from(
            (0..pp_len)
                .map(|i| pot1[i] + 0.05 * ((i as f64) * 0.17).cos())
                .collect::<Vec<_>>(),
        );
        let hx1 = state.start_hx[0].hx.clone();
        // Verify start_hx itself matches direct H * X at start potential.
        let mut check = ComplexMatrix::zeros(hx1.rows(), hx1.cols()).unwrap();
        state.blocks[0]
            .operator
            .apply_block(&Serial, &state.orbitals.0[0], &mut check)
            .unwrap();
        for (a, b) in hx1.as_slice().iter().zip(check.as_slice()) {
            assert!((a - b).norm() < 1e-13);
        }
        (state, pot1, pot2, hx1)
    }

    #[test]
    fn kept_hx_never_reuses_stale_hx_when_x_or_operator_changes() {
        // 1. Valid immutable buffer + advanced operator state -> exact hit.
        let (mut state, pot1, pot2, hx1) = test_state(2);
        let mut kept = KeptHx::new(true);
        let x1 = Arc::clone(&state.orbitals.0[0]);
        kept.retain(0, &state, &x1, hx1.clone(), Arc::clone(&pot1));
        state.blocks[0]
            .operator
            .set_shared_potential(Arc::clone(&pot2), 2)
            .unwrap();
        let hit = kept
            .prepare(0, &Serial, &mut state.blocks[0].operator, &x1, &pot2)
            .unwrap()
            .expect("immutable X with valid operator state must hit");
        let mut direct = ComplexMatrix::zeros(x1.rows(), x1.cols()).unwrap();
        state.blocks[0]
            .operator
            .apply_block(&Serial, &x1, &mut direct)
            .unwrap();
        for (a, b) in hit.as_slice().iter().zip(direct.as_slice()) {
            assert!((a - b).norm() < 1e-13);
        }

        // 2. Modified X (even single-bit flip in a new Arc) -> must NOT reuse stale HX.
        let (mut state, pot1, pot2, hx1) = test_state(2);
        let mut kept = KeptHx::new(true);
        kept.retain(
            0,
            &state,
            &state.orbitals.0[0],
            hx1.clone(),
            Arc::clone(&pot1),
        );
        let mut modified = (*state.orbitals.0[0]).clone();
        let z = modified[(0, 0)];
        modified[(0, 0)] = Complex64::new(f64::from_bits(z.re.to_bits() ^ 1), z.im);
        state.orbitals.0[0] = Arc::new(modified);
        state.blocks[0]
            .operator
            .set_shared_potential(Arc::clone(&pot2), 2)
            .unwrap();
        let miss = kept
            .prepare(
                0,
                &Serial,
                &mut state.blocks[0].operator,
                &state.orbitals.0[0],
                &pot2,
            )
            .unwrap();
        assert!(
            miss.is_none(),
            "stale HX must not be reused after X value changes"
        );

        // 3. Mismatched potential passed to prepare (does not match operator's active potential).
        let (mut state, pot1, pot2, hx1) = test_state(2);
        let mut kept = KeptHx::new(true);
        let x1 = Arc::clone(&state.orbitals.0[0]);
        kept.retain(0, &state, &x1, hx1.clone(), Arc::clone(&pot1));
        state.blocks[0]
            .operator
            .set_shared_potential(Arc::clone(&pot2), 2)
            .unwrap();
        let bogus_pot: Arc<[f64]> = Arc::from(vec![0.5; pot2.len()]);
        let miss = kept
            .prepare(0, &Serial, &mut state.blocks[0].operator, &x1, &bogus_pot)
            .unwrap();
        assert!(
            miss.is_none(),
            "stale HX must not be reused when potential does not match operator state"
        );

        // 4. Operator epoch not advanced -> must miss.
        let (mut state, pot1, _, hx1) = test_state(2);
        let mut kept = KeptHx::new(true);
        let x1 = Arc::clone(&state.orbitals.0[0]);
        kept.retain(0, &state, &x1, hx1, Arc::clone(&pot1));
        let miss = kept
            .prepare(0, &Serial, &mut state.blocks[0].operator, &x1, &pot1)
            .unwrap();
        assert!(
            miss.is_none(),
            "stale HX must not be reused without a strictly newer operator epoch"
        );
    }

    #[test]
    fn start_hx_rejects_modified_orbitals_and_stale_operator_potential() {
        // 1. Orbitals replaced before seeding start_hx -> must not seed.
        let (mut state, _, pot2, _) = test_state(2);
        let mut modified = (*state.orbitals.0[0]).clone();
        modified[(0, 0)] += Complex64::new(0.25, 0.0);
        state.orbitals.0[0] = Arc::new(modified);
        let mut kept = KeptHx::new(true);
        let start = state.start_hx.remove(0);
        kept.retain_start_hx(0, &state, start);
        state.blocks[0]
            .operator
            .set_shared_potential(Arc::clone(&pot2), 2)
            .unwrap();
        let miss = kept
            .prepare(
                0,
                &Serial,
                &mut state.blocks[0].operator,
                &state.orbitals.0[0],
                &pot2,
            )
            .unwrap();
        assert!(
            miss.is_none(),
            "start_hx must not be seeded after orbitals change"
        );

        // 2. Operator potential changed before seeding start_hx -> must not seed.
        let (mut state, _, pot2, _) = test_state(2);
        state.blocks[0]
            .operator
            .set_shared_potential(Arc::clone(&pot2), 2)
            .unwrap();
        let mut kept = KeptHx::new(true);
        let start = state.start_hx.remove(0);
        kept.retain_start_hx(0, &state, start);
        let pot3: Arc<[f64]> = Arc::from(vec![0.3; pot2.len()]);
        state.blocks[0]
            .operator
            .set_shared_potential(Arc::clone(&pot3), 3)
            .unwrap();
        let miss = kept
            .prepare(
                0,
                &Serial,
                &mut state.blocks[0].operator,
                &state.orbitals.0[0],
                &pot3,
            )
            .unwrap();
        assert!(
            miss.is_none(),
            "start_hx must not be seeded when operator potential no longer matches"
        );

        // 3. Modified orbitals before extend_k_orbitals -> stale start_hx cleared, never extended.
        let (mut state, _, _, _) = test_state(2);
        let mut modified = (*state.orbitals.0[0]).clone();
        modified[(0, 0)] += Complex64::new(0.5, 0.0);
        state.orbitals.0[0] = Arc::new(modified);
        extend_k_orbitals(&mut state, 4, &Serial).unwrap();
        assert!(
            state.start_hx.is_empty(),
            "extend_k_orbitals must discard stale start_hx when orbitals changed"
        );

        // 4. Signed-zero / single-bit sensitivity of exact bit comparison fallback.
        let mut a = ComplexMatrix::zeros(2, 1).unwrap();
        a[(0, 0)] = Complex64::new(0.0, 1.0);
        let mut b = a.clone();
        assert!(exact_matrix_bits_eq(&a, &b));
        b[(0, 0)] = Complex64::new(-0.0, 1.0);
        assert!(!exact_matrix_bits_eq(&a, &b));
    }
}
