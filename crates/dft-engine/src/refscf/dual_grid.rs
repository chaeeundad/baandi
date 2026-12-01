//! Dual-grid field transfer of the reference k drivers (USPP-S2a; design
//! `docs/roadmap/uspp-paw-design.md` 4, ADR 0033 grid roles, ADR 0067 owner
//! decision 1).
//!
//! With `ScfOptions::dual_grid_active()` the run's field layer
//! (`StartState::fields`, the density, Hartree, XC, ionic local potential and
//! the mixer's `DensityPlan`) lives on the dense `ecutrho` grid, while every k
//! operator applies H on the smooth `4 * ecutwfc` grid. Once per map the total
//! local potential is restricted dense -> smooth and the band density
//! (accumulated on the smooth grid, where it is exactly band-limited to the
//! smooth sphere `B_s`) is prolonged smooth -> dense. Both are the
//! `dft_basis::GridTransfer` copies on the `B_s` coefficients, distributed by
//! a `dft_basis::SmoothDenseGMap` over the two full-grid distributed FFTs
//! (one equal-block all-to-all each). The transfer is a pure copy in G space,
//! so `Omega/N_s sum n_s V_s = Omega/N_d sum n_d V_d` to roundoff (adjoint
//! identity of design 4.2) and the band energy, double counting and the
//! dense-grid energies stay consistent.
//!
//! Without the dual grid none of this runs and the legacy single-grid path is
//! unchanged.
use crate::{model::ScfError, refstart::StartFields};
use dft_basis::{PlaneWaveBasis, SmoothDenseGMap, miller_of_flat};
use dft_mpi::Collective;
use dft_physics::data::Complex64 as C;

fn numerical(e: impl std::fmt::Display) -> ScfError {
    ScfError::Numerical(format!("dual grid: {e}"))
}

/// Smooth-grid field layer and the distributed smooth/dense pairing.
pub struct DualGrid {
    smooth_dims: [usize; 3],
    dense_dims: [usize; 3],
    smooth: StartFields,
    /// Local indices (into the dense fields' coefficient vector) of the B_s
    /// coefficients this rank holds on the dense grid.
    dense_slots: Vec<usize>,
    /// Same on the smooth grid.
    smooth_slots: Vec<usize>,
    /// Pairs dense slots (source) with smooth slots (target).
    map: SmoothDenseGMap,
    sphere: usize,
}

/// Every rank's list of Miller indices (replicated), from each rank's own.
fn allgather_miller<K: Collective>(
    comm: &K,
    local: &[[i32; 3]],
) -> Result<Vec<Vec<[i32; 3]>>, ScfError> {
    let ranks = comm.size();
    let mut one = vec![0.; ranks];
    one[comm.rank()] = local.len() as f64;
    let mut counts = vec![0.; ranks];
    comm.tree_sum_f64(&one, &mut counts).map_err(numerical)?;
    let counts: Vec<usize> = counts.iter().map(|&c| 3 * c as usize).collect();
    let flat: Vec<f64> = local.iter().flat_map(|m| m.map(f64::from)).collect();
    let mut all = vec![0.; counts.iter().sum()];
    comm.allgatherv_f64(&flat, &counts, &mut all)
        .map_err(numerical)?;
    let mut out = Vec::with_capacity(ranks);
    let mut offset = 0;
    for c in counts {
        out.push(
            all[offset..offset + c]
                .as_chunks::<3>()
                .0
                .iter()
                .map(|m| m.map(|v| v as i32))
                .collect(),
        );
        offset += c;
    }
    Ok(out)
}

fn sphere_slots(
    positions: &[usize],
    dims: [usize; 3],
    sphere: &std::collections::HashSet<[i32; 3]>,
) -> (Vec<usize>, Vec<[i32; 3]>) {
    let mut slots = Vec::new();
    let mut miller = Vec::new();
    for (i, &flat) in positions.iter().enumerate() {
        let m = miller_of_flat(flat, dims);
        if sphere.contains(&m) {
            slots.push(i);
            miller.push(m);
        }
    }
    (slots, miller)
}

impl DualGrid {
    /// `smooth_sphere`: the `4 * ecutwfc` density sphere; `dense`: the run's
    /// dense field layer. Collective (two allgathers at setup).
    pub(crate) fn new<K: Collective>(
        comm: &K,
        smooth_sphere: &PlaneWaveBasis,
        dense: &StartFields,
        smooth_dims: [usize; 3],
    ) -> Result<Self, ScfError> {
        let dense_dims = dense.dims();
        // The serial transfer checks that B_s fits both grids alias-free.
        let transfer = dft_basis::GridTransfer::new(smooth_sphere, smooth_dims, dense_dims)
            .map_err(numerical)?;
        let sphere: std::collections::HashSet<_> = transfer.miller().iter().copied().collect();
        let smooth = StartFields::new(smooth_dims, comm)?;
        let (dense_slots, dense_miller) =
            sphere_slots(dense.reciprocal_indices(), dense_dims, &sphere);
        let (smooth_slots, smooth_miller) =
            sphere_slots(smooth.reciprocal_indices(), smooth_dims, &sphere);
        let dense_all = allgather_miller(comm, &dense_miller)?;
        let smooth_all = allgather_miller(comm, &smooth_miller)?;
        let total = |lists: &[Vec<[i32; 3]>]| lists.iter().map(Vec::len).sum::<usize>();
        if total(&dense_all) != transfer.len() || total(&smooth_all) != transfer.len() {
            return Err(ScfError::InvalidInput(
                "dual grid: the smooth sphere is not covered once by both grids",
            ));
        }
        let map = SmoothDenseGMap::new(comm.rank(), &dense_all, &smooth_all).map_err(numerical)?;
        if map.unmatched_targets() != 0 {
            return Err(ScfError::InvalidInput(
                "dual grid: smooth coefficient without a dense source",
            ));
        }
        Ok(Self {
            smooth_dims,
            dense_dims,
            smooth,
            dense_slots,
            smooth_slots,
            map,
            sphere: transfer.len(),
        })
    }
    pub fn smooth_dims(&self) -> [usize; 3] {
        self.smooth_dims
    }
    pub fn dense_dims(&self) -> [usize; 3] {
        self.dense_dims
    }
    /// |B_s|, the number of transferred coefficients.
    pub fn sphere_len(&self) -> usize {
        self.sphere
    }
    /// First plane axis of the smooth field layout (for `PlaneMap`, pools).
    pub fn smooth_axis(&self) -> usize {
        self.smooth.first_axis()
    }
    /// Owned smooth plane points of this rank.
    pub fn smooth_plane_points(&self) -> usize {
        self.smooth.plane_len()
    }
    fn exchange<K: Collective>(
        &self,
        comm: &K,
        input: &[C],
        output: &mut [C],
        reverse: bool,
    ) -> Result<(), ScfError> {
        self.map
            .exchange(input, output, reverse, |s, block, r| {
                comm.alltoall_f64(s, block, r)
            })
            .map_err(numerical)
    }
    /// Potential restriction: dense field planes -> smooth field planes (the
    /// smooth layout, `smooth_axis`). Collective.
    pub(crate) fn restrict<K: Collective>(
        &mut self,
        comm: &K,
        dense: &mut StartFields,
        planes: &[f64],
    ) -> Result<Vec<f64>, ScfError> {
        let coefficients = dense.forward(comm, planes)?;
        let source: Vec<C> = self.dense_slots.iter().map(|&i| coefficients[i]).collect();
        let mut target = vec![C::default(); self.smooth_slots.len()];
        self.exchange(comm, &source, &mut target, false)?;
        let mut smooth = vec![C::default(); self.smooth.reciprocal_indices().len()];
        for (&slot, &z) in self.smooth_slots.iter().zip(&target) {
            smooth[slot] = z;
        }
        self.smooth.inverse(comm, &smooth)
    }
    /// Density prolongation: smooth field planes -> dense field planes. Only
    /// the B_s coefficients are carried (the band density is band-limited to
    /// B_s; the smooth-box remainder is roundoff). Collective.
    pub(crate) fn prolong<K: Collective>(
        &mut self,
        comm: &K,
        dense: &mut StartFields,
        planes: &[f64],
    ) -> Result<Vec<f64>, ScfError> {
        let coefficients = self.smooth.forward(comm, planes)?;
        let source: Vec<C> = self.smooth_slots.iter().map(|&i| coefficients[i]).collect();
        let mut target = vec![C::default(); self.dense_slots.len()];
        self.exchange(comm, &source, &mut target, true)?;
        let mut full = vec![C::default(); dense.reciprocal_indices().len()];
        for (&slot, &z) in self.dense_slots.iter().zip(&target) {
            full[slot] = z;
        }
        dense.inverse(comm, &full)
    }
}

impl crate::refstart::StartState {
    /// Dimensions and first plane axis of the field layout the operators
    /// exchange planes with: the smooth layer with a dual grid, otherwise the
    /// run's field layer.
    pub(crate) fn operator_field_layout(&self) -> ([usize; 3], usize) {
        match self.dual.as_deref() {
            Some(d) => (d.smooth_dims(), d.smooth_axis()),
            None => (self.grid.dims(), self.fields.first_axis()),
        }
    }
    /// Owned plane points of the operator-side field layout.
    pub(crate) fn operator_plane_len(&self) -> usize {
        match self.dual.as_deref() {
            Some(d) => d.smooth_plane_points(),
            None => self.fields.plane_len(),
        }
    }
    /// A field-layer potential in the operator-side layout: restricted to the
    /// smooth grid with a dual grid, otherwise returned unchanged (moved, no
    /// arithmetic). Collective with a dual grid.
    pub(crate) fn operator_potential<K: Collective>(
        &mut self,
        comm: &K,
        potential: Vec<f64>,
    ) -> Result<Vec<f64>, ScfError> {
        match self.dual.as_deref_mut() {
            Some(d) => d.restrict(comm, &mut self.fields, &potential),
            None => Ok(potential),
        }
    }
    /// A band density accumulated in the operator-side layout, in the field
    /// layer: prolonged to the dense grid with a dual grid, otherwise
    /// returned unchanged. Collective with a dual grid.
    pub(crate) fn field_density<K: Collective>(
        &mut self,
        comm: &K,
        density: Vec<f64>,
    ) -> Result<Vec<f64>, ScfError> {
        match self.dual.as_deref_mut() {
            Some(d) => d.prolong(comm, &mut self.fields, &density),
            None => Ok(density),
        }
    }
}

#[cfg(test)]
mod tests {
    //! The distributed transfer through the real field FFTs: simulated ranks
    //! 1, 2 and 3 against the serial transfer (bitwise), round trip and
    //! adjoint on a skewed cell. Synthetic fields, no physics.
    use super::*;
    use dft_geometry::Cell;
    use dft_physics::data::Hartree;

    fn setup() -> (Cell, PlaneWaveBasis, [usize; 3], [usize; 3]) {
        let cell =
            Cell::from_user_rows_bohr([[0.0, 3.6, 3.4], [3.3, 0.0, 3.7], [3.5, 3.2, 0.3]]).unwrap();
        let wfc = PlaneWaveBasis::new(&cell, Hartree(2.0)).unwrap();
        let spec = dft_basis::DualGridSpec::new(&wfc, &cell, Hartree(16.0), None, None).unwrap();
        let smooth = wfc.density_basis(&cell).unwrap();
        (cell, smooth, spec.smooth_dims, spec.dense_dims)
    }
    /// A smooth real field on full grids, value at flat index i.
    fn field(i: usize, n: usize) -> f64 {
        let x = i as f64 / n as f64;
        (7.0 * x).sin() + 0.3 * (23.0 * x * x).cos() + 1.1
    }
    /// Run restrict and prolong on `ranks` simulated ranks; gather full grids.
    fn run(ranks: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (_, smooth, sdims, ddims) = setup();
        let nd: usize = ddims.iter().product();
        let ns: usize = sdims.iter().product();
        let out = dft_mpi::simulate(ranks, |comm| {
            let mut dense = StartFields::new(ddims, comm).unwrap();
            let mut dual = DualGrid::new(comm, &smooth, &dense, sdims).unwrap();
            let dense_planes: Vec<f64> = dense
                .plane_offsets()
                .iter()
                .map(|&i| field(i, nd))
                .collect();
            let restricted = dual.restrict(comm, &mut dense, &dense_planes).unwrap();
            let smooth_planes: Vec<f64> = dual
                .smooth
                .plane_offsets()
                .iter()
                .map(|&i| field(i, ns))
                .collect();
            let prolonged = dual.prolong(comm, &mut dense, &smooth_planes).unwrap();
            let back = dual.restrict(comm, &mut dense, &prolonged).unwrap();
            let r = dual.smooth.gather(comm, &restricted).unwrap();
            let p = dense.gather(comm, &prolonged).unwrap();
            let b = dual.smooth.gather(comm, &back).unwrap();
            (
                r.iter().copied().collect::<Vec<_>>(),
                p.iter().copied().collect::<Vec<_>>(),
                b.iter().copied().collect::<Vec<_>>(),
            )
        });
        out.into_iter().next().unwrap()
    }

    #[test]
    fn distributed_transfer_matches_serial_bitwise() {
        let serial = run(1);
        for ranks in [2, 3] {
            let parallel = run(ranks);
            let max = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f64::max)
            };
            let (dr, dp, db) = (
                max(&serial.0, &parallel.0),
                max(&serial.1, &parallel.1),
                max(&serial.2, &parallel.2),
            );
            println!(
                "dual-grid transfer np {ranks} vs serial: restrict {dr:e} prolong {dp:e} round trip {db:e}"
            );
            assert_eq!(dr, 0.0, "np {ranks}: restriction bits");
            assert_eq!(dp, 0.0, "np {ranks}: prolongation bits");
            assert_eq!(db, 0.0, "np {ranks}: round trip bits");
        }
    }

    #[test]
    fn transfer_round_trip_charge_and_adjoint() {
        let (cell, smooth, sdims, ddims) = setup();
        let comm = super::super::metric::Serial;
        let (nd, ns) = (
            ddims.iter().product::<usize>(),
            sdims.iter().product::<usize>(),
        );
        let mut dense = StartFields::new(ddims, &comm).unwrap();
        let mut dual = DualGrid::new(&comm, &smooth, &dense, sdims).unwrap();
        assert_eq!(dual.sphere_len(), smooth.vectors().len());
        let u: Vec<f64> = (0..ns).map(|i| field(i, ns)).collect();
        let v: Vec<f64> = (0..nd)
            .map(|i| field(i, nd) * (1.0 + 0.1 * (i % 7) as f64))
            .collect();
        let (u, v) = (
            dual.smooth
                .plane_offsets()
                .iter()
                .map(|&i| u[i])
                .collect::<Vec<_>>(),
            dense
                .plane_offsets()
                .iter()
                .map(|&i| v[i])
                .collect::<Vec<_>>(),
        );
        let eu = dual.prolong(&comm, &mut dense, &u).unwrap();
        let rv = dual.restrict(&comm, &mut dense, &v).unwrap();
        let volume = cell.volume_bohr3();
        let lhs = volume / nd as f64 * eu.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>();
        let rhs = volume / ns as f64 * u.iter().zip(&rv).map(|(a, b)| a * b).sum::<f64>();
        let rel = (lhs - rhs).abs() / lhs.abs();
        // Charge: integral of the prolongation equals the smooth integral.
        let qs = volume / ns as f64 * u.iter().sum::<f64>();
        let qd = volume / nd as f64 * eu.iter().sum::<f64>();
        // Round trip of a band-limited smooth field (restrict(prolong(.)) of
        // an already restricted field is the identity up to FFT roundoff).
        let ru = dual.prolong(&comm, &mut dense, &rv).unwrap();
        let rr = dual.restrict(&comm, &mut dense, &ru).unwrap();
        let scale = rv.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let trip = rv
            .iter()
            .zip(&rr)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / scale;
        println!(
            "dual grid smooth {sdims:?} dense {ddims:?}: adjoint {rel:.3e}, charge {:.3e}, round trip {trip:.3e}",
            (qs - qd).abs() / qs.abs()
        );
        assert!(rel <= 1e-14, "adjoint {rel:e}");
        assert!((qs - qd).abs() <= 1e-14 * qs.abs());
        assert!(trip <= 1e-14, "round trip {trip:e}");
    }
}
