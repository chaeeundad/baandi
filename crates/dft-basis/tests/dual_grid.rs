//! USPP-S2 slice S2a: dual smooth/dense density grids and their Fourier
//! transfer (design `docs/roadmap/uspp-paw-design.md` 4, ADR 0033).
//!
//! Gates (pre-registered in tickets/USPP-S2.md): the round trip
//! restrict(embed(a)) is bit-identical on the smooth sphere; restriction is the
//! adjoint of the embedding to <= 1e-14 (relative, real-space quadrature form
//! with an independent naive DFT); the distributed exchange is bit-identical to
//! the serial transfer for 1, 2 and 3 simulated ranks with different
//! partitions of the two grids.
use dft_basis::{
    DualGridError, DualGridSpec, FftGridSpec, GridTransfer, PlaneWaveBasis, SmoothDenseGMap,
    miller_of_flat,
};
use dft_geometry::Cell;
use dft_units::Hartree;
use num_complex::Complex64 as C;
use std::f64::consts::TAU;

fn cells() -> Vec<(&'static str, Cell)> {
    vec![
        (
            "cubic",
            Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap(),
        ),
        (
            "skewed",
            Cell::from_user_rows_bohr([[0.0, 3.4, 3.4], [3.1, 0.0, 3.6], [3.3, 3.2, 0.4]]).unwrap(),
        ),
        (
            "elongated",
            Cell::from_user_rows_bohr([[4.5, 0.0, 0.0], [0.7, 4.8, 0.0], [0.0, 0.3, 11.0]])
                .unwrap(),
        ),
    ]
}

/// Deterministic pseudo-random numbers in [-1, 1) (splitmix64).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// Independent naive separable DFT. `forward`: (1/N) sum exp(-iG.r) (BAANDI's
/// forward normalization); otherwise the unscaled sum exp(+iG.r).
fn dft(values: &[C], dims: [usize; 3], forward: bool) -> Vec<C> {
    let mut a = values.to_vec();
    let sign = if forward { -1.0 } else { 1.0 };
    for axis in 0..3 {
        let n = dims[axis];
        let twiddle: Vec<C> = (0..n)
            .map(|j| C::from_polar(1.0, sign * TAU * j as f64 / n as f64))
            .collect();
        let mut out = vec![C::default(); a.len()];
        let stride = match axis {
            0 => dims[1] * dims[2],
            1 => dims[2],
            _ => 1,
        };
        for (index, slot) in out.iter_mut().enumerate() {
            let k = index / stride % n;
            let base = index - k * stride;
            let mut sum = C::default();
            for j in 0..n {
                sum += a[base + j * stride] * twiddle[(j * k) % n];
            }
            *slot = sum;
        }
        a = out;
    }
    if forward {
        let n = dims.iter().product::<usize>() as f64;
        for z in &mut a {
            *z /= n;
        }
    }
    a
}

fn bases(cell: &Cell, ecut: f64, ratio: f64) -> (PlaneWaveBasis, PlaneWaveBasis, PlaneWaveBasis) {
    let wfc = PlaneWaveBasis::new(cell, Hartree(ecut)).unwrap();
    let smooth = wfc.density_basis(cell).unwrap();
    let dense = wfc
        .density_basis_with_cutoff(cell, Hartree(ratio * ecut))
        .unwrap();
    (wfc, smooth, dense)
}

#[test]
fn density_basis_with_cutoff_contract() {
    for (name, cell) in cells() {
        let wfc = PlaneWaveBasis::new(&cell, Hartree(2.5)).unwrap();
        let four = wfc.density_basis(&cell).unwrap();
        let same = wfc.density_basis_with_cutoff(&cell, Hartree(10.0)).unwrap();
        assert_eq!(
            four.vectors(),
            same.vectors(),
            "{name}: 4x equals density_basis"
        );
        let dense = wfc.density_basis_with_cutoff(&cell, Hartree(20.0)).unwrap();
        assert!(dense.vectors().len() > four.vectors().len(), "{name}");
        let set: std::collections::HashSet<_> = dense.vectors().iter().map(|g| g.miller).collect();
        assert!(
            four.vectors().iter().all(|g| set.contains(&g.miller)),
            "{name}: B_s in B_d"
        );
        assert!(matches!(
            wfc.density_basis_with_cutoff(&cell, Hartree(9.999)),
            Err(DualGridError::DenseBelowSmooth { .. })
        ));
        assert!(
            wfc.density_basis_with_cutoff(&cell, Hartree(f64::NAN))
                .is_err()
        );
    }
}

#[test]
fn dual_grid_spec_roles() {
    for (name, cell) in cells() {
        let (wfc, smooth, _) = bases(&cell, 2.5, 8.0);
        let single = DualGridSpec::new(&wfc, &cell, Hartree(10.0), None, None).unwrap();
        assert!(single.aliased, "{name}");
        assert_eq!(single.smooth_dims, single.dense_dims);
        let legacy = FftGridSpec::new(&wfc, &smooth, None).unwrap().dims();
        assert_eq!(
            single.dense_dims, legacy,
            "{name}: 4x keeps the legacy grid"
        );
        let dual = DualGridSpec::new(&wfc, &cell, Hartree(20.0), None, None).unwrap();
        assert!(!dual.aliased);
        assert_eq!(
            dual.smooth_dims, legacy,
            "{name}: smooth role is the 4x grid"
        );
        assert!((0..3).all(|a| dual.smooth_dims[a] <= dual.dense_dims[a]));
        assert!(
            (0..3).any(|a| dual.smooth_dims[a] < dual.dense_dims[a]),
            "{name}"
        );
        // An explicit smooth grid at 4x makes the run dual (no aliasing).
        let explicit = DualGridSpec::new(&wfc, &cell, Hartree(10.0), None, Some(legacy)).unwrap();
        assert!(!explicit.aliased);
        // Smooth grid above the dense grid, or below its sphere, is rejected.
        let big = dual.dense_dims.map(|n| n + 2);
        assert!(matches!(
            DualGridSpec::new(&wfc, &cell, Hartree(20.0), None, Some(big)),
            Err(DualGridError::SmoothExceedsDense { .. })
        ));
        let small = legacy.map(|n| n - 2);
        assert!(matches!(
            DualGridSpec::new(&wfc, &cell, Hartree(20.0), None, Some(small)),
            Err(DualGridError::Basis(_))
        ));
    }
}

/// Real band-limited smooth field from random Hermitian B_s coefficients.
fn smooth_coefficients(t: &GridTransfer, rng: &mut Rng) -> Vec<C> {
    let n = t.smooth_dims().iter().product();
    let mut a = vec![C::default(); n];
    let index: std::collections::HashMap<_, _> = t
        .miller()
        .iter()
        .zip(t.smooth_index())
        .map(|(m, &i)| (*m, i))
        .collect();
    for (m, &i) in t.miller().iter().zip(t.smooth_index()) {
        let minus = index[&m.map(|v| -v)];
        if *m == [0; 3] {
            a[i] = C::new(rng.next(), 0.0);
        } else if i < minus {
            let z = C::new(rng.next(), rng.next());
            a[i] = z;
            a[minus] = z.conj();
        }
    }
    a
}

#[test]
fn transfer_round_trip_and_adjoint() {
    let mut rng = Rng(7);
    for (name, cell) in cells() {
        for ratio in [4.0, 6.0, 8.0] {
            let (wfc, smooth, _) = bases(&cell, 1.6, ratio);
            let spec = DualGridSpec::new(&wfc, &cell, Hartree(ratio * 1.6), None, None).unwrap();
            let t = GridTransfer::new(&smooth, spec.smooth_dims, spec.dense_dims).unwrap();
            assert_eq!(t.len(), smooth.vectors().len());
            let (ns, nd) = (
                spec.smooth_dims.iter().product::<usize>(),
                spec.dense_dims.iter().product::<usize>(),
            );
            // Coefficient round trip: exact bits on the smooth sphere.
            let a = smooth_coefficients(&t, &mut rng);
            let mut dense = vec![C::new(9.0, 9.0); nd];
            t.embed(&a, &mut dense).unwrap();
            let mut back = vec![C::new(7.0, 7.0); ns];
            t.restrict(&dense, &mut back).unwrap();
            for (x, y) in a.iter().zip(&back) {
                assert_eq!(
                    (x.re.to_bits(), x.im.to_bits()),
                    (y.re.to_bits(), y.im.to_bits())
                );
            }
            // Charge: the G = 0 coefficient is carried exactly.
            assert_eq!(dense[0], a[0]);
            // Real space round trip (smooth -> dense -> smooth) through the
            // independent DFT: <= 1e-13 relative.
            let u = dft(&a, spec.smooth_dims, false);
            let imag = u.iter().map(|z| z.im.abs()).fold(0.0, f64::max);
            assert!(
                imag < 1e-12,
                "{name}: band-limited field is real ({imag:e})"
            );
            let u_hat = dft(&u, spec.smooth_dims, true);
            t.embed(&u_hat, &mut dense).unwrap();
            let ud = dft(&dense, spec.dense_dims, false);
            let ud_hat = dft(&ud, spec.dense_dims, true);
            t.restrict(&ud_hat, &mut back).unwrap();
            let u2 = dft(&back, spec.smooth_dims, false);
            let scale = u.iter().map(|z| z.norm()).fold(0.0, f64::max);
            let err = u
                .iter()
                .zip(&u2)
                .map(|(x, y)| (x - y).norm())
                .fold(0.0, f64::max);
            assert!(err <= 1e-13 * scale, "{name} {ratio}: round trip {err:e}");
            // Adjoint: Omega/N_d sum (E u) v == Omega/N_s sum u (R v) for real
            // fields u (smooth grid, not band-limited) and v (dense grid).
            let u: Vec<C> = (0..ns).map(|_| C::new(rng.next(), 0.0)).collect();
            let v: Vec<C> = (0..nd).map(|_| C::new(rng.next(), 0.0)).collect();
            t.embed(&dft(&u, spec.smooth_dims, true), &mut dense)
                .unwrap();
            let eu = dft(&dense, spec.dense_dims, false);
            t.restrict(&dft(&v, spec.dense_dims, true), &mut back)
                .unwrap();
            let rv = dft(&back, spec.smooth_dims, false);
            let volume = cell.volume_bohr3();
            let lhs: f64 =
                volume / nd as f64 * eu.iter().zip(&v).map(|(a, b)| a.re * b.re).sum::<f64>();
            let rhs: f64 =
                volume / ns as f64 * u.iter().zip(&rv).map(|(a, b)| a.re * b.re).sum::<f64>();
            let norm = volume
                * (u.iter().map(|z| z.norm_sqr()).sum::<f64>() / ns as f64).sqrt()
                * (v.iter().map(|z| z.norm_sqr()).sum::<f64>() / nd as f64).sqrt();
            let rel = (lhs - rhs).abs() / norm;
            println!(
                "{name} ratio {ratio}: smooth {:?} dense {:?} |B_s| {} adjoint defect {rel:.3e}",
                spec.smooth_dims,
                spec.dense_dims,
                t.len()
            );
            assert!(rel <= 1e-14, "{name} {ratio}: adjoint {rel:e}");
            // The restricted field of a real dense field is real.
            let imag = rv.iter().map(|z| z.im.abs()).fold(0.0, f64::max);
            assert!(imag < 1e-12, "{name}: restricted field is real ({imag:e})");
        }
    }
}

/// Partition the flat positions of a grid over `ranks` ranks with a
/// rank-count dependent rule (blocked or strided), keeping only `keep`.
fn partition(
    dims: [usize; 3],
    ranks: usize,
    strided: bool,
    keep: &dyn Fn([i32; 3]) -> bool,
) -> Vec<Vec<usize>> {
    let n: usize = dims.iter().product();
    let mut lists = vec![Vec::new(); ranks];
    for i in 0..n {
        if !keep(miller_of_flat(i, dims)) {
            continue;
        }
        let owner = if strided {
            i % ranks
        } else {
            (i / dims[2] / dims[1]) * ranks / dims[0]
        };
        lists[owner].push(i);
    }
    lists
}

#[test]
fn distributed_exchange_is_bit_identical_to_serial() {
    let mut rng = Rng(11);
    for (name, cell) in cells() {
        let (wfc, smooth, _) = bases(&cell, 1.6, 8.0);
        let spec = DualGridSpec::new(&wfc, &cell, Hartree(12.8), None, None).unwrap();
        let t = GridTransfer::new(&smooth, spec.smooth_dims, spec.dense_dims).unwrap();
        let sphere: std::collections::HashSet<_> = t.miller().iter().copied().collect();
        let (ns, nd) = (
            spec.smooth_dims.iter().product::<usize>(),
            spec.dense_dims.iter().product::<usize>(),
        );
        let dense: Vec<C> = (0..nd).map(|_| C::new(rng.next(), rng.next())).collect();
        let smooth_values: Vec<C> = (0..ns).map(|_| C::new(rng.next(), rng.next())).collect();
        let mut serial_r = vec![C::default(); ns];
        t.restrict(&dense, &mut serial_r).unwrap();
        let mut serial_e = vec![C::default(); nd];
        t.embed(&smooth_values, &mut serial_e).unwrap();
        for ranks in [1usize, 2, 3] {
            // Restriction: dense sphere slots (blocked planes) -> smooth slots
            // (strided), plus the embedding over all dense slots (reverse map
            // of a smooth -> dense pairing with unmatched dense targets).
            let in_sphere = |m: [i32; 3]| sphere.contains(&m);
            let dense_lists = partition(spec.dense_dims, ranks, false, &in_sphere);
            let smooth_lists = partition(spec.smooth_dims, ranks, true, &|_| true);
            let smooth_sphere_lists = partition(spec.smooth_dims, ranks, true, &in_sphere);
            let all_dense = partition(spec.dense_dims, ranks, true, &|_| true);
            let miller = |lists: &Vec<Vec<usize>>, dims| -> Vec<Vec<[i32; 3]>> {
                lists
                    .iter()
                    .map(|l| l.iter().map(|&i| miller_of_flat(i, dims)).collect())
                    .collect()
            };
            let dm = miller(&dense_lists, spec.dense_dims);
            let sm = miller(&smooth_lists, spec.smooth_dims);
            let am = miller(&all_dense, spec.dense_dims);
            let ssm = miller(&smooth_sphere_lists, spec.smooth_dims);
            let restrict_maps: Vec<_> = (0..ranks)
                .map(|r| SmoothDenseGMap::new(r, &dm, &sm).unwrap())
                .collect();
            // Embedding: smooth -> all dense slots; unmatched dense targets
            // keep their zeros.
            let embed_maps: Vec<_> = (0..ranks)
                .map(|r| SmoothDenseGMap::new(r, &ssm, &am).unwrap())
                .collect();
            let unmatched: usize = embed_maps.iter().map(|m| m.unmatched_targets()).sum();
            assert_eq!(unmatched, nd - t.len(), "{name}");
            let alltoall = |maps: &[SmoothDenseGMap],
                            inputs: &[Vec<C>],
                            outputs: &mut [Vec<C>],
                            reverse: bool| {
                let block = 2 * maps[0].block();
                let sends: Vec<Vec<f64>> = maps
                    .iter()
                    .zip(inputs)
                    .map(|(m, x)| {
                        let mut s = vec![0.0; m.buffer_len()];
                        if reverse {
                            m.pack_reverse(x, &mut s).unwrap();
                        } else {
                            m.pack(x, &mut s).unwrap();
                        }
                        s
                    })
                    .collect();
                for (r, (m, out)) in maps.iter().zip(outputs.iter_mut()).enumerate() {
                    let mut recv = vec![0.0; m.buffer_len()];
                    for (s, send) in sends.iter().enumerate() {
                        recv[s * block..(s + 1) * block]
                            .copy_from_slice(&send[r * block..(r + 1) * block]);
                    }
                    if reverse {
                        m.unpack_reverse(&recv, out).unwrap();
                    } else {
                        m.unpack(&recv, out).unwrap();
                    }
                }
            };
            // Restriction.
            let inputs: Vec<Vec<C>> = dense_lists
                .iter()
                .map(|l| l.iter().map(|&i| dense[i]).collect())
                .collect();
            let mut outputs: Vec<Vec<C>> = smooth_lists
                .iter()
                .map(|l| vec![C::default(); l.len()])
                .collect();
            alltoall(&restrict_maps, &inputs, &mut outputs, false);
            let mut gathered = vec![C::new(5.0, 5.0); ns];
            for (l, o) in smooth_lists.iter().zip(&outputs) {
                for (&i, &z) in l.iter().zip(o) {
                    gathered[i] = z;
                }
            }
            let same = |a: &[C], b: &[C]| {
                a.iter().zip(b).all(|(x, y)| {
                    x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
                })
            };
            assert!(same(&gathered, &serial_r), "{name} np {ranks}: restriction");
            // Embedding through the same pairs in reverse direction of a
            // dense -> smooth map is the restriction's adjoint: here use the
            // smooth -> all-dense map forward.
            let inputs: Vec<Vec<C>> = smooth_sphere_lists
                .iter()
                .map(|l| l.iter().map(|&i| smooth_values[i]).collect())
                .collect();
            let mut outputs: Vec<Vec<C>> = all_dense
                .iter()
                .map(|l| vec![C::default(); l.len()])
                .collect();
            alltoall(&embed_maps, &inputs, &mut outputs, false);
            let mut gathered = vec![C::new(5.0, 5.0); nd];
            for (l, o) in all_dense.iter().zip(&outputs) {
                for (&i, &z) in l.iter().zip(o) {
                    gathered[i] = z;
                }
            }
            assert!(same(&gathered, &serial_e), "{name} np {ranks}: embedding");
            // Reverse of the restriction map: smooth slots back to the dense
            // sphere slots carries the same values as the serial embedding.
            let inputs: Vec<Vec<C>> = smooth_lists
                .iter()
                .map(|l| l.iter().map(|&i| smooth_values[i]).collect())
                .collect();
            let mut outputs: Vec<Vec<C>> = dense_lists
                .iter()
                .map(|l| vec![C::default(); l.len()])
                .collect();
            alltoall(&restrict_maps, &inputs, &mut outputs, true);
            for (l, o) in dense_lists.iter().zip(&outputs) {
                for (&i, &z) in l.iter().zip(o) {
                    assert_eq!(z, serial_e[i], "{name} np {ranks}: reverse");
                }
            }
            println!(
                "{name} np {ranks}: |B_s| {} block {} bit-identical restriction/embedding",
                t.len(),
                restrict_maps[0].block()
            );
        }
    }
}

#[test]
fn exchange_plan_rejects_duplicates() {
    let a = vec![vec![[0, 0, 0], [1, 0, 0]], vec![[1, 0, 0]]];
    let b = vec![vec![[0, 0, 0]], vec![[1, 0, 0]]];
    assert!(SmoothDenseGMap::new(0, &a, &b).is_err());
    assert!(SmoothDenseGMap::new(0, &b, &a).is_err());
    assert!(SmoothDenseGMap::new(2, &b, &b).is_err());
    let m = SmoothDenseGMap::new(1, &b, &b).unwrap();
    let mut out = vec![C::default(); 1];
    m.exchange(&[C::new(3.0, -1.0)], &mut out, false, |s, block, r| {
        // Two ranks: this rank (1) sends block 1 to itself.
        r[block..2 * block].copy_from_slice(&s[block..2 * block]);
        Ok::<(), ()>(())
    })
    .unwrap();
    assert_eq!(out[0], C::new(3.0, -1.0));
}
