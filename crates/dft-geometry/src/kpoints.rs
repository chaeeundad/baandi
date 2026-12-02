//! Fractional reciprocal sampling; no space-group symmetry is assumed.
use thiserror::Error;

/// A fractional reciprocal point and its normalized Brillouin-zone weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KPoint {
    /// Dimensionless reciprocal coordinates; constructors wrap to [-1/2,1/2).
    pub fractional: [f64; 3],
    /// Positive normalized integration weight, dimensionless.
    pub weight: f64,
}

/// Invalid sampling data; weights are never silently normalized.
#[derive(Clone, Debug, Error, PartialEq)]
#[error(
    "k points require finite coordinates, positive weights summing to one, and a nonzero grid with shifts 0 or 0.5"
)]
pub struct KPointError;

/// Wrap into [-1/2,1/2), preserving coordinates already in that interval.
///
/// Known floating-point boundary case outside practical reciprocal meshes:
/// for e.g. ±(2^52 + 1), the half-step addition rounds before the floor,
/// so the result can be -1. This is not part of the exact uniform-mesh model.
pub fn wrap_fractional(k: [f64; 3]) -> Result<[f64; 3], KPointError> {
    if k.iter().any(|x| !x.is_finite()) {
        return Err(KPointError);
    }
    Ok(k.map(|x| {
        if (-0.5..0.5).contains(&x) {
            x
        } else {
            x - (x + 0.5).floor()
        }
    }))
}

// Pairwise summation keeps validation insensitive to linear accumulation error
// on larger grids; it does not change or renormalize any supplied weight.
fn weight_sum(points: &[KPoint]) -> f64 {
    match points.len() {
        0 => 0.0,
        1 => points[0].weight,
        n => {
            let (left, right) = points.split_at(n / 2);
            weight_sum(left) + weight_sum(right)
        }
    }
}

/// Validate a nonempty quadrature (absolute pairwise weight-sum allowance 1e-14).
pub fn validate(points: &[KPoint]) -> Result<(), KPointError> {
    if points.is_empty()
        || points.iter().any(|p| {
            p.fractional.iter().any(|x| !x.is_finite()) || !p.weight.is_finite() || p.weight <= 0.0
        })
        || (weight_sum(points) - 1.0).abs() > 1e-14
    {
        return Err(KPointError);
    }
    Ok(())
}

/// Uniform grid k_i=(m_i+s_i)/n_i, m_i=0..n_i-1, wrapped to [-1/2,1/2).
/// s_i is 0 or 1/2 in grid-step units. In particular the unshifted even grid
/// includes Gamma and boundary points (not the original centered MP convention).
pub fn monkhorst_pack(grid: [usize; 3], shift: [f64; 3]) -> Result<Vec<KPoint>, KPointError> {
    if grid.contains(&0) || shift.iter().any(|s| *s != 0.0 && *s != 0.5) {
        return Err(KPointError);
    }
    let count = grid
        .iter()
        .try_fold(1usize, |n, m| n.checked_mul(*m))
        .ok_or(KPointError)?;
    let mut points = Vec::new();
    points.try_reserve_exact(count).map_err(|_| KPointError)?;
    for i in 0..grid[0] {
        for j in 0..grid[1] {
            for k in 0..grid[2] {
                let m = [i, j, k];
                points.push(KPoint {
                    fractional: wrap_fractional(std::array::from_fn(|a| {
                        (m[a] as f64 + shift[a]) / grid[a] as f64
                    }))?,
                    weight: 1.0 / count as f64,
                });
            }
        }
    }
    validate(&points)?;
    Ok(points)
}

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast deterministic non-cryptographic hasher for integer k-point bucket keys.
#[derive(Default)]
pub(crate) struct FastKeyHasher(u64);
impl Hasher for FastKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

pub(crate) type FastKeyMap<K, V> = HashMap<K, V, BuildHasherDefault<FastKeyHasher>>;

/// Compact bucket storage avoiding per-point heap allocations in spatial k-point indices.
pub(crate) enum IndexBucket {
    One(usize),
    Many(Vec<usize>),
}
impl IndexBucket {
    #[inline]
    pub(crate) fn insert(map: &mut FastKeyMap<[i64; 3], Self>, key: [i64; 3], idx: usize) {
        match map.get_mut(&key) {
            None => {
                map.insert(key, Self::One(idx));
            }
            Some(Self::One(first)) => {
                let first = *first;
                *map.get_mut(&key).unwrap() = Self::Many(vec![first, idx]);
            }
            Some(Self::Many(list)) => list.push(idx),
        }
    }
    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Self::One(i) => std::slice::from_ref(i),
            Self::Many(v) => v.as_slice(),
        }
    }
}

pub(crate) const K_BUCKET_SCALE: f64 = 1e6;
pub(crate) const K_BUCKET_MOD: i64 = 1_000_000;
// Equivalence tolerance is 1e-12, i.e. 1e-6 bucket widths. Coordinates within
// 1e-12 mod 1 can only land in adjacent buckets near a half-integer in scaled
// units; 0.49 leaves a >10,000x safety margin while keeping >99% of lookups to
// a single bucket probe per axis.
const K_BUCKET_BOUNDARY_GUARD: f64 = 0.49;

#[inline]
pub(crate) fn axis_bucket(x: f64) -> (i64, bool) {
    let scaled = (x - x.floor()) * K_BUCKET_SCALE;
    let rounded = scaled.round();
    let idx = (rounded as i64).rem_euclid(K_BUCKET_MOD);
    let near_boundary = (scaled - rounded).abs() > K_BUCKET_BOUNDARY_GUARD;
    (idx, near_boundary)
}

#[inline]
pub(crate) fn bucket_key(k: [f64; 3]) -> [i64; 3] {
    [
        axis_bucket(k[0]).0,
        axis_bucket(k[1]).0,
        axis_bucket(k[2]).0,
    ]
}

#[inline]
pub(crate) fn probe_buckets(
    buckets: &FastKeyMap<[i64; 3], IndexBucket>,
    k: [f64; 3],
    mut visit: impl FnMut(usize),
) {
    let (b0, n0) = axis_bucket(k[0]);
    let (b1, n1) = axis_bucket(k[1]);
    let (b2, n2) = axis_bucket(k[2]);
    if !n0 && !n1 && !n2 {
        if let Some(bucket) = buckets.get(&[b0, b1, b2]) {
            for &j in bucket.as_slice() {
                visit(j);
            }
        }
        return;
    }
    let r0 = if n0 { -1..=1 } else { 0..=0 };
    let r1 = if n1 { -1..=1 } else { 0..=0 };
    let r2 = if n2 { -1..=1 } else { 0..=0 };
    for d0 in r0 {
        let k0 = (b0 + d0).rem_euclid(K_BUCKET_MOD);
        for d1 in r1.clone() {
            let k1 = (b1 + d1).rem_euclid(K_BUCKET_MOD);
            for d2 in r2.clone() {
                let key = [k0, k1, (b2 + d2).rem_euclid(K_BUCKET_MOD)];
                if let Some(bucket) = buckets.get(&key) {
                    for &j in bucket.as_slice() {
                        visit(j);
                    }
                }
            }
        }
    }
}

/// Merge only equivalent k and -k modulo reciprocal integers, summing weights.
/// Keeps the first representative. Also accepts an already reduced quadrature.
/// Coordinate equivalence uses an absolute 1e-12 fractional allowance.
pub fn reduce_time_reversal(points: &[KPoint]) -> Result<Vec<KPoint>, KPointError> {
    validate(points)?;
    let mut result: Vec<KPoint> = Vec::with_capacity(points.len().div_ceil(2));
    let mut buckets: FastKeyMap<[i64; 3], IndexBucket> =
        FastKeyMap::with_capacity_and_hasher(points.len().div_ceil(2), Default::default());
    for point in points {
        let k = wrap_fractional(point.fractional)?;
        let neg_k = [-k[0], -k[1], -k[2]];
        let mut best: Option<usize> = None;
        let mut check = |j: usize| {
            if best.is_some_and(|b| j >= b) {
                return;
            }
            let p = &result[j];
            let matched = [1.0, -1.0].iter().any(|s| {
                (0..3).all(|a| {
                    let d = k[a] - s * p.fractional[a];
                    (d - d.round()).abs() <= 1e-12
                })
            });
            if matched {
                best = Some(j);
            }
        };
        probe_buckets(&buckets, k, &mut check);
        probe_buckets(&buckets, neg_k, &mut check);
        if let Some(j) = best {
            result[j].weight += point.weight;
        } else {
            let idx = result.len();
            result.push(KPoint {
                fractional: k,
                weight: point.weight,
            });
            IndexBucket::insert(&mut buckets, bucket_key(k), idx);
        }
    }
    validate(&result)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_orbits() {
        for n in [2, 3, 4] {
            for shifted in [false, true] {
                let shift = if shifted { 0.5 } else { 0.0 };
                let full = monkhorst_pack([n; 3], [shift; 3]).unwrap();
                let reduced = reduce_time_reversal(&full).unwrap();
                // Independent integer labels: inversion m -> -m-2s modulo n.
                let mut orbits = std::collections::BTreeSet::new();
                for i in 0..n {
                    for j in 0..n {
                        for k in 0..n {
                            let m = [i, j, k];
                            let partner = m.map(|x| (2 * n - x - usize::from(shifted)) % n);
                            orbits.insert(m.min(partner));
                        }
                    }
                }
                assert_eq!(reduced.len(), orbits.len());
                if n == 2 {
                    assert_eq!(reduced.len(), if shifted { 4 } else { 8 });
                }
                if n == 4 && !shifted {
                    assert_eq!(reduced.len(), 36);
                }
                let error = (reduced.iter().map(|p| p.weight).sum::<f64>() - 1.0).abs();
                println!(
                    "grid={n}^3 shift={shift}: full={} reduced={} weight error={error:.16e}",
                    full.len(),
                    reduced.len()
                );
                assert!(error < 1e-14);
                assert!(
                    full.iter()
                        .all(|p| p.fractional.iter().all(|x| (-0.5..0.5).contains(x)))
                );
                assert_eq!(reduce_time_reversal(&reduced).unwrap(), reduced);
            }
        }
        let large = monkhorst_pack([12; 3], [0.0; 3]).unwrap();
        let sum = large
            .chunks(32)
            .map(|c| c.iter().map(|p| p.weight).sum::<f64>())
            .sum::<f64>();
        println!(
            "12^3 weight error (independent chunk sum)={:.16e}",
            (sum - 1.0).abs()
        );
        assert!((sum - 1.0).abs() < 1e-14);
        assert!(monkhorst_pack([0, 2, 2], [0.0; 3]).is_err());
        assert!(monkhorst_pack([2; 3], [0.25; 3]).is_err());
        assert!(wrap_fractional([f64::NAN; 3]).is_err());
        assert!(reduce_time_reversal(&[]).is_err());
    }

    fn reduce_time_reversal_naive(points: &[KPoint]) -> Result<Vec<KPoint>, KPointError> {
        validate(points)?;
        let mut result: Vec<KPoint> = Vec::new();
        for point in points {
            let k = wrap_fractional(point.fractional)?;
            let found = result.iter_mut().find(|p| {
                [1.0, -1.0].iter().any(|s| {
                    (0..3).all(|a| {
                        let d = k[a] - s * p.fractional[a];
                        (d - d.round()).abs() <= 1e-12
                    })
                })
            });
            if let Some(p) = found {
                p.weight += point.weight;
            } else {
                result.push(KPoint {
                    fractional: k,
                    weight: point.weight,
                });
            }
        }
        validate(&result)?;
        Ok(result)
    }

    fn assert_points_bit_identical(actual: &[KPoint], expected: &[KPoint], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            for axis in 0..3 {
                assert_eq!(
                    a.fractional[axis].to_bits(),
                    e.fractional[axis].to_bits(),
                    "{ctx}: point {i} axis {axis} bits differ ({} vs {})",
                    a.fractional[axis],
                    e.fractional[axis]
                );
            }
            assert_eq!(
                a.weight.to_bits(),
                e.weight.to_bits(),
                "{ctx}: point {i} weight bits differ ({} vs {})",
                a.weight,
                e.weight
            );
        }
    }

    #[test]
    fn reduce_time_reversal_bit_identical_to_naive_oracle() {
        for grid in [[2, 2, 2], [3, 4, 5], [6, 6, 6], [7, 5, 3]] {
            for shift in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.5, 0.0]] {
                let full = monkhorst_pack(grid, shift).unwrap();
                let actual = reduce_time_reversal(&full).unwrap();
                let expected = reduce_time_reversal_naive(&full).unwrap();
                assert_points_bit_identical(
                    &actual,
                    &expected,
                    &format!("grid={grid:?} shift={shift:?}"),
                );
            }
        }
        // Stress bucket boundaries (0.5e-6 mod 1e-6), wraparound at +/-0.5 and 0/1,
        // unwrapped coordinates, duplicates, and smallest-index representative tie-break.
        let b = 0.5e-6;
        let eps = 4.0e-13;
        let raw_coords: &[[f64; 3]] = &[
            [b - eps, 0.0, -0.5],
            [b + eps, 0.0, 0.5 - eps],
            [-b + eps, 1.0 - eps, 0.5],
            [-b - eps, -eps, -0.5 + eps],
            [1.25, -2.75, 0.75 + eps],
            [-0.25, 0.75, -0.75],
            [0.25 - eps, 0.25, 0.25],
            [-1e-17, 0.0, 0.0],
            [1e-13, -1e-13, 0.0],
            [0.333_333_5 - eps, 0.166_666_5 + eps, -0.499_999_5 + eps],
            [-0.333_333_5 + eps, -0.166_666_5 - eps, 0.499_999_5 - eps],
            [0.123_456_5, -0.234_567_5, 0.345_678_5],
            [
                0.123_456_5 + 5e-13,
                -0.234_567_5 - 5e-13,
                0.345_678_5 + 5e-13,
            ],
            [0.123_456_5 + 2e-12, -0.234_567_5, 0.345_678_5],
        ];
        let n = raw_coords.len();
        let mut weights = vec![0.0; n];
        let mut sum = 0.0;
        for (i, w) in weights.iter_mut().enumerate().take(n - 1) {
            *w = (i as f64 + 1.0) / ((n * (n + 1)) as f64 / 2.0);
            sum += *w;
        }
        weights[n - 1] = 1.0 - sum;
        let explicit: Vec<KPoint> = raw_coords
            .iter()
            .zip(weights)
            .map(|(&fractional, weight)| KPoint { fractional, weight })
            .collect();
        let actual = reduce_time_reversal(&explicit).unwrap();
        let expected = reduce_time_reversal_naive(&explicit).unwrap();
        assert_points_bit_identical(&actual, &expected, "boundary_explicit");

        // Large-mesh sanity check (fast in debug mode under O(N) hash index).
        let large = monkhorst_pack([18, 18, 18], [0.0; 3]).unwrap();
        let reduced = reduce_time_reversal(&large).unwrap();
        // Even 18^3 grid has 8 inversion-invariant TRIM points; others pair up: (18^3 + 8) / 2 = 2920.
        assert_eq!(reduced.len(), (18 * 18 * 18 + 8) / 2);
    }
}

/// Numerical correspondence for the exact Lean KPointTimeReversal model.
#[cfg(test)]
mod time_reversal_contract {
    use super::*;

    #[test]
    fn exact_integer_labels_match_order_weights_and_representatives() {
        for nx in 1..=5 {
            for ny in 1..=5 {
                for nz in 1..=5 {
                    for mask in 0..8 {
                        let n = [nx, ny, nz];
                        let s = std::array::from_fn::<usize, 3, _>(|a| (mask >> a) & 1);
                        let full = monkhorst_pack(n, s.map(|x| 0.5 * x as f64)).unwrap();
                        let reduced = reduce_time_reversal(&full).unwrap();
                        let mut expected = Vec::new();
                        for i in 0..nx {
                            for j in 0..ny {
                                for k in 0..nz {
                                    let m = [i, j, k];
                                    let partner =
                                        std::array::from_fn(|a| (2 * n[a] - m[a] - s[a]) % n[a]);
                                    if m <= partner {
                                        let idx = (i * ny + j) * nz + k;
                                        let count = if m == partner { 1 } else { 2 };
                                        expected.push(KPoint {
                                            weight: count as f64 / (nx * ny * nz) as f64,
                                            fractional: full[idx].fractional,
                                        });
                                    }
                                }
                            }
                        }
                        assert_eq!(expected, reduced, "grid={n:?} shift-bits={s:?}");
                    }
                }
            }
        }
    }
    #[test]
    fn approximate_explicit_points_do_not_form_order_independent_orbits() {
        let pt = |x| KPoint {
            fractional: [x, 0.0, 0.0],
            weight: 0.25,
        };
        let a = pt(0.125);
        let b = pt(0.125 + 0.75e-12);
        let c = pt(0.125 + 1.50e-12);
        let d = pt(0.250);
        assert_eq!(
            reduce_time_reversal(&[a, b, c, d])
                .unwrap()
                .iter()
                .map(|p| p.weight)
                .collect::<Vec<_>>(),
            [0.5, 0.25, 0.25]
        );
        assert_eq!(
            reduce_time_reversal(&[b, a, c, d])
                .unwrap()
                .iter()
                .map(|p| p.weight)
                .collect::<Vec<_>>(),
            [0.75, 0.25]
        );
    }
}
