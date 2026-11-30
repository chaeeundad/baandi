//! Finite-temperature number roots. Arrays are spin/k/band ordered; k weights
//! are applied only in sums. Callers own all output storage.
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    Total,
    FixedMoment(f64),
}
#[derive(Clone, Copy, Debug)]
pub struct Layout<'a> {
    pub capacities: &'a [f64],
    pub weights: &'a [f64],
    pub bands: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct FermiDirac {
    pub theta_ha: f64,
    pub electron_tolerance: f64,
    pub max_iterations: usize,
}
impl FermiDirac {
    pub fn new(theta_ha: f64) -> Self {
        Self {
            theta_ha,
            electron_tolerance: 1e-13,
            max_iterations: 256,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Root {
    pub mu_ha: f64,
    pub bracket_ha: [f64; 2],
    pub iterations: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct Evaluation {
    pub roots: [Option<Root>; 2],
    pub electron_count: f64,
    pub electron_residual: f64,
    pub moment_residual: Option<f64>,
    pub entropy_over_kb: f64,
    pub entropy_term_ha: f64,
    pub edge_max_fraction: f64,
    pub edge_electrons: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OccupationError(pub &'static str);
impl fmt::Display for OccupationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for OccupationError {}

// Both tails use exp(-abs(x)); no overflow and no log(0). Compute entropy from
// x rather than a rounded p=1 so the small hole entropy is retained.
fn fraction_entropy(x: f64) -> (f64, f64) {
    let a = x.abs();
    let t = (-a).exp();
    let q = t / (1.0 + t);
    let p = if x >= 0.0 { q } else { 1.0 / (1.0 + t) };
    let entropy = t.ln_1p() + if a.is_infinite() { 0.0 } else { a * q };
    (p, entropy)
}
/// Pairwise (cascade) sum: rounding error O(eps log n) instead of O(eps n),
/// so exact k weights m / n^3 of a large symmetry-reduced mesh are not
/// rejected by the 1e-14 normalization check (ACWF smoke, dev08 2026-11-30:
/// a forward sum over 1059 weights of a 34^3 mesh was off by 1.7e-14). Same
/// scheme as `dft_geometry::kpoints::weight_sum`.
fn pairwise_sum(values: &[f64]) -> f64 {
    match values.len() {
        0 => 0.0,
        1 => values[0],
        n => {
            let (left, right) = values.split_at(n / 2);
            pairwise_sum(left) + pairwise_sum(right)
        }
    }
}

fn validate_layout(
    layout: Layout<'_>,
    energies: &[f64],
    output_len: usize,
) -> Result<(usize, usize), OccupationError> {
    let ns = layout.capacities.len();
    let nk = layout.weights.len();
    let len = ns.checked_mul(nk).and_then(|v| v.checked_mul(layout.bands));
    if !matches!(layout.capacities, [2.0] | [1.0, 1.0])
        || nk == 0
        || layout.bands == 0
        || len != Some(energies.len())
        || output_len != energies.len()
        || layout.weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
        || (pairwise_sum(layout.weights) - 1.0).abs() > 1e-14
        || energies.iter().any(|v| !v.is_finite())
        || energies
            .chunks(layout.bands)
            .any(|b| b.windows(2).any(|w| w[0] > w[1]))
    {
        return Err(OccupationError(
            "occupations.layout: invalid sorted spin/k/band layout or weights",
        ));
    }
    Ok((ns, nk))
}

impl FermiDirac {
    /// Evaluates Fermi-Dirac occupations and entropy directly at a fixed
    /// electron chemical potential `mu_ha` (Ha), with zero root-finding
    /// bisection. No allocations, clipping, or endpoint approximation.
    pub fn evaluate_fixed_mu(
        self,
        layout: Layout<'_>,
        energies: &[f64],
        mu_ha: f64,
        output: &mut [f64],
    ) -> Result<Evaluation, OccupationError> {
        let fail = |s| Err(OccupationError(s));
        let (_ns, nk) = validate_layout(layout, energies, output.len())?;
        if !self.theta_ha.is_finite() || self.theta_ha <= 0.0 {
            return fail(
                "occupations.smearing: require positive finite theta in Ha; use fixed occupations for zero temperature",
            );
        }
        if !mu_ha.is_finite() {
            return fail("occupations.fixed_mu: require finite chemical potential in Ha");
        }
        let mut result = Evaluation {
            roots: [
                Some(Root {
                    mu_ha,
                    bracket_ha: [mu_ha, mu_ha],
                    iterations: 0,
                }),
                None,
            ],
            electron_count: 0.0,
            electron_residual: 0.0,
            moment_residual: None,
            entropy_over_kb: 0.0,
            entropy_term_ha: 0.0,
            edge_max_fraction: 0.0,
            edge_electrons: 0.0,
        };
        let mut channel_counts = [0.0; 2];
        for (i, (&energy, slot)) in energies.iter().zip(output.iter_mut()).enumerate() {
            let s = i / (nk * layout.bands);
            let k = (i / layout.bands) % nk;
            let (p, entropy) = fraction_entropy((energy - mu_ha) / self.theta_ha);
            *slot = layout.capacities[s] * p;
            let weighted = layout.weights[k] * *slot;
            channel_counts[s] += weighted;
            result.entropy_over_kb += layout.weights[k] * layout.capacities[s] * entropy;
            if i % layout.bands == layout.bands - 1 {
                result.edge_max_fraction = result.edge_max_fraction.max(p);
                result.edge_electrons += weighted;
            }
        }
        result.electron_count = channel_counts.iter().sum();
        result.entropy_term_ha = self.theta_ha * result.entropy_over_kb;
        if !result.electron_count.is_finite() || !result.entropy_term_ha.is_finite() {
            return fail("occupations.entropy: unrepresentable TS");
        }
        Ok(result)
    }

    /// Expands a monotone bracket, then bisects until the number residual meets
    /// the relative target. A narrow bracket alone never certifies a root.
    /// No allocations, root hints, clipping, or endpoint approximation.
    pub fn evaluate(
        self,
        layout: Layout<'_>,
        energies: &[f64],
        target: f64,
        constraint: Constraint,
        output: &mut [f64],
    ) -> Result<Evaluation, OccupationError> {
        let fail = |s| Err(OccupationError(s));
        let (ns, nk) = validate_layout(layout, energies, output.len())?;
        if !self.theta_ha.is_finite() || self.theta_ha <= 0.0 {
            return fail(
                "occupations.smearing: require positive finite theta in Ha; use fixed occupations for zero temperature",
            );
        }
        if !target.is_finite()
            || !self.electron_tolerance.is_finite()
            || self.electron_tolerance <= 0.0
            || self.electron_tolerance > 1e-13
            || self.max_iterations == 0
        {
            return fail("occupations.root: invalid target, tolerance or iteration limit");
        }
        let sectors = match constraint {
            Constraint::Total => 1,
            Constraint::FixedMoment(m) if ns == 2 && m.is_finite() => 2,
            _ => {
                return fail(
                    "occupations.constraint: fixed moment requires two collinear channels",
                );
            }
        };
        let mut result = Evaluation {
            roots: [None; 2],
            electron_count: 0.0,
            electron_residual: 0.0,
            moment_residual: None,
            entropy_over_kb: 0.0,
            entropy_term_ha: 0.0,
            edge_max_fraction: 0.0,
            edge_electrons: 0.0,
        };
        let mut channel_counts = [0.0; 2];
        for sector in 0..sectors {
            let wanted = match constraint {
                Constraint::Total => target,
                Constraint::FixedMoment(m) => (target + if sector == 0 { m } else { -m }) / 2.0,
            };
            let first = if sectors == 1 { 0 } else { sector };
            let last = if sectors == 1 { ns } else { sector + 1 };
            let start = first * nk * layout.bands;
            let end = last * nk * layout.bands;
            let capacity = layout.capacities[first..last].iter().sum::<f64>()
                * layout.bands as f64
                * layout.weights.iter().sum::<f64>();
            if wanted <= 0.0 || wanted >= capacity {
                return fail(
                    "occupations.electron_target: no finite chemical potential at this sector endpoint; use fixed occupations or an interior target",
                );
            }
            let number = |mu: f64| {
                (start..end)
                    .map(|i| {
                        let s = i / (nk * layout.bands);
                        let k = (i / layout.bands) % nk;
                        layout.weights[k]
                            * layout.capacities[s]
                            * fraction_entropy((energies[i] - mu) / self.theta_ha).0
                    })
                    .sum::<f64>()
            };
            let low_energy = energies[start..end]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let high_energy = energies[start..end]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut width = self.theta_ha;
            let mut lo = low_energy;
            let mut hi = high_energy;
            let mut bracketed = false;
            for _ in 0..self.max_iterations {
                lo = low_energy - width;
                hi = high_energy + width;
                if !lo.is_finite() || !hi.is_finite() {
                    break;
                }
                if number(lo) <= wanted && number(hi) >= wanted {
                    bracketed = true;
                    break;
                }
                width *= 2.0;
            }
            if !bracketed {
                return fail("occupations.root: unable to bracket finite chemical potential");
            }
            let mut root = None;
            for iteration in 1..=self.max_iterations {
                let mu = 0.5 * lo + 0.5 * hi;
                let count = number(mu);
                if (count - wanted).abs() <= self.electron_tolerance * wanted {
                    root = Some(Root {
                        mu_ha: mu,
                        bracket_ha: [lo, hi],
                        iterations: iteration,
                    });
                    break;
                }
                if mu == lo || mu == hi {
                    break;
                }
                if count < wanted {
                    lo = mu;
                } else {
                    hi = mu;
                }
            }
            let root = root.ok_or(OccupationError(
                "occupations.root: number residual did not converge",
            ))?;
            result.roots[sector] = Some(root);
            for i in start..end {
                let s = i / (nk * layout.bands);
                let k = (i / layout.bands) % nk;
                let (p, entropy) = fraction_entropy((energies[i] - root.mu_ha) / self.theta_ha);
                output[i] = layout.capacities[s] * p;
                let weighted = layout.weights[k] * output[i];
                channel_counts[s] += weighted;
                result.entropy_over_kb += layout.weights[k] * layout.capacities[s] * entropy;
                if i % layout.bands == layout.bands - 1 {
                    result.edge_max_fraction = result.edge_max_fraction.max(p);
                    result.edge_electrons += weighted;
                }
            }
        }
        result.electron_count = channel_counts.iter().sum();
        result.electron_residual = result.electron_count - target;
        if let Constraint::FixedMoment(m) = constraint {
            result.moment_residual = Some(channel_counts[0] - channel_counts[1] - m);
        }
        result.entropy_term_ha = self.theta_ha * result.entropy_over_kb;
        if !result.entropy_term_ha.is_finite() {
            return fail("occupations.entropy: unrepresentable TS");
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Independent logistic/entropy oracle, intentionally not production helpers.
    fn analytic(e: f64, mu: f64, t: f64) -> f64 {
        0.5 * (1.0 - ((e - mu) / (2.0 * t)).tanh())
    }
    fn entropy(p: f64) -> f64 {
        if p == 0.0 || p == 1.0 {
            0.0
        } else {
            -p * p.ln() - (1.0 - p) * (1.0 - p).ln()
        }
    }
    #[test]
    fn exact_mesh_weights_of_a_large_reduced_mesh_are_accepted() {
        // ACWF smoke (dev08, 2026-11-30): exact weights m / 34^3 whose forward
        // f64 sum is off by 2.1e-14 were rejected before the first SCF map.
        let n3 = (34u32 * 34 * 34) as f64;
        let mut counts = vec![48.0; 818];
        counts.extend([8.0; 5]);
        assert_eq!(counts.iter().sum::<f64>(), n3);
        let weights: Vec<f64> = counts.iter().map(|c| c / n3).collect();
        let naive = weights.iter().sum::<f64>() - 1.0;
        assert!(
            naive.abs() > 1e-14,
            "fixture must defeat the naive sum: {naive:e}"
        );
        assert!((pairwise_sum(&weights) - 1.0).abs() <= 2.0 * f64::EPSILON);
        let energies = vec![0.0; weights.len()];
        let layout = Layout {
            capacities: &[2.0],
            weights: &weights,
            bands: 1,
        };
        assert!(validate_layout(layout, &energies, energies.len()).is_ok());
        // A genuinely unnormalized set is still rejected.
        let mut bad = weights.clone();
        bad[0] *= 1.0 + 1e-9;
        let layout = Layout {
            capacities: &[2.0],
            weights: &bad,
            bands: 1,
        };
        assert!(validate_layout(layout, &energies, energies.len()).is_err());
    }
    #[test]
    fn symmetric_and_degenerate_oracles() {
        for a in [0.0, 0.01, 1.0] {
            for theta in [0.001, 0.01, 0.1] {
                let mut f = [0.0; 2];
                let r = FermiDirac::new(theta)
                    .evaluate(
                        Layout {
                            capacities: &[2.0],
                            weights: &[1.0],
                            bands: 2,
                        },
                        &[-a, a],
                        2.0,
                        Constraint::Total,
                        &mut f,
                    )
                    .unwrap();
                assert_eq!(r.roots[0].unwrap().mu_ha, 0.0);
                assert!((f.iter().sum::<f64>() - 2.0).abs() < 1e-12);
                for (i, e) in [-a, a].into_iter().enumerate() {
                    assert!((f[i] - 2.0 * analytic(e, 0.0, theta)).abs() < 1e-12);
                }
                let expected = [-a, a]
                    .iter()
                    .map(|e| 2.0 * entropy(analytic(*e, 0.0, theta)))
                    .sum::<f64>();
                assert!((r.entropy_over_kb - expected).abs() < 1e-10);
                if a == 0.0 {
                    assert!((r.entropy_over_kb - 4.0 * 2.0_f64.ln()).abs() < 1e-10);
                }
            }
        }
    }
    #[test]
    fn unequal_weights_and_fixed_moment() {
        let e = [-0.3, 0.2, -0.1, 0.4, -0.2, 0.3, 0.0, 0.5];
        let layout = Layout {
            capacities: &[1.0, 1.0],
            weights: &[0.3, 0.7],
            bands: 2,
        };
        for constraint in [Constraint::Total, Constraint::FixedMoment(0.4)] {
            let mut f = [0.0; 8];
            let r = FermiDirac::new(0.1)
                .evaluate(layout, &e, 1.7, constraint, &mut f)
                .unwrap();
            assert!(r.electron_residual.abs() < 1e-12);
            assert!(r.moment_residual.unwrap_or(0.0).abs() < 1e-12);
            let mut counts = [0.0; 2];
            for i in 0..8 {
                let s = i / 4;
                let mu = r.roots[if constraint == Constraint::Total {
                    0
                } else {
                    s
                }]
                .unwrap()
                .mu_ha;
                assert!((f[i] - analytic(e[i], mu, 0.1)).abs() < 1e-12);
                counts[s] += layout.weights[(i / 2) % 2] * f[i];
            }
            assert!((counts.iter().sum::<f64>() - 1.7).abs() < 1e-12);
        }
    }
    #[test]
    fn rejects_endpoints_and_invalid_parameters() {
        let layout = Layout {
            capacities: &[2.0],
            weights: &[1.0],
            bands: 2,
        };
        for n in [0.0, 4.0, -1.0, f64::NAN] {
            assert!(
                FermiDirac::new(0.01)
                    .evaluate(layout, &[-1.0, 1.0], n, Constraint::Total, &mut [0.0; 2])
                    .is_err()
            );
        }
        for t in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(
                FermiDirac::new(t)
                    .evaluate(layout, &[-1.0, 1.0], 2.0, Constraint::Total, &mut [0.0; 2])
                    .is_err()
            );
        }
        assert!(
            FermiDirac {
                max_iterations: 1,
                ..FermiDirac::new(0.1)
            }
            .evaluate(layout, &[-1.0, 1.0], 1.3, Constraint::Total, &mut [0.0; 2])
            .is_err()
        );
    }

    #[test]
    fn fixed_mu_extreme_tails_and_exact_entropy() {
        let theta = 0.01;
        let mu = -0.15;
        // Spans |x| from 0 up to 1000 without overflow or NaN.
        let xs = [-1000.0, -50.0, -5.0, 0.0, 5.0, 50.0, 1000.0];
        let energies_single: Vec<f64> = xs.iter().map(|x| mu + x * theta).collect();
        let layout_unpol = Layout {
            capacities: &[2.0],
            weights: &[1.0],
            bands: xs.len(),
        };
        let mut f_unpol = vec![0.0; xs.len()];
        let r = FermiDirac::new(theta)
            .evaluate_fixed_mu(layout_unpol, &energies_single, mu, &mut f_unpol)
            .unwrap();
        let root = r.roots[0].unwrap();
        assert_eq!(root.mu_ha, mu);
        assert_eq!(root.bracket_ha, [mu, mu]);
        assert_eq!(root.iterations, 0);
        assert!(r.roots[1].is_none());
        assert_eq!(r.electron_residual, 0.0);
        assert!(r.moment_residual.is_none());

        let mut expected_n = 0.0;
        let mut expected_s = 0.0;
        for (i, &e) in energies_single.iter().enumerate() {
            let p = analytic(e, mu, theta);
            assert!(f_unpol[i].is_finite());
            assert!((f_unpol[i] - 2.0 * p).abs() < 1e-13);
            expected_n += 2.0 * p;
            expected_s += 2.0 * entropy(p);
        }
        assert!((r.electron_count - expected_n).abs() < 1e-13);
        assert!((r.entropy_over_kb - expected_s).abs() < 1e-13);
        assert!((r.entropy_term_ha - theta * r.entropy_over_kb).abs() < 1e-15);
        assert_eq!(r.edge_max_fraction, 0.0);
        assert_eq!(r.edge_electrons, 0.0);

        // Collinear (w_s = 1) with unequal k-weights and non-zero edge occupation.
        let e_spin = [
            -10.0, -0.2, 0.0, -0.5, -0.1, 0.02, // up, k=0..2
            -10.0, -0.15, 0.05, -0.4, 0.0, 0.03, // down, k=0..2
        ];
        let layout_spin = Layout {
            capacities: &[1.0, 1.0],
            weights: &[0.35, 0.65],
            bands: 3,
        };
        let mut f_spin = [0.0; 12];
        let rs = FermiDirac::new(0.05)
            .evaluate_fixed_mu(layout_spin, &e_spin, -0.1, &mut f_spin)
            .unwrap();
        assert_eq!(rs.roots[0].unwrap().mu_ha, -0.1);
        assert_eq!(rs.roots[0].unwrap().iterations, 0);
        assert!(rs.roots[1].is_none());
        assert_eq!(rs.electron_residual, 0.0);
        assert!(rs.moment_residual.is_none());

        let mut exp_n = 0.0;
        let mut exp_s = 0.0;
        let mut exp_edge_f = 0.0_f64;
        let mut exp_edge_e = 0.0;
        for (i, &e) in e_spin.iter().enumerate() {
            let k = (i / 3) % 2;
            let p = analytic(e, -0.1, 0.05);
            assert!((f_spin[i] - p).abs() < 1e-13);
            exp_n += layout_spin.weights[k] * p;
            exp_s += layout_spin.weights[k] * entropy(p);
            if i % 3 == 2 {
                exp_edge_f = exp_edge_f.max(p);
                exp_edge_e += layout_spin.weights[k] * p;
            }
        }
        assert!((rs.electron_count - exp_n).abs() < 1e-13);
        assert!((rs.entropy_over_kb - exp_s).abs() < 1e-13);
        assert!((rs.entropy_term_ha - 0.05 * exp_s).abs() < 1e-13);
        assert!((rs.edge_max_fraction - exp_edge_f).abs() < 1e-13);
        assert!((rs.edge_electrons - exp_edge_e).abs() < 1e-13);
    }

    #[test]
    fn fixed_mu_round_trip_with_canonical_evaluate() {
        struct Case<'a> {
            capacities: &'a [f64],
            weights: &'a [f64],
            bands: usize,
            energies: &'a [f64],
            theta: f64,
            target: f64,
        }
        let cases = [
            Case {
                capacities: &[2.0],
                weights: &[0.25, 0.75],
                bands: 4,
                energies: &[-0.4, -0.1, 0.05, 0.3, -0.35, -0.05, 0.1, 0.45],
                theta: 0.02,
                target: 3.37,
            },
            Case {
                capacities: &[1.0, 1.0],
                weights: &[0.3, 0.7],
                bands: 3,
                energies: &[
                    -0.3, 0.0, 0.4, -0.2, 0.1, 0.5, -0.25, 0.05, 0.35, -0.15, 0.15, 0.6,
                ],
                theta: 0.05,
                target: 2.83,
            },
        ];
        for case in &cases {
            let layout = Layout {
                capacities: case.capacities,
                weights: case.weights,
                bands: case.bands,
            };
            let fd = FermiDirac::new(case.theta);
            let mut f_can = vec![0.0; case.energies.len()];
            let can = fd
                .evaluate(
                    layout,
                    case.energies,
                    case.target,
                    Constraint::Total,
                    &mut f_can,
                )
                .unwrap();
            let mu = can.roots[0].unwrap().mu_ha;

            let mut f_gc = vec![0.0; case.energies.len()];
            let gc = fd
                .evaluate_fixed_mu(layout, case.energies, mu, &mut f_gc)
                .unwrap();
            for (a, b) in f_can.iter().zip(&f_gc) {
                assert!((a - b).abs() < 1e-14);
            }
            assert!((gc.electron_count - can.electron_count).abs() < 1e-13);
            assert!((gc.entropy_over_kb - can.entropy_over_kb).abs() < 1e-13);
            assert!((gc.entropy_term_ha - can.entropy_term_ha).abs() < 1e-13);
            assert!((gc.edge_max_fraction - can.edge_max_fraction).abs() < 1e-14);
            assert!((gc.edge_electrons - can.edge_electrons).abs() < 1e-14);

            // Reverse round-trip: fixed-mu -> canonical evaluate at returned N_e.
            let mut f_back = vec![0.0; case.energies.len()];
            let back = fd
                .evaluate(
                    layout,
                    case.energies,
                    gc.electron_count,
                    Constraint::Total,
                    &mut f_back,
                )
                .unwrap();
            assert!((back.roots[0].unwrap().mu_ha - mu).abs() < 1e-13);
        }
    }

    #[test]
    fn fixed_mu_rejects_invalid_inputs() {
        let layout = Layout {
            capacities: &[2.0],
            weights: &[1.0],
            bands: 2,
        };
        for mu in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                FermiDirac::new(0.01)
                    .evaluate_fixed_mu(layout, &[-1.0, 1.0], mu, &mut [0.0; 2])
                    .is_err()
            );
        }
        for theta in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            assert!(
                FermiDirac::new(theta)
                    .evaluate_fixed_mu(layout, &[-1.0, 1.0], 0.0, &mut [0.0; 2])
                    .is_err()
            );
        }
        // Unsorted energies rejected.
        assert!(
            FermiDirac::new(0.01)
                .evaluate_fixed_mu(layout, &[1.0, -1.0], 0.0, &mut [0.0; 2])
                .is_err()
        );
    }
}
