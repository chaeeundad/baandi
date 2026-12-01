//! Observational stall records; never change the SCF trajectory or stop rule.
/// Three consecutive bad transitions suppress isolated condition spikes and
/// one/two-map plateaus, without waiting another history-length cycle.
pub const CONSECUTIVE_MAPS: usize = 3;
pub const CONDITION_LIMIT: f64 = 1e12;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diagnostic {
    pub iteration: usize,
    pub channel_gap_ha: [Option<f64>; 2],
    /// Squared Coulomb-norm fraction in an explicitly selected orbital rotation
    /// span. None means unmeasured; it must never be displayed as zero.
    /// A rotation span is not, by itself, proof of a physical zero mode.
    pub orbital_rotation_fraction: Option<f64>,
}
impl Diagnostic {
    pub const RECOMMENDATION: &str = "Ill-conditioned history and no decrease of the stop estimate for three consecutive maps. For a stalled open-shell atom, Fermi-Dirac occupations with fixed moment can converge to a different fractional (spherical) state; this is not a cure for the integer-sector stall. For the integer broken-symmetry state use the strict oracle (BAANDI_REFERENCE_STRICT=on) until G4G is resolved. An unmeasured rotation projection is unavailable, not zero; finite gaps do not exclude a rotational soft mode.";
}
/// Newest first, including the current ordinary map. Redos and verification
/// maps are excluded by callers. No tolerance is used to turn a decrease into
/// a plateau: this is precisely the requested non-decrease predicate.
pub(super) fn detected(mut newest: impl Iterator<Item = (f64, Option<f64>)>) -> bool {
    let Some(mut current) = newest.next() else {
        return false;
    };
    for _ in 0..CONSECUTIVE_MAPS {
        let Some(previous) = newest.next() else {
            return false;
        };
        if !current.0.is_finite()
            || !previous.0.is_finite()
            || current.0 < previous.0
            || !current.1.is_some_and(|c| c > CONDITION_LIMIT)
        {
            return false;
        }
        current = previous;
    }
    true
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn near_gap_uses_indirect_edges_and_current_accuracy() {
        let values = [[-1., 0.001], [0., 1.]];
        let residuals = [[0., 1. / 1024.], [1. / 2048., 0.]];
        let blocks = || values.iter().zip(&residuals).map(|(e, r)| (&e[..], &r[..]));
        let g = near_gap(1, 1e-6, blocks()).unwrap();
        assert_eq!((g.homo_k, g.lumo_k, g.homo_band, g.lumo_band), (1, 0, 0, 1));
        assert_eq!(g.gap_ha, 0.001);
        assert_eq!(g.threshold_ha, 3. / 2048.);
        assert!(near_gap(0, 1., blocks()).is_none());
        assert!(near_gap(2, 1., blocks()).is_none());
        let small = [0., 0.];
        assert!(near_gap(1, 0.0009, std::iter::once((&values[0][..], &small[..]))).is_none());
        let degenerate = [0., 0.];
        assert!(near_gap(1, 0., std::iter::once((&degenerate[..], &small[..]))).is_some());
        let tiny = [0., 1e-5];
        assert_eq!(
            near_gap(1, 1e-4, std::iter::once((&tiny[..], &small[..])))
                .unwrap()
                .threshold_ha,
            1e-4
        );
        let crossed = [[0., 0.1], [0.2, 1.]];
        assert!(
            near_gap(1, 0., crossed.iter().map(|e| (&e[..], &small[..])))
                .unwrap()
                .gap_ha
                < 0.
        );
    }
    #[test]
    fn needs_three_bad_transitions_and_resets_on_a_decrease_or_good_condition() {
        let bad = Some(2e12);
        assert!(detected(
            [(4., bad), (3., bad), (2., bad), (1., None)].into_iter()
        ));
        assert!(detected([(1., bad); 4].into_iter()));
        assert!(!detected([(1., bad); 3].into_iter()));
        assert!(!detected(
            [(4., bad), (2., bad), (3., bad), (1., None)].into_iter()
        ));
        assert!(!detected(
            [(4., bad), (3., Some(1e12)), (2., bad), (1., None)].into_iter()
        ));
        assert!(!detected([(f64::NAN, bad); 4].into_iter()));
    }
}

/// Observational samples from ordinary maps in this invocation. Not checkpoint state.
#[derive(Clone, Copy, Debug, Default)]
pub struct MapDiagnostic {
    pub iteration: usize,
    pub channel_gap_ha: [Option<f64>; 2],
    pub channel_edge_residual_ha: [Option<f64>; 2],
    /// Only available when the electronic orbital trace was requested.
    pub occupied_subspace_loss: [Option<f64>; 2],
    pub near_gap: [Option<NearGap>; 2],
}

/// Fixed-occupation band edges are unresolved at the current solve accuracy.
/// Indices are zero based. This observation never changes occupations or stopping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearGap {
    pub homo_k: usize,
    pub lumo_k: usize,
    pub homo_band: usize,
    pub lumo_band: usize,
    pub gap_ha: f64,
    pub threshold_ha: f64,
}
impl NearGap {
    pub const RECOMMENDATION: &str = "Fixed-occupation band edges overlap or are unresolved at the current eigensolver accuracy. Consider Fermi-Dirac smearing with enough empty bands; this changes the occupation model and requires a smearing-convergence check.";
}

/// Use the indirect gap and the residuals at its actual two edges. The accuracy
/// scale is max(r_H + r_L, 2 * ethr_Ha). Residual norms are in Ha; ethr is in Ry.
/// This is an observational resolution scale, not a rigorous gap error bound.
pub(super) fn near_gap<'a>(
    occupied: usize,
    ethr_ry: f64,
    blocks: impl Iterator<Item = (&'a [f64], &'a [f64])>,
) -> Option<NearGap> {
    if occupied == 0 {
        return None;
    }
    let mut high = (0, f64::NEG_INFINITY, 0.);
    let mut low = (0, f64::INFINITY, 0.);
    for (k, (values, residuals)) in blocks.enumerate() {
        if values.len() <= occupied || residuals.len() <= occupied {
            return None;
        }
        let h = values[occupied - 1];
        let l = values[occupied];
        let rh = residuals[occupied - 1];
        let rl = residuals[occupied];
        if ![h, l, rh, rl].iter().all(|v| v.is_finite()) || rh < 0. || rl < 0. {
            return None;
        }
        if h > high.1 {
            high = (k, h, rh);
        }
        if l < low.1 {
            low = (k, l, rl);
        }
    }
    let gap_ha = low.1 - high.1;
    let threshold_ha = (high.2 + low.2).max(ethr_ry);
    (gap_ha.is_finite() && gap_ha <= threshold_ha).then_some(NearGap {
        homo_k: high.0,
        lumo_k: low.0,
        homo_band: occupied - 1,
        lumo_band: occupied,
        gap_ha,
        threshold_ha,
    })
}
