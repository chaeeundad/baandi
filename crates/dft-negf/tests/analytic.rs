//! Analytic oracles, internal relations and fail-closed checks
//! (design note sections 1-6). Tolerances are the frozen gates.

use dft_negf::greens::{DecimationSettings, GreensError};
use dft_negf::two_terminal::{
    SolverSettings, SurfaceMethod, TwoTerminalSystem, fixtures, transmission, transmission_at,
};
use faer::Mat;
use num_complex::Complex64 as C64;

fn grid(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

fn in_band(e: f64, t: f64) -> bool {
    e.abs() <= 2.0 * t - 0.05
}

fn check_relations(pts: &[dft_negf::two_terminal::TransmissionPoint], edges: &[f64]) {
    for p in pts {
        if edges.iter().any(|e| (p.energy - e).abs() < 0.05) {
            continue; // band edges are reported, not gated (design note 7)
        }
        let nmax = match (p.open_channels_left, p.open_channels_right) {
            (Some(a), Some(b)) => a.min(b) as f64,
            _ => panic!(
                "channel count unresolved at a non-edge point E = {}: {:?}",
                p.energy, p.channel_note
            ),
        };
        assert!(
            p.transmission >= -1e-9,
            "T < 0 at E = {}: {}",
            p.energy,
            p.transmission
        );
        assert!(
            p.transmission <= nmax + 1e-9,
            "T > channels at E = {}: {} > {}",
            p.energy,
            p.transmission,
            nmax
        );
        assert!(
            (p.transmission - p.transmission_reverse).abs() <= 1e-9,
            "T_LR != T_RL at E = {}",
            p.energy
        );
        assert!(
            p.transmission_imag.abs() <= 1e-9,
            "Im T at E = {}: {}",
            p.energy,
            p.transmission_imag
        );
        assert!(
            p.im_trace_surface_left <= 0.0 && p.im_trace_surface_right <= 0.0,
            "non-retarded surface g at E = {}",
            p.energy
        );
        assert!(
            p.min_eig_gamma_left >= -1e-10 && p.min_eig_gamma_right >= -1e-10,
            "Gamma not PSD at E = {}",
            p.energy
        );
        if p.transmission > 1e-6 {
            assert!(
                p.ward_relative_error <= 1e-6,
                "Ward identity at E = {}: {}",
                p.energy,
                p.ward_relative_error
            );
        }
    }
}

#[test]
fn matched_chain_unit_transmission_in_band() {
    let t = 1.0;
    let sys = fixtures::chain_with_device(t, &[0.0, 0.0, 0.0]);
    let es: Vec<f64> = grid(-2.4, 2.4, 49);
    let pts = transmission(&sys, &es, &SolverSettings::default()).unwrap();
    for p in &pts {
        if in_band(p.energy, t) {
            assert!(
                (p.transmission - 1.0).abs() <= 1e-6,
                "E = {} T = {}",
                p.energy,
                p.transmission
            );
            assert_eq!(p.open_channels_left, Some(1));
        } else if p.energy.abs() >= 2.0 * t + 0.05 {
            assert!(
                p.transmission <= 1e-6,
                "outside band E = {} T = {}",
                p.energy,
                p.transmission
            );
            assert_eq!(p.open_channels_left, Some(0));
        }
    }
    check_relations(&pts, &[-2.0 * t, 2.0 * t]);
}

#[test]
fn disconnected_device_zero_transmission() {
    let mut sys = fixtures::chain_with_device(1.0, &[0.0, 0.3]);
    sys.v_device_right = Mat::zeros(2, 1);
    let pts = transmission(&sys, &grid(-1.5, 1.5, 13), &SolverSettings::default()).unwrap();
    for p in &pts {
        assert!(
            p.transmission.abs() <= 1e-14,
            "E = {} T = {}",
            p.energy,
            p.transmission
        );
    }
}

#[test]
fn single_impurity_matches_closed_form() {
    let t: f64 = 1.0;
    let u: f64 = 2.0;
    let sys = fixtures::chain_with_device(t, &[u]);
    let s = SolverSettings::default();
    let exact = |e: f64| (4.0 * t * t - e * e) / (u * u + 4.0 * t * t - e * e);
    for (e, want) in [(0.0, 0.5), (1.0, 3.0 / 7.0), (-1.0, 3.0 / 7.0)] {
        let p = transmission_at(&sys, e, &s).unwrap();
        assert!(
            (p.transmission - want).abs() <= 1e-6,
            "E = {e}: {} vs {want}",
            p.transmission
        );
    }
    let pts = transmission(&sys, &grid(-1.95, 1.95, 40), &s).unwrap();
    for p in &pts {
        assert!(
            (p.transmission - exact(p.energy)).abs() <= 1e-6,
            "E = {} T = {} exact {}",
            p.energy,
            p.transmission,
            exact(p.energy)
        );
    }
    check_relations(&pts, &[-2.0 * t, 2.0 * t]);
}

#[test]
fn fail_closed_inputs() {
    let s = SolverSettings::default();
    let base = fixtures::chain_with_device(1.0, &[0.0]);
    // deliberate decimation nonconvergence
    let tight = SolverSettings {
        decimation: DecimationSettings {
            max_steps: 2,
            ..s.decimation
        },
        surface_method: SurfaceMethod::Decimation,
        ..s
    };
    assert!(matches!(
        transmission_at(&base, 0.3, &tight),
        Err(GreensError::DecimationNotConverged { .. })
    ));
    // non-Hermitian lead on-site block
    let mut bad = base.clone();
    bad.left.h00 = Mat::from_fn(1, 1, |_, _| C64::new(0.0, 0.5));
    assert!(matches!(
        transmission(&bad, &[0.0], &s),
        Err(GreensError::NotHermitian { .. })
    ));
    // eta <= 0
    let zero_eta = SolverSettings { eta: 0.0, ..s };
    assert!(matches!(
        transmission(&base, &[0.0], &zero_eta),
        Err(GreensError::InvalidBroadening { .. })
    ));
    // NaN input
    let mut nan = base.clone();
    nan.device = Mat::from_fn(1, 1, |_, _| C64::new(f64::NAN, 0.0));
    assert!(matches!(
        transmission(&nan, &[0.0], &s),
        Err(GreensError::NonFinite { .. })
    ));
    // shape mismatch
    let mut shape = base.clone();
    shape.v_left_device = Mat::zeros(1, 2);
    assert!(matches!(
        transmission(&shape, &[0.0], &s),
        Err(GreensError::Shape { .. })
    ));
    // empty energy grid
    assert!(matches!(
        transmission(&base, &[], &s),
        Err(GreensError::Shape { .. })
    ));
    let _: &TwoTerminalSystem = &base;
}

#[test]
fn decimation_fails_closed_at_band_centre_and_agrees_elsewhere() {
    // Decimation loses precision at E = 0 with eta = 1e-9 (design note amendment 1);
    // the surface Dyson gate must reject it instead of returning a wrong value.
    let sys = fixtures::chain_with_device(1.0, &[2.0]);
    let dec = SolverSettings {
        surface_method: SurfaceMethod::Decimation,
        ..SolverSettings::default()
    };
    assert!(matches!(
        transmission_at(&sys, 0.0, &dec),
        Err(GreensError::SolveFailed { .. })
    ));
    let modes = SolverSettings::default();
    for e in [-1.3, -0.7, 0.45, 1.1, 1.7] {
        let a = transmission_at(&sys, e, &dec).unwrap().transmission;
        let b = transmission_at(&sys, e, &modes).unwrap().transmission;
        assert!((a - b).abs() <= 1e-8, "E = {e}: decimation {a} modes {b}");
    }
}

/// Review of PR #223 (fixture by the reviewer): two channels whose crossings at
/// E = 0 coincide in k with opposite slopes. A count based on the number of
/// eigenvalues below E cancels them; the mode-velocity count must give 2.
#[test]
fn coincident_opposite_slope_crossings_are_counted() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let ph = C64::from_polar(1.0, 0.123);
    let h01 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => ph,
        (1, 1) => ph * -0.7,
        _ => C64::new(0.0, 0.0),
    });
    let lead = Lead {
        h00: Mat::zeros(2, 2),
        h01: h01.clone(),
    };
    let sys = TwoTerminalSystem {
        device: Mat::zeros(2, 2),
        left: lead.clone(),
        v_left_device: h01.clone(),
        right: lead.clone(),
        v_device_right: h01,
        energy_unit: "t".into(),
    };
    // Two modes at the same Bloch factor: a degenerate cluster cannot be
    // certified in floating point (amendment 7), so the count is 2 or unresolved,
    // never 0; T is unaffected.
    match open_channels(&lead, 0.0) {
        Ok(c) => assert_eq!(c, 2),
        Err(e) => println!("coincident crossings unresolved: {e}"),
    }
    let p = transmission_at(&sys, 0.0, &SolverSettings::default()).unwrap();
    assert!(matches!(p.open_channels_left, None | Some(2)));
    assert!(
        (p.transmission - 1.99999999757).abs() <= 1e-6,
        "T = {}",
        p.transmission
    );
}

/// Review of PR #223: the single-energy entry point validates its input.
#[test]
fn single_energy_entry_point_validates() {
    let s = SolverSettings::default();
    let mut shape = fixtures::chain_with_device(1.0, &[0.0]);
    shape.v_left_device = Mat::zeros(1, 3);
    assert!(matches!(
        transmission_at(&shape, 0.3, &s),
        Err(GreensError::Shape { .. })
    ));
    let mut herm = fixtures::chain_with_device(1.0, &[0.0, 0.0]);
    herm.device[(0, 1)] = C64::new(0.0, 0.7);
    herm.device[(1, 0)] = C64::new(0.0, 0.7);
    assert!(matches!(
        transmission_at(&herm, 0.3, &s),
        Err(GreensError::NotHermitian { .. })
    ));
}

/// Second review of PR #223 (reviewer fixture): a slow but resolvable mode
/// (hopping 1e-8) must be counted, so that T <= min(N_L, N_R) holds.
#[test]
fn slow_resolvable_mode_is_counted() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let h01 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => C64::new(1.0, 0.0),
        (1, 1) => C64::new(1e-8, 0.0),
        _ => C64::new(0.0, 0.0),
    });
    let lead = Lead {
        h00: Mat::zeros(2, 2),
        h01: h01.clone(),
    };
    let sys = TwoTerminalSystem {
        device: Mat::zeros(2, 2),
        left: lead.clone(),
        v_left_device: h01.clone(),
        right: lead.clone(),
        v_device_right: h01,
        energy_unit: "t".into(),
    };
    // Both bands cross E = 0 at the same k: a degenerate cluster, so 2 or
    // unresolved, never an undercount; T stays within the channel bound.
    match open_channels(&lead, 0.0) {
        Ok(c) => assert_eq!(c, 2),
        Err(e) => println!("slow degenerate fixture unresolved: {e}"),
    }
    let s = SolverSettings {
        eta: 1e-12,
        ..SolverSettings::default()
    };
    let p = transmission_at(&sys, 0.0, &s).unwrap();
    assert!(matches!(p.open_channels_left, None | Some(2)));
    assert!(p.transmission <= 2.0 + 1e-9, "T = {}", p.transmission);
}

/// Exact band-edge control: at E = +-2|t| of a single chain the two roots form a
/// double root that cannot be certified in double precision (it is
/// indistinguishable from two distinct modes a few ulp inside the band), so the
/// count must be unresolved, never a number; just inside the band it is 1.
#[test]
fn exact_band_edge_is_unresolved_not_miscounted() {
    use dft_negf::two_terminal::open_channels;
    let sys = fixtures::chain_with_device(1.0, &[0.0]);
    assert!(open_channels(&sys.left, 2.0).is_err());
    assert!(open_channels(&sys.left, -2.0).is_err());
    assert_eq!(open_channels(&sys.left, 1.999).unwrap(), 1);
    assert_eq!(open_channels(&sys.left, 2.001).unwrap(), 0);
    // the solver still returns T at the edge, with the count marked unresolved
    let p = transmission_at(&sys, 2.0, &SolverSettings::default()).unwrap();
    assert!(p.open_channels_left.is_none() && p.channel_note.is_some());
}

/// Third review of PR #223 (reviewer fixture): a narrow band with a large
/// mode hopping norm. H01 = [[0, 1], [d, 0]], d = 5e-7, E = sqrt(1 + d^2) is
/// mid-band with two right- and two left-moving modes per lead; small velocity
/// alone must not be read as a band edge.
#[test]
fn narrow_band_off_diagonal_hopping_is_counted() {
    use dft_negf::two_terminal::{Lead, SurfaceMethod, open_channels};
    let d = 5e-7;
    let h01 = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 1) => C64::new(1.0, 0.0),
        (1, 0) => C64::new(d, 0.0),
        _ => C64::new(0.0, 0.0),
    });
    let lead = Lead {
        h00: Mat::zeros(2, 2),
        h01: h01.clone(),
    };
    let sys = TwoTerminalSystem {
        device: Mat::zeros(2, 2),
        left: lead.clone(),
        v_left_device: h01.clone(),
        right: lead.clone(),
        v_device_right: h01,
        energy_unit: "t".into(),
    };
    let e = (1.0f64 + d * d).sqrt();
    assert_eq!(open_channels(&lead, e).unwrap(), 2);
    let s = SolverSettings {
        eta: 5e-11,
        surface_method: SurfaceMethod::Decimation,
        ..SolverSettings::default()
    };
    let p = transmission_at(&sys, e, &s).unwrap();
    assert_eq!(
        (p.open_channels_left, p.open_channels_right),
        (Some(2), Some(2))
    );
    assert!(p.transmission <= 2.0 + 1e-6, "T = {}", p.transmission);
}

/// Fourth review of PR #223 (reviewer fixture): a band-edge pair and a separate
/// slow open mode share a Bloch factor. H00 = diag(-2, 2, 0),
/// H01 = diag(1, 1, i 1e-8), E = 0: expected one right-moving channel.
#[test]
fn edge_pair_does_not_mask_open_mode_in_same_group() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let h00 = Mat::from_fn(3, 3, |i, j| {
        if i == j {
            C64::new([-2.0, 2.0, 0.0][i], 0.0)
        } else {
            C64::new(0.0, 0.0)
        }
    });
    let h01 = Mat::from_fn(3, 3, |i, j| match (i, j) {
        (0, 0) | (1, 1) => C64::new(1.0, 0.0),
        (2, 2) => C64::new(0.0, 1e-8),
        _ => C64::new(0.0, 0.0),
    });
    // exact count 1, or unresolved (a band-edge pair shares the Bloch factor);
    // never 0 (review of PR #223)
    match open_channels(&Lead { h00, h01 }, 0.0) {
        Ok(c) => assert_eq!(c, 1),
        Err(e) => println!("mixed edge/slow fixture unresolved: {e}"),
    }
}

/// Counterexamples from the gpt-6-astra review of 0a45671a: the count must be
/// exact or a typed error, never a wrong value.
#[test]
fn astra_counterexamples_are_exact_or_unresolved() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let c = |re: f64, im: f64| C64::new(re, im);
    type Case = (&'static str, Mat<C64>, Mat<C64>, f64, usize);
    let cases: Vec<Case> = vec![
        // open scalar chain 2^-44 inside its band edge
        (
            "near-edge chain",
            Mat::from_fn(1, 1, |_, _| c(0.0, 0.0)),
            Mat::from_fn(1, 1, |_, _| c(1.0, 0.0)),
            2.0 - 2f64.powi(-44),
            1,
        ),
        // small avoided-crossing gap, evanescent roots 2.5e-7 from the unit circle
        (
            "gap 5e-7",
            Mat::from_fn(2, 2, |i, j| if i != j { c(5e-7, 0.0) } else { c(0.0, 0.0) }),
            Mat::from_fn(2, 2, |i, j| match (i, j) {
                (0, 0) => c(0.0, 1.0),
                (1, 1) => c(0.0, -1.0),
                _ => c(0.0, 0.0),
            }),
            0.0,
            0,
        ),
        // separated evanescent roots sharing an approximate null direction
        (
            "evanescent pairs",
            Mat::from_fn(2, 2, |i, j| match (i, j) {
                (0, 0) => c(0.001, 0.0),
                (1, 1) => c(0.004, 0.0),
                _ => c(0.00200000225, 0.0),
            }),
            Mat::from_fn(2, 2, |i, j| match (i, j) {
                (0, 0) => c(0.0, 1.0),
                (1, 1) => c(0.0, -4.0),
                _ => c(0.0, 0.0),
            }),
            0.0,
            0,
        ),
    ];
    let mut cases = cases;
    // second Astra review (69ac899b): gapped SSH chain with singular inter-cell
    // hopping, gap 1e-11 (truth 0; 69ac899b returned 1), and a 1e-11 avoided crossing
    cases.push((
        "SSH 1e-11 gap",
        Mat::from_fn(2, 2, |i, j| {
            if i != j {
                c(1.00000000001, 0.0)
            } else {
                c(0.0, 0.0)
            }
        }),
        Mat::from_fn(2, 2, |i, j| {
            if (i, j) == (0, 1) {
                c(1.0, 0.0)
            } else {
                c(0.0, 0.0)
            }
        }),
        0.0,
        0,
    ));
    cases.push((
        "gap 1e-11",
        Mat::from_fn(
            2,
            2,
            |i, j| if i != j { c(1e-11, 0.0) } else { c(0.0, 0.0) },
        ),
        Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) => c(1.0, 0.0),
            (1, 1) => c(-1.0, 0.0),
            _ => c(0.0, 0.0),
        }),
        0.0,
        0,
    ));
    cases.push((
        "weak orbital beside a gap",
        Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 1) | (1, 0) => c(1e-8, 0.0),
            (2, 2) => c(1e-6, 0.0),
            _ => c(0.0, 0.0),
        }),
        Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 0) => c(1.0, 0.0),
            (1, 1) => c(-1.0, 0.0),
            _ => c(0.0, 0.0),
        }),
        0.0,
        0,
    ));
    for (name, h00, h01, e, want) in cases {
        match open_channels(&Lead { h00, h01 }, e) {
            Ok(got) => assert_eq!(got, want, "{name}: wrong certified count"),
            Err(err) => println!("{name}: unresolved ({err})"),
        }
    }
}

/// Review of PR #223: the certified count must not depend on the energy unit.
/// Scalar chain at its band centre (1 channel) and just outside its band
/// (0 channels), and a rotated two-band lead, at scales 1e-16 ... 1e16.
#[test]
fn channel_count_is_invariant_under_energy_rescaling() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let s1 = |x: f64| Mat::from_fn(1, 1, |_, _| C64::new(x, 0.0));
    for scale in [1e-16, 1e-8, 1.0, 1e8, 1e16] {
        let lead = Lead {
            h00: s1(0.0),
            h01: s1(scale),
        };
        assert_eq!(
            open_channels(&lead, 0.0).unwrap(),
            1,
            "scale {scale:e}, band centre"
        );
        assert_eq!(
            open_channels(&lead, 2.001 * scale).unwrap(),
            0,
            "scale {scale:e}, outside"
        );
        assert_eq!(
            open_channels(&lead, 1.3 * scale).unwrap(),
            1,
            "scale {scale:e}, in band"
        );
        // rotated two-band lead: bands eps_a + 2 t_a cos k with (eps, t) = (0, 1), (0.4, 0.5)
        let (c, s) = (0.6f64, 0.8f64);
        let u = Mat::from_fn(2, 2, |i, j| C64::new([[c, -s], [s, c]][i][j], 0.0));
        let ut = Mat::from_fn(2, 2, |i, j| u[(j, i)]);
        let d0 = Mat::from_fn(2, 2, |i, j| {
            if i == j {
                C64::new([0.0, 0.4][i] * scale, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let d1 = Mat::from_fn(2, 2, |i, j| {
            if i == j {
                C64::new([1.0, 0.5][i] * scale, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let lead2 = Lead {
            h00: &u * &d0 * &ut,
            h01: &u * &d1 * &ut,
        };
        assert_eq!(
            open_channels(&lead2, 0.2 * scale).unwrap(),
            2,
            "scale {scale:e}, two bands"
        );
        assert_eq!(
            open_channels(&lead2, 1.6 * scale).unwrap(),
            1,
            "scale {scale:e}, one band"
        );
    }
}

/// Review of PR #223: direct calls validate shapes and finiteness.
#[test]
fn open_channels_validates_input() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let bad = Lead {
        h00: Mat::zeros(1, 1),
        h01: Mat::zeros(0, 0),
    };
    assert!(matches!(
        open_channels(&bad, 0.0),
        Err(GreensError::Shape { .. })
    ));
    let nan = Lead {
        h00: Mat::from_fn(1, 1, |_, _| C64::new(f64::NAN, 0.0)),
        h01: Mat::from_fn(1, 1, |_, _| C64::new(1.0, 0.0)),
    };
    assert!(matches!(
        open_channels(&nan, 0.0),
        Err(GreensError::NonFinite { .. })
    ));
    let ok = Lead {
        h00: Mat::zeros(1, 1),
        h01: Mat::from_fn(1, 1, |_, _| C64::new(1.0, 0.0)),
    };
    assert!(matches!(
        open_channels(&ok, f64::NAN),
        Err(GreensError::NonFinite { .. })
    ));
    let empty = Lead {
        h00: Mat::zeros(0, 0),
        h01: Mat::zeros(0, 0),
    };
    assert!(matches!(
        open_channels(&empty, 0.0),
        Err(GreensError::Shape { .. })
    ));
}

/// Review of PR #223 on f0aa300d: a common energy offset (E and H00 shifted
/// together) must not change the certified count; only E - H00 enters.
#[test]
fn channel_count_is_invariant_under_energy_offset() {
    use dft_negf::two_terminal::{Lead, open_channels};
    let s1 = |x: f64| Mat::from_fn(1, 1, |_, _| C64::new(x, 0.0));
    for t in [1e-16, 1e-8, 1.0, 1e8] {
        for off in [0.0, 1.0, -3.7, 1e3, 2f64.powi(54), -1e12] {
            // band centre, inside the band and outside the band, all relative to the offset
            for (x, want) in [(0.0, 1), (1.3, 1), (2.001, 0)] {
                let e = off + x * t;
                let lead = Lead {
                    h00: s1(off),
                    h01: s1(t),
                };
                // what the input actually encodes after rounding
                let ratio = (e - off) / (2.0 * t);
                let truth = if ratio.abs() < 1.0 { 1 } else { 0 };
                match open_channels(&lead, e) {
                    Ok(c) => {
                        assert_eq!(c, truth, "t {t:e}, offset {off:e}, x {x} (nominal {want})")
                    }
                    Err(err) => assert!(
                        ratio.abs() > 0.999 && ratio.abs() < 1.001,
                        "t {t:e}, offset {off:e}, x {x}: unresolved away from an edge: {err}"
                    ),
                }
            }
        }
    }
    // reviewer's cases: H01 = 1e-16, H00 = E = 1 (band centre) and H01 = 1, H00 = E = 2^54
    for (t, e) in [(1e-16, 1.0), (1.0, 2f64.powi(54))] {
        let lead = Lead {
            h00: s1(e),
            h01: s1(t),
        };
        assert_eq!(
            open_channels(&lead, e).unwrap(),
            1,
            "t {t:e}, H00 = E = {e:e}"
        );
    }
    // d = 2^-52, E = 1.3125, H00 = E - d, H01 = 9d/16: (E - H00)/(2 H01) = 8/9, in band
    let d = 2f64.powi(-52);
    let lead = Lead {
        h00: s1(1.3125 - d),
        h01: s1(9.0 * d / 16.0),
    };
    assert_eq!(open_channels(&lead, 1.3125).unwrap(), 1);
    // overflow of E - H00 is a typed error
    let lead = Lead {
        h00: s1(-f64::MAX),
        h01: s1(1.0),
    };
    assert!(matches!(
        open_channels(&lead, f64::MAX),
        Err(GreensError::NonFinite { .. })
    ));
}
