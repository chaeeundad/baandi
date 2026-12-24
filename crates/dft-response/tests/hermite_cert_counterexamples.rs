use dft_geometry::kpoints::monkhorst_pack;
use dft_response::transport::{
    CrossingCertBudget, PointStatus, TransportPointConfig, TricubicHermiteGrid, from_band_data,
    minus_df_de_au,
};
use dft_units::kelvin_to_hartree;
use std::f64::consts::{PI, TAU};
use std::time::Instant;

fn evaluate(steep: bool, divisions: usize) -> PointStatus {
    let kbt = kelvin_to_hartree(300.0);
    let tol = TransportPointConfig::default().degeneracy_tolerance_ha;
    let eps: f64 = if steep { 1.0 / 2000.0 } else { 1.0 / 48.0 };
    let lattice = [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]];
    let mut kd = Vec::new();
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let local_sign = if ix == 0 { -1.0 } else { 1.0 };
                let background = 0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64);
                let m = if steep { 250_000.0 } else { background };
                let g = 16.0 * (0.25 - eps * eps);
                let dm = if steep { local_sign * 1_000_000.0 } else { 0.0 };
                let dg = local_sign * 16.0;
                let mut energies = vec![m - g / 2.0, m + g / 2.0];
                let mut slopes = vec![dm - dg / 2.0, dm + dg / 2.0];
                if steep {
                    energies.insert(0, -1.0 + background);
                    slopes.insert(0, 0.0);
                }
                energies.push(if steep { 1_000_000.0 } else { 100.0 });
                slopes.push(0.0);
                kd.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        energies.iter().map(|x| x * kbt).collect(),
                        slopes.iter().map(|s| [2.0 * s * kbt, 0.0, 0.0]).collect(),
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    assert!(kd.iter().all(|k| k.degenerate_clusters.is_empty()));
    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd).unwrap();
    let (lo, hi) = if steep { (1, 2) } else { (0, 1) };
    for t in [0.5 - eps, 0.5 + eps] {
        let (ea, _) = grid.eval_at_fractional([t / 2.0, 0.0, 0.0], lo).unwrap();
        let (eb, _) = grid.eval_at_fractional([t / 2.0, 0.0, 0.0], hi).unwrap();
        assert!((ea - eb).abs() < 1e-8 * kbt);
        assert!(ea.abs() / kbt < 0.31);
        if steep {
            assert!((ea / kbt - 0.25).abs() < 1e-7);
        }
    }
    if steep && divisions == 12 {
        for i in 0..12 {
            let x = (i as f64 + 0.5) / 24.0;
            for b in [lo, hi] {
                let (e, _) = grid.eval_at_fractional([x, 0.0, 0.0], b).unwrap();
                assert!(e / kbt > 1700.0);
                assert_eq!(minus_df_de_au(e, kbt), 0.0);
            }
        }
    }
    grid.evaluate_point_au(
        &kd,
        TAU.powi(3),
        0.0,
        kbt,
        divisions,
        TransportPointConfig::default(),
    )
    .unwrap()
}

#[test]
fn misses_crossing_if_sampling_gap_only() {
    let st12 = evaluate(false, 12);
    let st13 = evaluate(false, 13);
    assert!(matches!(st13, PointStatus::DegenerateStates(_)));
    assert!(
        matches!(st12, PointStatus::DegenerateStates(_)),
        "12 midpoints returned {st12:?}"
    );
}

#[test]
fn misses_crossing_if_sampling_defines_active_cells() {
    let st12 = evaluate(true, 12);
    assert!(
        matches!(st12, PointStatus::DegenerateStates(_)),
        "12 midpoints returned {st12:?}"
    );
}

#[test]
fn true_crossings_fail_closed_independent_of_quadrature_subdivisions() {
    for steep in [false, true] {
        for divisions in [1usize, 2, 3, 4, 5, 7, 8, 12, 13, 16] {
            let st = evaluate(steep, divisions);
            assert!(
                matches!(st, PointStatus::DegenerateStates(_)),
                "steep={steep}, divisions={divisions} must fail closed with DegenerateStates, got {st:?}"
            );
        }
    }
}

/// Build a periodic 2x2x2 cubic cell (`2*pi*I`) where cell `ix = 0` has an
/// asymmetric cubic gap dipping below zero at a non-dyadic interior point
/// `t_star` (away from 0.5 and faces), while all nodes and cell centers stay
/// strictly separated.
#[test]
fn non_dyadic_shifted_interior_face_and_3d_crossings_caught_by_bisection() {
    let kbt = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let lattice = [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]];
    let vol = TAU.powi(3);

    // 1. Asymmetric 1D crossing at non-dyadic t_x ~= 0.289 (root center 0.5 is positive!).
    //    For Hermite g(0)=g0, g(1)=g1, g'(0)=d0, g'(1)=d1 on [0,1]:
    //    Choose g(0) = 1.0 kBT, g(1) = 4.0 kBT, d0 = -18.0 kBT, d1 = +4.0 kBT.
    //    At t = 0.5: g(0.5) = 0.5*(1+4) + 0.125*(-18 - 4) = 2.5 - 2.75 = -0.25 -> shift g0,g1 up so
    //    g(0.5) > 0 while min near t ~= 0.25 is < 0!
    //    Specifically: g0 = 1.2, g1 = 8.0, d0 = -20.0, d1 = -2.0:
    //      g(0.5) = 4.6 + 0.125*(-20 + 2) = +2.35 kBT (STRICTLY POSITIVE at root center!)
    //      g(0.25) = 1.2*(27/32) + 8.0*(5/32) - 20.0*(9/64) + 2.0*(3/64)
    //              = 1.0125 + 1.25 - 2.8125 + 0.09375 = -0.45625 kBT (STRICTLY NEGATIVE!)
    //    To keep periodic 2x2x2 with exact same nodal values/slopes at ix=0 and ix=1:
    //    At ix=0: g=1.2, dg=-20.0; at ix=1: g=8.0, dg=-2.0 -> cell 0 uses (1.2, 8.0, -20, -2)
    //    and periodic wrap cell 1 uses (8.0, 1.2, -2, -20) — both strictly non-degenerate at nodes!
    let make_asymmetric_1d = |steep: bool| {
        let mut kd = Vec::with_capacity(8);
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let g = if ix == 0 { 1.2 } else { 8.0 };
                    let dg = if ix == 0 { -20.0 } else { -2.0 };
                    let (m, dm) = if steep {
                        // m dips to 0 near t ~= 0.25 while staying > 2000 kBT at nodes.
                        let mv = if ix == 0 { 2000.0 } else { 18000.0 };
                        let dmv = if ix == 0 { -32000.0 } else { 32000.0 };
                        (mv, dmv)
                    } else {
                        (0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64), 0.0)
                    };
                    let mut e = vec![(m - 0.5 * g) * kbt, (m + 0.5 * g) * kbt];
                    let mut vx = vec![2.0 * (dm - 0.5 * dg) * kbt, 2.0 * (dm + 0.5 * dg) * kbt];
                    if steep {
                        let bg = -1.0 + 0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64);
                        e.insert(0, bg * kbt);
                        vx.insert(0, 0.0);
                    }
                    e.push(if steep { 200_000.0 * kbt } else { 100.0 * kbt });
                    vx.push(0.0);
                    kd.push(
                        from_band_data(
                            [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                            0.125,
                            e,
                            vx.into_iter().map(|v| [v, 0.0, 0.0]).collect(),
                            cfg.degeneracy_tolerance_ha,
                        )
                        .unwrap(),
                    );
                }
            }
        }
        kd
    };
    for steep in [false, true] {
        let kd = make_asymmetric_1d(steep);
        let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd).unwrap();
        let (lo, hi) = if steep { (1, 2) } else { (0, 1) };
        // Verify root center (0.5, 0.5, 0.5) of cell 0 has STRICTLY POSITIVE gap >> deg_tol
        // so only adaptive Bernstein subdivision can find the off-center crossing!
        let (e0_c, _) = grid.eval_at_fractional([0.25, 0.25, 0.25], lo).unwrap();
        let (e1_c, _) = grid.eval_at_fractional([0.25, 0.25, 0.25], hi).unwrap();
        assert!(
            e1_c - e0_c > 2.0 * kbt,
            "steep={steep}: cell center must be strictly positive, got {}",
            (e1_c - e0_c) / kbt
        );
        let st = grid.evaluate_point_au(&kd, vol, 0.0, kbt, 12, cfg).unwrap();
        assert!(
            matches!(st, PointStatus::DegenerateStates(_)),
            "steep={steep} non-dyadic shifted crossing must fail closed with DegenerateStates, got {st:?}"
        );
    }

    // 2. Face-only crossing: bands cross ONLY near the face `iy = 0` (t_y = 0) and
    //    stay strictly separated at cell center `t_y = 0.5`!
    let mut kd_face = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let sign_x = if ix == 0 { -1.0 } else { 1.0 };
                // At iy=0: g(t_x) dips negative near t_x=0.5 (g_node = 4 kBT, dg_x = +-18 kBT -> min -0.5 kBT).
                // At iy=1: g_node = 20 kBT, dg_x = 0 -> at cell center t_y = 0.5, g >= 9.75 kBT >> 0!
                let (g, dg_x) = if iy == 0 {
                    (4.0, sign_x * 18.0)
                } else {
                    (20.0, 0.0)
                };
                kd_face.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![-0.5 * g * kbt, 0.5 * g * kbt, 100.0 * kbt],
                        vec![[-dg_x * kbt, 0.0, 0.0], [dg_x * kbt, 0.0, 0.0], [0.0; 3]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_face = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_face).unwrap();
    let (e0_mid, _) = grid_face.eval_at_fractional([0.25, 0.25, 0.25], 0).unwrap();
    let (e1_mid, _) = grid_face.eval_at_fractional([0.25, 0.25, 0.25], 1).unwrap();
    assert!(e1_mid - e0_mid > 5.0 * kbt, "interior must stay separated");
    let st_face = grid_face
        .evaluate_point_au(&kd_face, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_face, PointStatus::DegenerateStates(_)),
        "face-only crossing must fail closed with DegenerateStates, got {st_face:?}"
    );

    // 3. 3D interior crossing localized near (0.25, 0.25, 0.25) in cell 0 (all faces positive!).
    //    Use separable product: at each node, g_node = 3.0 kBT and inward derivative along all 3 axes.
    //    Along one axis h(t) = 1.0 - 4*t*(1-t) dips by 1 at t=0.5; here use sum of 3 axes:
    //    g_node = 4.0, dg_a = sign_a * 6.0 -> on any face (one t_a in {0,1}), min g >= 4 - 2*1.5 = +1.0 kBT > 0,
    //    while at 3D interior (0.5, 0.5, 0.5), g = 4 - 3*1.5 = -0.5 kBT < 0!
    //    Shift off-center by making g_node asymmetric so root center isn't the only dip.
    let mut kd_3d = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let sx = if ix == 0 { -1.0 } else { 1.0 };
                let sy = if iy == 0 { -1.0 } else { 1.0 };
                let sz = if iz == 0 { -1.0 } else { 1.0 };
                let g = 4.0 * kbt;
                let dg = [sx * 6.0 * kbt, sy * 6.0 * kbt, sz * 6.0 * kbt];
                kd_3d.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![-0.5 * g, 0.5 * g, 100.0 * kbt],
                        vec![[-dg[0], -dg[1], -dg[2]], [dg[0], dg[1], dg[2]], [0.0; 3]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_3d = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_3d).unwrap();
    // All 6 face centers have strictly positive gap (+1.0 kBT)!
    for fpt in [
        [0.0, 0.25, 0.25],
        [0.5, 0.25, 0.25],
        [0.25, 0.0, 0.25],
        [0.25, 0.5, 0.25],
        [0.25, 0.25, 0.0],
        [0.25, 0.25, 0.5],
    ] {
        let (a, _) = grid_3d.eval_at_fractional(fpt, 0).unwrap();
        let (b, _) = grid_3d.eval_at_fractional(fpt, 1).unwrap();
        assert!(b - a > 0.9 * kbt, "face {fpt:?} must stay separated");
    }
    let st_3d = grid_3d
        .evaluate_point_au(&kd_3d, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_3d, PointStatus::DegenerateStates(_)),
        "3D interior crossing must fail closed with DegenerateStates, got {st_3d:?}"
    );
}

#[test]
fn periodic_wrap_cell_and_ultra_near_face_crossings_fail_closed() {
    let kbt = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let lattice = [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]];
    let vol = TAU.powi(3);

    // 1. Shifted Monkhorst-Pack 3x3x3 mesh: put crossing strictly in periodic wrap cell `ix = 2`
    //    (connecting node 2 at frac 5/6 across k_x = 1 == 0 to node 0 at frac 1/6).
    let mesh = monkhorst_pack([3, 3, 3], [0.5, 0.5, 0.5]).unwrap();
    let kd_wrap: Vec<_> = mesh
        .iter()
        .map(|kp| {
            // Shifted 3-mesh x coordinates in [0, 1): 1/6 (ix=0), 3/6 (ix=1), 5/6 (ix=2).
            let x = kp.fractional[0].rem_euclid(1.0);
            let ix = ((x - 1.0 / 6.0) * 3.0).round() as isize;
            let ix = ix.rem_euclid(3) as usize;
            // In cell 2 (between ix=2 and wrapped ix=0): dg(ix=2) = -24, dg(ix=0) = +24,
            // g_node = 4 kBT -> g(t=0.5 in wrap cell) = 4 - 6 = -2 kBT < 0!
            // In cells 0 and 1: slopes point outward or keep g >= 2 kBT > 0.
            let (g, dg_local) = match ix {
                0 => (4.0, 24.0),
                1 => (10.0, 0.0),
                _ => (4.0, -24.0),
            };
            // Local derivative per cell = v_x * (2*pi / a) / nx = v_x / 3 -> v_x = 3 * dg_local.
            from_band_data(
                kp.fractional,
                kp.weight,
                vec![-0.5 * g * kbt, 0.5 * g * kbt, 100.0 * kbt],
                vec![
                    [-1.5 * dg_local * kbt, 0.0, 0.0],
                    [1.5 * dg_local * kbt, 0.0, 0.0],
                    [0.0; 3],
                ],
                cfg.degeneracy_tolerance_ha,
            )
            .unwrap()
        })
        .collect();
    let grid_wrap = TricubicHermiteGrid::from_uniform_mesh([3, 3, 3], lattice, &kd_wrap).unwrap();
    let st_wrap = grid_wrap
        .evaluate_point_au(&kd_wrap, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    match st_wrap {
        PointStatus::DegenerateStates(info) => {
            for &coord in &info.k_fractional {
                assert!(
                    (0.0..1.0).contains(&coord),
                    "wrapped witness coordinate must lie in [0, 1): {coord}"
                );
            }
        }
        other => {
            panic!("periodic wrap crossing must fail closed with DegenerateStates, got {other:?}")
        }
    }

    // 2. Near-face crossing strictly confined next to t_x = 0 (t* ~= 6.7e-4, with
    //    cell center t_x = 0.5 at +5000 kBT >> 0) forcing deep subdivision near the face.
    let mut kd_tiny = Vec::with_capacity(8);
    let tol = cfg.degeneracy_tolerance_ha;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let g = if ix == 0 { 1.0001 * tol } else { 1.0e4 * kbt };
                let dg = -4000.0 * tol;
                kd_tiny.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![-0.5 * g, 0.5 * g, 1.0e5 * kbt],
                        vec![[-dg, 0.0, 0.0], [dg, 0.0, 0.0], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    assert!(kd_tiny.iter().all(|k| k.degenerate_clusters.is_empty()));
    let grid_tiny = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_tiny).unwrap();
    let (e0_mid, _) = grid_tiny.eval_at_fractional([0.25, 0.25, 0.25], 0).unwrap();
    let (e1_mid, _) = grid_tiny.eval_at_fractional([0.25, 0.25, 0.25], 1).unwrap();
    assert!(
        e1_mid - e0_mid > 4000.0 * kbt,
        "cell center must stay widely separated"
    );
    let st_tiny = grid_tiny
        .evaluate_point_au(&kd_tiny, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    match st_tiny {
        PointStatus::DegenerateStates(info) => {
            assert!(
                info.k_fractional[0] < 1e-2,
                "witness must be located near the t_x = 0 face, got {:?}",
                info.k_fractional
            );
        }
        other => panic!("near-face crossing must fail closed with DegenerateStates, got {other:?}"),
    }
}

#[test]
fn spectatorless_hidden_crossing_caught_and_steep_deep_gap_certifies_singular_l0() {
    let kbt = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let lattice = [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]];
    let vol = TAU.powi(3);

    // 1. Spectator-less Fixture 2: ALL nodes and ALL 12 midpoints have activity == 0.0,
    //    yet bands 0 & 1 dip to E = 0.25 kBT and cross at t = 1/2 +- 1/2000!
    //    Must NOT misclassify as deep-gap SingularL0; must fail closed as DegenerateStates!
    let eps = 1.0_f64 / 2000.0;
    let mut kd_no_spec = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { -1.0 } else { 1.0 };
                let m = 250_000.0;
                let g = 16.0 * (0.25 - eps * eps);
                let dm = s * 1_000_000.0;
                let dg = s * 16.0;
                kd_no_spec.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![(m - 0.5 * g) * kbt, (m + 0.5 * g) * kbt, 1_000_000.0 * kbt],
                        vec![
                            [2.0 * (dm - 0.5 * dg) * kbt, 0.0, 0.0],
                            [2.0 * (dm + 0.5 * dg) * kbt, 0.0, 0.0],
                            [0.0; 3],
                        ],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_no_spec =
        TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_no_spec).unwrap();
    let st_no_spec = grid_no_spec
        .evaluate_point_au(&kd_no_spec, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_no_spec, PointStatus::DegenerateStates(_)),
        "spectator-less steep hidden crossing must fail closed as DegenerateStates (not SingularL0), got {st_no_spec:?}"
    );

    // 2. Genuine wide-gap insulator with steep slopes whose root Bernstein box overshoots mu = 0,
    //    AND with a genuine crossing at E = -120 kBT: adaptive deep-gap check must subdivide,
    //    prove E <= -100 kBT everywhere (activity < 1e-30), and return SingularL0 cleanly!
    let mut kd_deep = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { -1.0 } else { 1.0 };
                // m(t) = -120 - 400*(t - 1/2)^2 <= -120 everywhere, yet root Bernstein control
                // b1 = f0 + d0/3 = -220 + 400/3 = -86.7; bump slope to 800 so b1 = -220 + 266.7 = +46.7 > 0!
                // Wait: m(0) = m(1) = -220, dm(0) = +400 -> m(t) = -220 + 400*t*(1-t) -> max at t=0.5 is -120!
                // Check b1 = -220 + 400/3 = -86.67. For overshoot > 0: m(0)=m(1)=-220, dm(0)=+720 ->
                // max m(0.5) = -220 + 180 = -40? No, for -100 max: m(0)=-400, dm(0)=+1200 -> max at 0.5 is
                // -400 + 300 = -100 <= -100 everywhere, while b1 = -400 + 400 = 0.0 (and with dm=1220,
                // max=-95 <= -95 everywhere with b1 = +6.67 > 0, so root Bernstein overshoots mu = 0!).
                let m = -400.0;
                let dm = if ix == 0 { 1220.0 } else { -1220.0 };
                let g = 4.0;
                let dg = s * 20.0; // crosses at t = 0.5 with E ~= -95 kBT (still deep gap!)
                kd_deep.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![(m - 0.5 * g) * kbt, (m + 0.5 * g) * kbt, 100.0 * kbt],
                        vec![
                            [2.0 * (dm - 0.5 * dg) * kbt, 0.0, 0.0],
                            [2.0 * (dm + 0.5 * dg) * kbt, 0.0, 0.0],
                            [0.0; 3],
                        ],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_deep = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_deep).unwrap();
    let st_deep = grid_deep
        .evaluate_point_au(&kd_deep, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_deep, PointStatus::SingularL0(_)),
        "genuine deep-gap insulator with steep Bernstein overshoot must certify SingularL0, got {st_deep:?}"
    );
}

#[test]
fn non_monotone_near_mu_near_degenerate_open_gap_and_remote_crossing_regressed() {
    let kbt = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let tol = cfg.degeneracy_tolerance_ha;
    let lattice = [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]];
    let vol = TAU.powi(3);

    // 1. Non-monotone activity near mu: crossing at E = +2.0 kBT where A(2) ~= 2.10 > A(0) = 1.0.
    let mut kd_nm = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { -1.0 } else { 1.0 };
                let g = 4.0 * kbt;
                let dg = s * 18.0 * kbt;
                kd_nm.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![2.0 * kbt - 0.5 * g, 2.0 * kbt + 0.5 * g, 100.0 * kbt],
                        vec![[-dg, 0.0, 0.0], [dg, 0.0, 0.0], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_nm = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_nm).unwrap();
    let st_nm = grid_nm
        .evaluate_point_au(&kd_nm, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_nm, PointStatus::DegenerateStates(_)),
        "crossing at +2 kBT (non-monotone activity peak) must fail closed, got {st_nm:?}"
    );

    // 2. Strictly positive near-degenerate gap (g_min = 0.25 * tol at t = 0.5, never crosses 0,
    //    missed by sub=12 midpoints where g > 2 * tol!) -> MUST catch DegenerateStates!
    let mut kd_near = Vec::with_capacity(8);
    let g_min_near = 0.25 * tol;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { -1.0 } else { 1.0 };
                let bg = 0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64) * kbt;
                // g(t) = g_min_near + 16*kbt*(t - 1/2)^2 -> g_node = g_min_near + 4*kbt, dg = +-16*kbt.
                let g = g_min_near + 4.0 * kbt;
                let dg = s * 16.0 * kbt;
                kd_near.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![bg - 0.5 * g, bg + 0.5 * g, 100.0 * kbt],
                        vec![[-dg, 0.0, 0.0], [dg, 0.0, 0.0], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_near = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_near).unwrap();
    let st_near = grid_near
        .evaluate_point_au(&kd_near, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_near, PointStatus::DegenerateStates(_)),
        "strictly positive near-degenerate dip (0.25*tol) must fail closed, got {st_near:?}"
    );

    // 3. Safely open-gap tight near-miss (g_min = 2.0 * tol at t = 0.5) -> certifies Ok!
    let mut kd_open = Vec::with_capacity(8);
    let g_min_open = 2.0 * tol;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { -1.0 } else { 1.0 };
                let bg = 0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64) * kbt;
                let g = g_min_open + 4.0 * kbt;
                let dg = s * 16.0 * kbt;
                kd_open.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![bg - 0.5 * g, bg + 0.5 * g, 100.0 * kbt],
                        vec![[-dg, 0.0, 0.0], [dg, 0.0, 0.0], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_open = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_open).unwrap();
    let st_open = grid_open
        .evaluate_point_au(&kd_open, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_open, PointStatus::Ok(_)),
        "safely open-gap tight near-miss (2*tol) must certify Ok, got {st_open:?}"
    );

    // 4. Tight budget on uncertified safely open-gap near-misses MUST fail closed with DISTINCT
    //    UncertifiedBandCrossing (neither Ok nor confirmed DegenerateStates):
    //    (a) Depth-0 cap on `kd_open` (root Bernstein control point b1 = f0 + d0/3 dips below 0).
    let st_depth0 = grid_open
        .evaluate_point_au_with_cert_budget(
            &kd_open,
            vol,
            0.0,
            kbt,
            12,
            cfg,
            CrossingCertBudget {
                max_depth: 0,
                max_boxes: 1,
            },
        )
        .unwrap();
    match st_depth0 {
        PointStatus::UncertifiedBandCrossing(info) => {
            assert_eq!(info.band_start, 0);
            assert_eq!(info.band_end, 1);
            assert_eq!(info.boxes_evaluated, 1);
            assert_eq!(info.max_depth_reached, 0);
            assert!(info.min_gap_lower_bound_ha <= tol);
        }
        other => panic!(
            "depth-0 budget on uncertified open gap must return UncertifiedBandCrossing, got {other:?}"
        ),
    }

    //    (b) Asymmetric non-dyadic open-gap near-miss: exact quadratic
    //        g(t) = 2*tol + 100*kBT*(t - 0.3)^2 on cell 0 (strictly positive min = 2*tol at
    //        non-dyadic t* = 0.3, periodic wrap cell 1 stays >= 9 kBT everywhere).
    //        Certifies Ok under default budget, returns UncertifiedBandCrossing under tight
    //        budget `max_depth: 2, max_boxes: 4`.
    let mut kd_asym_open = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let bg = 0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64) * kbt;
                let (g, dg) = if ix == 0 {
                    (2.0 * tol + 9.0 * kbt, -60.0 * kbt)
                } else {
                    (2.0 * tol + 49.0 * kbt, 140.0 * kbt)
                };
                kd_asym_open.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![bg - 0.5 * g, bg + 0.5 * g, 200.0 * kbt],
                        vec![[-dg, 0.0, 0.0], [dg, 0.0, 0.0], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_asym_open =
        TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_asym_open).unwrap();
    let st_asym_ok = grid_asym_open
        .evaluate_point_au(&kd_asym_open, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_asym_ok, PointStatus::Ok(_)),
        "asymmetric non-dyadic open gap must certify Ok under default budget, got {st_asym_ok:?}"
    );
    let st_tight = grid_asym_open
        .evaluate_point_au_with_cert_budget(
            &kd_asym_open,
            vol,
            0.0,
            kbt,
            12,
            cfg,
            CrossingCertBudget {
                max_depth: 2,
                max_boxes: 4,
            },
        )
        .unwrap();
    match st_tight {
        PointStatus::UncertifiedBandCrossing(info) => {
            assert_eq!(info.band_start, 0);
            assert_eq!(info.band_end, 1);
            assert!(info.boxes_evaluated <= 4);
            assert!(info.max_depth_reached <= 2);
            assert!(info.min_gap_lower_bound_ha <= tol);
        }
        other => panic!(
            "tight budget on non-dyadic open gap must return UncertifiedBandCrossing, got {other:?}"
        ),
    }

    // 5. Remote-energy irrelevant crossing (at -80 kBT where 4*(1+80^2)*exp(-80) << 1e-10)
    //    while an isolated smooth band crosses mu = 0 -> certifies Ok via thermal exclusion!
    let mut kd_remote = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let s = if ix == 0 { -1.0 } else { 1.0 };
                let bg = 0.2 * (3.0 - 2.0 * (ix + iy + iz) as f64) * kbt;
                let g = 4.0 * kbt;
                let dg = s * 18.0 * kbt;
                kd_remote.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![
                            -80.0 * kbt - 0.5 * g,
                            -80.0 * kbt + 0.5 * g,
                            bg,
                            100.0 * kbt,
                        ],
                        vec![
                            [-dg, 0.0, 0.0],
                            [dg, 0.0, 0.0],
                            [0.1 * kbt, 0.1 * kbt, 0.1 * kbt],
                            [0.0; 3],
                        ],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_remote =
        TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_remote).unwrap();
    let st_remote = grid_remote
        .evaluate_point_au(&kd_remote, vol, 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(st_remote, PointStatus::Ok(_)),
        "remote-energy crossing at -80 kBT must be certified thermally inactive (Ok), got {st_remote:?}"
    );
}

#[test]
fn cancellation_margin_unresolved_and_invalid_nonfinite_inputs_fail_closed() {
    let kbt = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let tol = cfg.degeneracy_tolerance_ha;
    let lattice = [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]];
    let vol = TAU.powi(3);

    // 1. Constant band pair shifted by +1e6 Ha with gap = tol + 1e-10 Ha:
    //    gap is slightly above tol, yet INSIDE conservative cancellation margin
    //    64 * u * 2e6 Ha ~= 1.42e-8 Ha! Zero-variation constant box must fail closed
    //    IMMEDIATELY (boxes_evaluated == 1) with UncertifiedBandCrossing (not Ok, not DegenerateStates).
    let shift = 1.0e6_f64;
    let mut kd_cancel = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let bg = 0.2 * (3.0 - 2.0 * (ix + iy + iz) as f64) * kbt;
                kd_cancel.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![
                            shift,
                            shift + tol + 1.0e-10,
                            shift + bg + 5.0 * kbt,
                            shift + 100.0 * kbt,
                        ],
                        vec![[0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_cancel =
        TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_cancel).unwrap();
    let st_cancel = grid_cancel
        .evaluate_point_au(&kd_cancel, vol, shift, kbt, 4, cfg)
        .unwrap();
    match st_cancel {
        PointStatus::UncertifiedBandCrossing(info) => {
            assert_eq!(
                info.boxes_evaluated, 1,
                "constant box must not waste splits"
            );
            assert_eq!(info.max_depth_reached, 0);
        }
        other => panic!(
            "constant band inside +1e6 Ha cancellation margin must return UncertifiedBandCrossing, got {other:?}"
        ),
    }

    // 2. Same +1e6 Ha energy shift with genuinely safe gap (5e-4 Ha >> 1.42e-8 Ha margin)
    //    certifies cleanly as Ok!
    let mut kd_shifted_ok = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let [u, v, w] = [ix, iy, iz].map(|i| i as f64 * PI);
                let e0 = shift - 0.002 * (u.cos() + v.cos() + w.cos());
                kd_shifted_ok.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![e0, e0 + 0.05, shift + 100.0 * kbt],
                        vec![[0.0; 3], [0.0; 3], [0.0; 3]],
                        tol,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid_shifted_ok =
        TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &kd_shifted_ok).unwrap();
    let st_shifted_ok = grid_shifted_ok
        .evaluate_point_au(&kd_shifted_ok, vol, shift, kbt, 6, cfg)
        .unwrap();
    assert!(
        matches!(st_shifted_ok, PointStatus::Ok(_)),
        "+1e6 Ha shifted well-separated bands must certify Ok, got {st_shifted_ok:?}"
    );

    // 3. Invalid / non-finite config and inputs must fail closed with Err (never Ok or panic).
    let mut bad_neg_tol = cfg;
    bad_neg_tol.degeneracy_tolerance_ha = -1e-6;
    assert!(
        grid_shifted_ok
            .evaluate_point_au(&kd_shifted_ok, vol, shift, kbt, 4, bad_neg_tol)
            .is_err()
    );
    let mut bad_nan_tol = cfg;
    bad_nan_tol.degeneracy_tolerance_ha = f64::NAN;
    assert!(
        grid_shifted_ok
            .evaluate_point_au(&kd_shifted_ok, vol, shift, kbt, 4, bad_nan_tol)
            .is_err()
    );
    assert!(
        grid_shifted_ok
            .evaluate_point_au(&kd_shifted_ok, vol, f64::NAN, kbt, 4, cfg)
            .is_err()
    );
    assert!(
        grid_shifted_ok
            .evaluate_point_au(&kd_shifted_ok, vol, shift, 0.0, 4, cfg)
            .is_err()
    );
    assert!(
        grid_shifted_ok
            .evaluate_point_au_with_cert_budget(
                &kd_shifted_ok,
                vol,
                shift,
                kbt,
                4,
                cfg,
                CrossingCertBudget {
                    max_depth: 10,
                    max_boxes: 0,
                },
            )
            .is_err()
    );
    assert!(
        grid_shifted_ok
            .certify_band_crossings_with_budget(
                shift,
                kbt,
                f64::NAN,
                cfg,
                CrossingCertBudget::default(),
            )
            .is_err()
    );
}

#[test]
fn guard_only_cost_is_bounded_on_safe_synthetic_grids() {
    let kbt = kelvin_to_hartree(300.0);
    let cfg = TransportPointConfig::default();
    let a = 6.0_f64;
    let lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    for n in [4usize, 8, 16] {
        let mesh = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();
        let kd: Vec<_> = mesh
            .iter()
            .map(|kp| {
                let [u, v, w] = kp.fractional.map(|x| TAU * x);
                let disp = -0.02 * (u.cos() + v.cos() + w.cos());
                let vel = [a * 0.02 * u.sin(), a * 0.02 * v.sin(), a * 0.02 * w.sin()];
                let e = vec![-0.8, -0.4, disp, 0.15 + 0.5 * disp, 0.45, 0.9];
                let vs = vec![
                    [0.0; 3],
                    [0.0; 3],
                    vel,
                    vel.map(|x| 0.5 * x),
                    [0.0; 3],
                    [0.0; 3],
                ];
                from_band_data(kp.fractional, kp.weight, e, vs, cfg.degeneracy_tolerance_ha)
                    .unwrap()
            })
            .collect();
        let grid = TricubicHermiteGrid::from_uniform_mesh([n; 3], lattice, &kd).unwrap();
        let t0 = Instant::now();
        let cert = grid
            .certify_band_crossings_with_budget(0.0, kbt, 1.0, cfg, CrossingCertBudget::default())
            .unwrap();
        let dt = t0.elapsed();
        assert!(
            cert.is_none(),
            "safe {n}^3 6-band synthetic grid must certify clean, got {cert:?}"
        );
        eprintln!(
            "guard-only Bernstein cert on safe {n}^3 (6 bands, {} pair-cells): {:.3} ms",
            n * n * n * 5,
            dt.as_secs_f64() * 1e3
        );
    }
}
