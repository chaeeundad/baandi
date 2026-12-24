use dft_response::transport::{
    CrossingCertBudget, KBandVelocities, PointStatus, TransportPointConfig, TricubicHermiteGrid,
    from_band_data,
};
use std::f64::consts::TAU;
use std::time::Instant;

fn cubic_lattice() -> [[f64; 3]; 3] {
    [[TAU, 0.0, 0.0], [0.0, TAU, 0.0], [0.0, 0.0, TAU]]
}

/// Exact independently reproduced top-band headroom counterexample from
/// `top-headroom.WRWq53/fixture.rs` on `d54bded8`:
/// - `2x2x2` cubic mesh, `mu = 0`, `kBT = 0.000950043469 Ha` (300 K)
/// - Band 0 lies in `[-1.3, -0.7] kBT` (open interband gap `>= 0.7 kBT`)
/// - Band 1 (top band) has `e(0) = e(1) = 4096 kBT`, slopes `-32768 / +32768 kBT`,
///   giving `e_top(t) = 16384 kBT (t - 0.5)^2` with true minimum `0 kBT` at `t = 0.5`
///   (`frac = [0.25, 0, 0]`).
/// - On `d54bded8`, 12 midpoints falsely returned `Ok` (`min_top_headroom_kt = 256/9 = 28.444 kBT`)
///   while 13 midpoints returned `InsufficientBands(0 kBT)`.
fn build_independent_fixture() -> (
    Vec<KBandVelocities>,
    TricubicHermiteGrid,
    f64,
    TransportPointConfig,
) {
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let mut data = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let lower = -1.0 + 0.1 * (3.0 - 2.0 * (ix + iy + iz) as f64);
                let top_slope = if ix == 0 { -32768.0 } else { 32768.0 };
                data.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![lower * kbt, 4096.0 * kbt],
                        vec![[0.0; 3], [top_slope * kbt, 0.0, 0.0]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], cubic_lattice(), &data).unwrap();
    (data, grid, kbt, cfg)
}

#[test]
fn top_band_dip_between_midpoints_with_open_interband_gap_caught_independent_of_subdivisions() {
    let (data, grid, kbt, cfg) = build_independent_fixture();
    let (mid, _) = grid.eval_at_fractional([0.25, 0.0, 0.0], 1).unwrap();
    assert!(mid.abs() / kbt < 1e-9);

    for subdivisions in [1usize, 2, 4, 8, 12, 13, 16] {
        let status = grid
            .evaluate_point_au(&data, TAU.powi(3), 0.0, kbt, subdivisions, cfg)
            .unwrap();
        match status {
            PointStatus::InsufficientBands(info) => {
                assert!(
                    info.headroom_kt < cfg.thermal_window_kt,
                    "sub={subdivisions}: expected headroom < {}, got {}",
                    cfg.thermal_window_kt,
                    info.headroom_kt
                );
                assert!(
                    info.headroom_kt.abs() < 1e-9,
                    "sub={subdivisions}: expected exact 0 kBT witness, got {}",
                    info.headroom_kt
                );
            }
            other => panic!(
                "sub={subdivisions}: expected InsufficientBands on top-band dip counterexample, got {other:?}"
            ),
        }
    }
}

#[test]
fn off_center_non_dyadic_top_band_dip_forces_subdivision_and_rejects() {
    // Construct an asymmetric cubic Hermite top band on a 3x2x2 mesh where
    // ONLY cell ix=0 has an off-center minimum near t_x ~= 0.72 below 20 kBT,
    // while all nodes (e >= 60 kBT) AND the root cell center t_x = 0.5 stay > 25 kBT.
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let nx = 3usize;
    let ny = 2usize;
    let nz = 2usize;
    let w = 1.0 / (nx * ny * nz) as f64;
    let mut data = Vec::with_capacity(nx * ny * nz);
    // Nodal values at ix = 0, 1, 2:
    // On cell ix=0 (between ix=0 and ix=1):
    //   e(0) = 120 kBT, e(1) = 60 kBT, f'(0) = 0, f'(1) = +600 kBT (in cell-local u).
    // Check:
    //   h(0.5) = 0.5*120 + 0.5*60 + 0.125*0 - 0.125*600 = 90 - 75 = 15 (Wait: want > 25 at 0.5!)
    // Use e(0) = 200 kBT, e(1) = 40 kBT, f'(0) = +400 kBT, f'(1) = +800 kBT:
    //   h(0.5) = 0.5*(200+40) + 0.125*(400-800) = 120 - 50 = 70 kBT > 20 kBT!
    //   At t = 0.8:
    //     H00(0.8)=0.104, H10(0.8)=0.896, H01(0.8)=0.032, H11(0.8)=-0.128
    //     h(0.8) = 20.8 + 35.84 + 12.8 - 102.4 = -32.96 kBT < 20 kBT!
    // Note: in `from_uniform_mesh`, fx = (2*pi / nx) * v_x / nx? No:
    //   b_0 = (2*pi / TAU) * e_x = 1.0 * e_x, so fx = v_x / nx => v_x = nx * fx.
    let node_e = [200.0, 40.0, 200.0];
    let node_fx = [400.0, 800.0, 0.0];
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let lower = -1.0 - 0.1 * (ix + iy + iz) as f64;
                data.push(
                    from_band_data(
                        [
                            ix as f64 / nx as f64,
                            iy as f64 / ny as f64,
                            iz as f64 / nz as f64,
                        ],
                        w,
                        vec![lower * kbt, node_e[ix] * kbt],
                        vec![[0.0; 3], [(nx as f64) * node_fx[ix] * kbt, 0.0, 0.0]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid =
        TricubicHermiteGrid::from_uniform_mesh([nx, ny, nz], cubic_lattice(), &data).unwrap();
    // Confirm root center t=0.5 of cell 0 is strictly above 20 kBT (so depth-0 probes cannot catch it).
    let (e_center, _) = grid.eval_at_fractional([0.5 / 3.0, 0.25, 0.25], 1).unwrap();
    assert!(
        e_center / kbt > 60.0,
        "root center must stay safely above 20 kBT to force adaptive subdivision, got {} kBT",
        e_center / kbt
    );
    let (e_dip, _) = grid.eval_at_fractional([0.8 / 3.0, 0.25, 0.25], 1).unwrap();
    assert!(
        e_dip / kbt < 0.0,
        "dip at t=0.8 must be < 0 kBT, got {} kBT",
        e_dip / kbt
    );

    for subdivisions in [2usize, 4, 12] {
        let status = grid
            .evaluate_point_au(&data, TAU.powi(3), 0.0, kbt, subdivisions, cfg)
            .unwrap();
        assert!(
            matches!(status, PointStatus::InsufficientBands(info) if info.headroom_kt < cfg.thermal_window_kt),
            "sub={subdivisions}: expected InsufficientBands via adaptive Bernstein subdivision, got {status:?}"
        );
    }
}

#[test]
fn periodic_wrap_cell_top_band_dip_on_shifted_mesh_is_caught() {
    // 3x2x2 shifted Monkhorst-Pack mesh (origin 1/6, 1/4, 1/4) where ONLY the
    // periodic wrap cell ix = 2 -> 0 dips below 20 kBT.
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let nx = 3usize;
    let ny = 2usize;
    let nz = 2usize;
    let w = 1.0 / (nx * ny * nz) as f64;
    // Wrap cell ix=2 -> ix=0 has e(0)=4096, e(1)=4096, fx(ix=2)=-16384, fx(ix=0)=+16384
    // => h(0.5) = 4096 + 0.125*(-16384 - 16384) = 0 kBT!
    // Cell ix=0 -> ix=1 has fx(0)=+16384, fx(1)=0 => arches UP above 4096 kBT.
    // Cell ix=1 -> ix=2 has fx(1)=0, fx(2)=-16384 => arches UP above 4096 kBT.
    let node_fx = [16384.0, 0.0, -16384.0];
    let mut data = Vec::with_capacity(nx * ny * nz);
    for (ix, &fx_val) in node_fx.iter().enumerate() {
        for iy in 0..ny {
            for iz in 0..nz {
                let lower = -1.0 + 0.05 * (ix as f64 - 1.0);
                data.push(
                    from_band_data(
                        [
                            (ix as f64 + 0.5) / nx as f64,
                            (iy as f64 + 0.5) / ny as f64,
                            (iz as f64 + 0.5) / nz as f64,
                        ],
                        w,
                        vec![lower * kbt, 4096.0 * kbt],
                        vec![[0.0; 3], [(nx as f64) * fx_val * kbt, 0.0, 0.0]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid =
        TricubicHermiteGrid::from_uniform_mesh([nx, ny, nz], cubic_lattice(), &data).unwrap();
    // Fractional coordinate at t=0.5 of wrap cell ix=2: origin 1/6 + 2.5/3 = 1.0 -> wraps to 0.0!
    let (e_wrap, _) = grid.eval_at_fractional([0.0, 0.25, 0.25], 1).unwrap();
    assert!(
        e_wrap.abs() / kbt < 1e-8,
        "expected 0 kBT at periodic wrap, got {} kBT",
        e_wrap / kbt
    );

    let status = grid
        .evaluate_point_au(&data, TAU.powi(3), 0.0, kbt, 12, cfg)
        .unwrap();
    match status {
        PointStatus::InsufficientBands(info) => {
            assert!(info.headroom_kt.abs() < 1e-8);
        }
        other => panic!("expected InsufficientBands on periodic wrap cell, got {other:?}"),
    }
}

#[test]
fn face_only_3d_off_center_top_band_dip_caught_by_adaptive_subdivision() {
    // 2x2x2 mesh where all 8 root probes (cell center, corner, 6 face centers) stay > 25 kBT,
    // while an off-center point on the y=0 face (t_x ~= 0.8, t_y = 0, t_z = 0) dips < 0 kBT.
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let nx = 3usize;
    let ny = 2usize;
    let nz = 2usize;
    let w = 1.0 / (nx * ny * nz) as f64;
    let node_e_y0 = [200.0, 40.0, 200.0];
    let node_fx_y0 = [400.0, 800.0, 0.0];
    let mut data = Vec::with_capacity(nx * ny * nz);
    for (ix, (&e_y0, &fx_y0)) in node_e_y0.iter().zip(&node_fx_y0).enumerate() {
        for iy in 0..ny {
            for iz in 0..nz {
                // Only iy == 0 face has the steep off-center dip; iy == 1 sits high at 600 kBT.
                let (e_top, fx_top) = if iy == 0 { (e_y0, fx_y0) } else { (600.0, 0.0) };
                let lower = -1.0 - 0.05 * (ix + iy + iz) as f64;
                data.push(
                    from_band_data(
                        [
                            ix as f64 / nx as f64,
                            iy as f64 / ny as f64,
                            iz as f64 / nz as f64,
                        ],
                        w,
                        vec![lower * kbt, e_top * kbt],
                        vec![[0.0; 3], [(nx as f64) * fx_top * kbt, 0.0, 0.0]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid =
        TricubicHermiteGrid::from_uniform_mesh([nx, ny, nz], cubic_lattice(), &data).unwrap();
    // Verify cell center (0.5, 0.5, 0.5) and y=0 face center (0.5, 0, 0.5) stay > 50 kBT,
    // while off-center face point (0.8, 0, 0) dips < 0 kBT.
    let (e_center, _) = grid.eval_at_fractional([0.5 / 3.0, 0.25, 0.25], 1).unwrap();
    let (e_face_ctr, _) = grid.eval_at_fractional([0.5 / 3.0, 0.0, 0.25], 1).unwrap();
    let (e_face_dip, _) = grid.eval_at_fractional([0.8 / 3.0, 0.0, 0.0], 1).unwrap();
    assert!(e_center / kbt > 200.0);
    assert!(e_face_ctr / kbt > 60.0);
    assert!(e_face_dip / kbt < 0.0);

    let status = grid
        .evaluate_point_au(&data, TAU.powi(3), 0.0, kbt, 12, cfg)
        .unwrap();
    assert!(
        matches!(status, PointStatus::InsufficientBands(info) if info.headroom_kt < cfg.thermal_window_kt),
        "expected InsufficientBands on 3D off-center face dip, got {status:?}"
    );
}

#[test]
fn safe_steep_top_band_near_miss_certifies_ok_and_tight_budget_fails_closed() {
    // Construct a steep top band whose TRUE continuous minimum is 20.5 kBT (> 20 kBT),
    // while nodal energies are 4096 kBT and slopes make the root Bernstein lower bound
    // deeply negative, forcing subdivision to certify safety.
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let min_kt = 20.5_f64;
    // e_top(t) = 4096 - (4096 - min_kt) * 4 t (1 - t)
    // => e(0) = e(1) = 4096, f'(0) = -4*(4096 - min_kt), f'(1) = +4*(4096 - min_kt)
    // Wait: in `from_uniform_mesh` with nx=2, b_0 = 1 => fx = v_x / 2 => v_x = 2 * fx.
    let fx_mag = 4.0 * (4096.0 - min_kt);
    let mut data = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                // Smooth conducting lower band (nonzero velocity so L0 is PD).
                let lower = 0.5 * ((ix as f64) - 0.5);
                let top_v = if ix == 0 { -2.0 * fx_mag } else { 2.0 * fx_mag };
                data.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![lower * kbt, 4096.0 * kbt],
                        vec![[0.2, 0.2, 0.2], [top_v * kbt, 0.0, 0.0]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], cubic_lattice(), &data).unwrap();
    let (e_mid, _) = grid.eval_at_fractional([0.25, 0.0, 0.0], 1).unwrap();
    assert!(
        ((e_mid / kbt) - min_kt).abs() < 1e-9,
        "expected exact minimum {min_kt} kBT, got {}",
        e_mid / kbt
    );

    // 1. Default budget MUST certify Ok with sound certified lower bound >= 20.0 kBT and <= 20.5 kBT.
    let ok_status = grid
        .evaluate_point_au(&data, TAU.powi(3), 0.0, kbt, 6, cfg)
        .unwrap();
    match ok_status {
        PointStatus::Ok(eval) => {
            assert!(
                eval.min_top_headroom_kt >= cfg.thermal_window_kt
                    && eval.min_top_headroom_kt <= min_kt + 1e-9,
                "expected certified lower bound in [20.0, 20.5] kBT, got {}",
                eval.min_top_headroom_kt
            );
        }
        other => panic!("expected Ok on safe 20.5 kBT steep near-miss, got {other:?}"),
    }

    // 2. Exhausted budget (max_depth = 0, max_boxes = 1) MUST fail closed with distinct
    //    UncertifiedTopBandHeadroom (NEVER Ok and NEVER false InsufficientBands).
    let tight = CrossingCertBudget {
        max_depth: 0,
        max_boxes: 1,
    };
    let uncert_status = grid
        .evaluate_point_au_with_cert_budget(&data, TAU.powi(3), 0.0, kbt, 6, cfg, tight)
        .unwrap();
    match uncert_status {
        PointStatus::UncertifiedTopBandHeadroom(info) => {
            assert_eq!(info.boxes_evaluated, 1);
            assert_eq!(info.max_depth_reached, 0);
            assert!(info.min_top_lower_bound_ha < info.required_energy_ha);
            assert!(info.min_top_upper_bound_ha > info.required_energy_ha);
        }
        other => panic!("expected UncertifiedTopBandHeadroom on exhausted budget, got {other:?}"),
    }
}

#[test]
fn extreme_scale_boundary_top_band_inside_rounding_margin_fails_closed() {
    // Constant top band sitting right on `mu + 20 * kBT` at extreme `+1e6 Ha` energy scale,
    // where zero variation meets floating-point rounding uncertainty. Must return distinct
    // `UncertifiedTopBandHeadroom` rather than falsely certifying `Ok`.
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let mu_ha = 1.0e6;
    let e_top = mu_ha + cfg.thermal_window_kt * kbt;
    let mut data = Vec::with_capacity(8);
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                data.push(
                    from_band_data(
                        [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0],
                        0.125,
                        vec![mu_ha, e_top],
                        vec![[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
                        cfg.degeneracy_tolerance_ha,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], cubic_lattice(), &data).unwrap();
    let status = grid
        .evaluate_point_au(&data, TAU.powi(3), mu_ha, kbt, 4, cfg)
        .unwrap();
    assert!(
        matches!(status, PointStatus::UncertifiedTopBandHeadroom(_)),
        "expected UncertifiedTopBandHeadroom on zero-variation boundary inside rounding margin, got {status:?}"
    );
}

#[test]
fn top_band_certificate_rejects_invalid_inputs() {
    let (_, grid, kbt, cfg) = build_independent_fixture();
    let b = CrossingCertBudget::default();
    assert!(
        grid.certify_top_band_headroom_with_budget(f64::NAN, kbt, cfg, b)
            .is_err()
    );
    assert!(
        grid.certify_top_band_headroom_with_budget(0.0, 0.0, cfg, b)
            .is_err()
    );
    assert!(
        grid.certify_top_band_headroom_with_budget(0.0, -kbt, cfg, b)
            .is_err()
    );
    let mut bad_cfg = cfg;
    bad_cfg.thermal_window_kt = 0.0;
    assert!(
        grid.certify_top_band_headroom_with_budget(0.0, kbt, bad_cfg, b)
            .is_err()
    );
    assert!(
        grid.certify_top_band_headroom_with_budget(
            0.0,
            kbt,
            cfg,
            CrossingCertBudget {
                max_depth: 10,
                max_boxes: 0,
            },
        )
        .is_err()
    );
}

#[test]
fn top_band_guard_only_cost_on_safe_grids_is_bounded() {
    let kbt = 0.000950043469;
    let cfg = TransportPointConfig::default();
    let budget = CrossingCertBudget::default();
    for n in [4usize, 8, 16] {
        let w = 1.0 / (n * n * n) as f64;
        let mut data = Vec::with_capacity(n * n * n);
        for ix in 0..n {
            let kx = TAU * ix as f64 / n as f64;
            for iy in 0..n {
                let ky = TAU * iy as f64 / n as f64;
                for iz in 0..n {
                    let kz = TAU * iz as f64 / n as f64;
                    let e0 = -0.05 * (kx.cos() + ky.cos() + kz.cos());
                    let v0 = [0.05 * kx.sin(), 0.05 * ky.sin(), 0.05 * kz.sin()];
                    let e1 = 0.30 - 0.02 * (kx.cos() + ky.cos() + kz.cos());
                    let v1 = [0.02 * kx.sin(), 0.02 * ky.sin(), 0.02 * kz.sin()];
                    data.push(
                        from_band_data(
                            [
                                ix as f64 / n as f64,
                                iy as f64 / n as f64,
                                iz as f64 / n as f64,
                            ],
                            w,
                            vec![e0, e1],
                            vec![v0, v1],
                            cfg.degeneracy_tolerance_ha,
                        )
                        .unwrap(),
                    );
                }
            }
        }
        let grid =
            TricubicHermiteGrid::from_uniform_mesh([n, n, n], cubic_lattice(), &data).unwrap();
        let t0 = Instant::now();
        let cert = grid
            .certify_top_band_headroom_with_budget(0.0, kbt, cfg, budget)
            .unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        match cert {
            Ok(h_kt) => {
                assert!(h_kt >= cfg.thermal_window_kt);
                println!(
                    "safe {n}^3 top-band guard-only: {dt_ms:.3} ms (certified min headroom = {h_kt:.2} kBT)"
                );
            }
            Err(other) => panic!("safe {n}^3 grid failed top-band cert: {other:?}"),
        }
    }
}
