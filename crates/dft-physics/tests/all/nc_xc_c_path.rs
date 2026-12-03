//! NC-XC (switch `NC_XC_UNPOLARIZED_C`): the plane-wave unpolarized PBE with
//! the library correlation evaluated through the spin-polarized path with
//! equal channels gives the bits of the direct unpolarized path: potential,
//! energy, potential integral (so the gradient flux terms too) and the GGA
//! stress metric, on cubic, skewed and elongated slab-like cells with
//! densities from vacuum tails (1e-14) to core-like peaks (several hundred
//! Bohr^-3), with negative-density screening off and on.
use dft_geometry::Cell;
use dft_numerics::switches::RunConfig;
use dft_physics::{gga, xc::XcGrid};

fn density(dims: [usize; 3], peak: f64, floor: f64) -> ndarray::Array3<f64> {
    let centres = [[0.31, 0.42, 0.5], [0.7, 0.25, 0.55]];
    ndarray::Array3::from_shape_fn(dims, |(i, j, k)| {
        let x = [
            i as f64 / dims[0] as f64,
            j as f64 / dims[1] as f64,
            k as f64 / dims[2] as f64,
        ];
        let mut n = floor;
        for (a, c) in centres.iter().enumerate() {
            let r2: f64 = (0..3).map(|d| (x[d] - c[d]).powi(2)).sum();
            // A sharp core-like peak and a broad valence-like shell.
            n += peak * (-900. * r2).exp() / (a + 1) as f64 + 0.08 * (-25. * r2).exp();
        }
        n + 0.004
            * (std::f64::consts::TAU * (x[0] + 2. * x[1] - x[2]))
                .sin()
                .powi(2)
            * floor.sqrt()
    })
}

fn bits(r: &XcGrid) -> Vec<u64> {
    r.potential
        .iter()
        .chain([&r.energy.0, &r.potential_integral.0])
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn nc_pbe_c_polarized_path_is_bit_identical() {
    let cases = [
        (
            "cubic",
            [[7., 0., 0.], [0., 7., 0.], [0., 0., 7.]],
            [16, 16, 16],
            300.,
            1e-3,
        ),
        (
            "skewed",
            [[7., 0.3, 0.], [0.6, 6.5, 0.2], [0.4, 0.5, 8.]],
            [15, 16, 18],
            40.,
            2e-2,
        ),
        (
            "slab",
            [[6., 0., 0.], [0.2, 6.5, 0.], [0., 0., 22.]],
            [12, 14, 45],
            8.,
            1e-14,
        ),
    ];
    for (name, rows, dims, peak, floor) in cases {
        let cell = Cell::from_user_rows_bohr(rows).unwrap();
        let n = density(dims, peak, floor);
        for screening in ["off", "on"] {
            let run = |mode: &str| {
                let config = RunConfig::from_pairs(&[
                    ("xc_screen_negative", screening),
                    ("nc_xc_unpolarized_c", mode),
                ])
                .unwrap();
                let _s = config.enter();
                let mut fft = dft_numerics::FftPlan3d::new(dims).unwrap();
                let grid = gga::evaluate(&n, &cell, &mut fft).unwrap();
                let metric = gga::stress_metric(&n, &cell, &mut fft).unwrap();
                let deriv =
                    gga::evaluate_for_derivatives(None, &n, &cell, &mut fft, None, true).unwrap();
                (grid, metric, deriv)
            };
            let (a, ma, da) = run("direct");
            let (b, mb, db) = run("polarized");
            let tag = format!("{name} screening={screening}");
            assert_eq!(bits(&a), bits(&b), "{tag}: evaluate");
            assert_eq!(
                ma.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
                mb.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{tag}: stress metric"
            );
            assert_eq!(bits(&da.grid), bits(&db.grid), "{tag}: derivatives");
            assert_eq!(
                da.metric
                    .map(|m| m.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()),
                db.metric
                    .map(|m| m.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>()),
                "{tag}: derivative metric"
            );
        }
    }
}
