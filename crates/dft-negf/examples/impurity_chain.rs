//! Tiny runnable example (no DFT, no Wannier, no shared compute):
//! transmission of a matched chain with one on-site impurity, printed as JSON.
//! `cargo run -p dft-negf --example impurity_chain`
use dft_negf::two_terminal::{SolverSettings, fixtures, transmission};

fn main() {
    let (t, u) = (1.0, 2.0);
    let sys = fixtures::chain_with_device(t, &[u]);
    let s = SolverSettings::default();
    let energies: Vec<f64> = (0..41).map(|i| -2.0 + 0.1 * i as f64).collect();
    let pts = transmission(&sys, &energies, &s).expect("transmission");
    let rows: Vec<serde_json::Value> = pts
        .iter()
        .map(|p| {
            serde_json::json!({
                "energy": p.energy,
                "transmission": p.transmission,
                "exact": if p.energy.abs() < 2.0 * t { (4.0 * t * t - p.energy * p.energy) / (u * u + 4.0 * t * t - p.energy * p.energy) } else { 0.0 },
                "open_channels_left": p.open_channels_left,
                "open_channels_right": p.open_channels_right,
                "ward_relative_error": p.ward_relative_error,
            })
        })
        .collect();
    let out = serde_json::json!({
        "model": {"kind": "matched 1D chain, one impurity site", "hopping": -t, "impurity_onsite": u},
        "energy_unit": sys.energy_unit,
        "solver": {"eta": s.eta, "surface_method": format!("{:?}", s.surface_method), "dyson_tol": s.dyson_tol,
                   "solve_residual_tol": s.decimation.solve_residual_tol, "channel_k_points": s.channel_k_points},
        "crate": "dft-negf", "version": env!("CARGO_PKG_VERSION"),
        "points": rows,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
