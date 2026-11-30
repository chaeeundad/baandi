//! R4B-CRPA / R4C-ORACLE level 1 F: the q-mesh Wigner-Seitz cell and the
//! q = 0 head constants of `dft_response::coulomb` (ADR 0063).
//! - exact cell construction (volume, face counts of the cubic, fcc, bcc,
//!   hexagonal and a skewed q lattice);
//! - mini-zone integral `int_cell d^3q / q.E.q` by the tetrahedral cubature
//!   against the independent direction form `<r(q^) / q^.E.q^>` (product
//!   rule, convergence recorded): 1e-6 relative;
//! - Madelung head: simple cubic Wigner constant, Ewald eta independence,
//!   anisotropic E against the isotropic sum on the transformed lattice.
//!
//! Fast gate: `cargo test -p dft-response --test coulomb -- --nocapture`
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh};
use dft_response::coulomb::{MeshCell, madelung_potential, madelung_potential_eta};
use num_complex::Complex64 as C;
use std::f64::consts::PI;

type V3 = [f64; 3];

/// Reciprocal columns `b_j` of direct rows `a_i` (Bohr): `b[i][j]` =
/// component i of b_j, `a_i . b_j = 2 pi delta_ij`.
fn reciprocal(a: [V3; 3]) -> [[f64; 3]; 3] {
    let cross = |x: V3, y: V3| -> V3 {
        [
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        ]
    };
    let vol: f64 = (0..3).map(|i| a[0][i] * cross(a[1], a[2])[i]).sum();
    let b = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
    let mut out = [[0.; 3]; 3];
    for j in 0..3 {
        for i in 0..3 {
            out[i][j] = 2. * PI * b[j][i] / vol;
        }
    }
    out
}

fn cells() -> Vec<(&'static str, [V3; 3], [usize; 3], usize)> {
    let h = 3.1_f64;
    vec![
        // (label, direct rows, mesh, expected faces of the q-mesh WS cell)
        (
            "cubic",
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [4, 4, 4],
            6,
        ),
        // fcc crystal: reciprocal bcc, WS cell = truncated octahedron.
        ("fcc", [[0., h, h], [h, 0., h], [h, h, 0.]], [3, 3, 3], 14),
        // bcc crystal: reciprocal fcc, WS cell = rhombic dodecahedron.
        ("bcc", [[-h, h, h], [h, -h, h], [h, h, -h]], [2, 2, 2], 12),
        // hexagonal: WS cell = hexagonal prism.
        (
            "hexagonal",
            [[5.8, 0., 0.], [-2.9, 2.9 * 3_f64.sqrt(), 0.], [0., 0., 9.4]],
            [3, 3, 2],
            8,
        ),
        (
            "skewed",
            [[6.0, 0., 0.], [0.7, 5.5, 0.], [0.3, 0.4, 6.5]],
            [2, 3, 2],
            0,
        ),
    ]
}

#[test]
fn mesh_cells_are_exact_and_faces_match_directions() {
    let anisotropic = [[2.3, 0.4, -0.2], [0.4, 1.7, 0.1], [-0.2, 0.1, 3.1]];
    for (label, a, mesh, faces) in cells() {
        let cell = MeshCell::new(reciprocal(a), mesh).unwrap();
        assert!((cell.tetrahedra_volume() - cell.volume()).abs() < 1e-12 * cell.volume());
        if faces > 0 {
            assert_eq!(cell.face_count(), faces, "{label}");
        }
        for (tag, e) in [
            ("E=1", dft_response::coulomb::identity()),
            ("E aniso", anisotropic),
        ] {
            let f16 = cell.mini_bz_head(&e, 16).unwrap();
            let f24 = cell.mini_bz_head(&e, 24).unwrap();
            let f32 = cell.mini_bz_head(&e, 32).unwrap();
            let mut line = format!(
                "{label} {tag}: faces {} head faces(16/24/32) {f16:.15e} {f24:.15e} {f32:.15e}",
                cell.face_count()
            );
            assert!((f24 - f32).abs() < 1e-13 * f32, "{line}");
            let mut last = f64::NAN;
            for n in [100, 400, 1600] {
                let d = cell.mini_bz_head_directions(&e, n).unwrap();
                line += &format!(" dir{n} {:.2e}", (d - f32) / f32);
                last = d;
            }
            println!("{line}");
            assert!(
                ((last - f32) / f32).abs() < 1e-6,
                "{label} {tag}: direction rule {last} vs cubature {f32}"
            );
            // Sphere scheme of E = 1 is (2/pi) r_s.
            if tag == "E=1" {
                let rs = (3. * cell.volume() / (4. * PI)).cbrt();
                assert!((cell.sphere_head(&e).unwrap() - 2. / PI * rs).abs() < 1e-14);
            }
        }
    }
}

fn sqrt_spd(e: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = ComplexMatrix::zeros(3, 3).unwrap();
    for a in 0..3 {
        for b in 0..3 {
            m[(a, b)] = C::new(e[a][b], 0.);
        }
    }
    let (l, v) = hermitian_eigh(&m).unwrap();
    let mut out = [[0.; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            out[a][b] = (0..3)
                .map(|k| (v[(a, k)] * v[(b, k)].conj()).re * l[k].sqrt())
                .sum();
        }
    }
    out
}

#[test]
fn madelung_heads_are_exact() {
    let e = [[2.3, 0.4, -0.2], [0.4, 1.7, 0.1], [-0.2, 0.1, 3.1]];
    let det: f64 = 2.3 * (1.7 * 3.1 - 0.01) - 0.4 * (0.4 * 3.1 + 0.02) - 0.2 * (0.04 + 0.34);
    let half = sqrt_spd(&e);
    for (label, a, mesh, _) in cells() {
        let b = reciprocal(a);
        let g: [V3; 3] = std::array::from_fn(|j| std::array::from_fn(|i| b[i][j] / mesh[j] as f64));
        let iso = madelung_potential(&g, &dft_response::coulomb::identity()).unwrap();
        // eta independence (isotropic and anisotropic).
        let scale = (g[0][0].powi(2) + g[0][1].powi(2) + g[0][2].powi(2)).sqrt();
        for f in [0.15, 0.4] {
            let p =
                madelung_potential_eta(&g, &dft_response::coulomb::identity(), f * scale).unwrap();
            assert!(
                (p - iso).abs() < 1e-12 * iso.abs(),
                "{label}: eta {f}: {p} vs {iso}"
            );
        }
        // phi_E(g) = phi_1(E^1/2 g) / sqrt(det E).
        let aniso = madelung_potential(&g, &e).unwrap();
        let gt: [V3; 3] = std::array::from_fn(|j| {
            std::array::from_fn(|i| (0..3).map(|k| half[i][k] * g[j][k]).sum())
        });
        let mapped =
            madelung_potential(&gt, &dft_response::coulomb::identity()).unwrap() / det.sqrt();
        println!("{label}: phi_1 {iso:.15e} phi_E {aniso:.15e} mapped {mapped:.15e}");
        assert!((aniso - mapped).abs() < 1e-12 * aniso.abs(), "{label}");
        // The Madelung and mini-zone heads differ by the lattice constant of
        // the point-sampled cells (both are O(Delta q)).
        let cell = MeshCell::new(b, mesh).unwrap();
        let m = cell
            .madelung_head(&dft_response::coulomb::identity())
            .unwrap();
        assert!((m + iso).abs() < 1e-15 * iso.abs().max(1.));
        assert!(m > 0.);
    }
}

#[test]
fn excessive_madelung_search_rejects_before_summation() {
    // C1's explicitly permitted resource-guard fallback: reject, never return
    // a truncated physical result. Exercise both diagonal and rotated SPD
    // tensors, without a material-specific dielectric threshold.
    let g = [[2. * PI, 0., 0.], [0., 2. * PI, 0.], [0., 0., 2. * PI]];
    for ratio in [1e3, 1e4] {
        for rotated in [false, true] {
            let e = if rotated {
                let a = 0.5 * (ratio + 1.);
                let b = 0.5 * (ratio - 1.);
                [[a, b, 0.], [b, a, 0.], [0., 0., 1.]]
            } else {
                [[ratio, 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            };
            let start = std::time::Instant::now();
            let error = madelung_potential(&g, &e).unwrap_err().to_string();
            let elapsed = start.elapsed();
            assert!(error.contains("1000000 lattice candidates"), "{error}");
            assert!(
                error.contains("anisotropy ratio lambda_max/lambda_min="),
                "{error}"
            );
            assert!(error.contains("No truncated Madelung value"), "{error}");
            println!("ratio={ratio:e}, rotated={rotated}: rejected in {elapsed:?}");
            assert!(elapsed.as_secs_f64() < 1., "guard took {elapsed:?}");
        }
    }
}

#[test]
fn excessive_explicit_eta_and_cell_aspect_are_guarded_too() {
    let g = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let identity = dft_response::coulomb::identity();
    // Both reciprocal and real searches, including overflow-prone bounds.
    for eta in [1e-200, 1e-4, 1e4, 1e200] {
        let error = madelung_potential_eta(&g, &identity, eta)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("anisotropy ratio lambda_max/lambda_min=1e0"),
            "{error}"
        );
    }
    let elongated = [[1e-8, 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    assert!(madelung_potential(&elongated, &identity).is_err());
}
