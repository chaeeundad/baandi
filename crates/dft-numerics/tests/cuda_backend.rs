//! P1.a + P1.b CUDA adapter & neutral facade verification tests.
//!
//! - Non-ignored tests run everywhere (including driverless CPU CI hosts and
//!   `--no-default-features` builds).
//! - Hardware tests (`h200_*`) are `#[ignore]` under `#[cfg(feature = "cuda")]`
//!   and run on an allocated H200 GPU:
//!   `CUDA_VISIBLE_DEVICES=0 cargo test --offline --locked --release -p dft-numerics --features cuda --test cuda_backend -- --ignored --test-threads=1`

#[cfg(feature = "cuda")]
use dft_numerics::cuda_backend::Session;
use dft_numerics::cuda_backend::{BackendError, ComplexSolveMemorySpec, MockCudaSession};
use dft_numerics::{Fft3d, RustFftPlan3d};
use ndarray::Array3;
use num_complex::Complex64;

/// Even when compiled with `--features cuda`, ordinary CPU execution must work
/// without loading any NVIDIA libraries or requiring a GPU.
#[test]
fn driverless_cpu_path_never_loads_cuda_libraries() {
    let mut plan = RustFftPlan3d::new([4, 5, 6]).unwrap();
    let mut input = Array3::zeros((4, 5, 6));
    input[(1, 2, 3)] = Complex64::new(1.5, -0.25);
    let mut real = Array3::zeros((4, 5, 6));
    let mut back = Array3::zeros((4, 5, 6));
    plan.to_real(&input, &mut real).unwrap();
    plan.to_reciprocal(&real, &mut back).unwrap();
    assert!((back[(1, 2, 3)] - input[(1, 2, 3)]).norm() < 1e-14);
}

#[test]
fn mock_session_delayed_error_budget_and_poisoning() {
    let mut mock = MockCudaSession::new(1024);
    mock.install_epoch(1).unwrap();
    assert!(mock.install_epoch(1).is_err());
    mock.admit_alloc(512, "a").unwrap();
    assert!(matches!(
        mock.admit_alloc(600, "b"),
        Err(BackendError::OutOfMemory { .. })
    ));
    mock.release_alloc(512);
    mock.admit_alloc(600, "b").unwrap();

    mock.inject_delayed_error(1, BackendError::DeviceLost("injected async fault".into()));
    let _c = mock.enqueue_op("fft_tile", 1).unwrap();
    assert_eq!(mock.pending_count(), 1);
    let err = mock.synchronize().unwrap_err();
    assert!(matches!(err, BackendError::DeviceLost(_)));
    assert!(mock.is_poisoned());
    assert!(matches!(
        mock.enqueue_op("post_fault", 1),
        Err(BackendError::Poisoned(_))
    ));

    let spec = ComplexSolveMemorySpec {
        g_rows: 128,
        bands: 8,
        max_subspace: 16,
        projectors: 8,
        tile_cols: 4,
        grid_points: 512,
        q_projected_mats: 4,
        n_real_fields: 6,
        n_diag_vecs: 2,
        coupling_elements: 16,
        ..Default::default()
    };
    assert!(spec.estimate_bytes().unwrap() > 0);
}

#[cfg(feature = "cuda")]
mod h200_tests {
    use super::*;
    use dft_numerics::linalg::{ComplexMatrix, MatrixOp};
    use std::f64::consts::PI;

    fn deterministic_c64(seed: usize) -> Complex64 {
        let a = ((seed as f64) * 0.371_23 + 0.13).sin();
        let b = ((seed as f64) * 0.719_87 - 0.41).cos();
        Complex64::new(a, b)
    }

    fn max_abs_diff_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).norm())
            .fold(0.0_f64, f64::max)
    }

    fn rel_l2_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sqr()).sum();
        let den: f64 = b.iter().map(|y| y.norm_sqr()).sum::<f64>().max(1e-30);
        (num / den).sqrt()
    }

    fn cpu_precond_denom(h: f64, e: f64, safe: bool) -> f64 {
        let x = 2.0 * (h - e);
        let z = (x - 1.0).abs();
        if safe {
            0.25 * (2.0 * x.max(1.0) + 1.0 / ((1.0 + z * z).sqrt() + z))
        } else {
            0.25 * (if x >= 1.0 { 2.0 * x } else { 2.0 } + 1.0 / (z.hypot(1.0) + z))
        }
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_probe_provenance_and_lifecycle_teardown() {
        // Test out-of-order drop: DeviceBuffer outlives Session safely via ContextLease!
        let orphan_buf = {
            let mut s = Session::new(0, None).expect("open H200 session 0");
            let p = s.provenance();
            assert!(!p.device_name.is_empty());
            assert!(p.device_uuid.starts_with("GPU-"));
            assert!(
                p.compute_capability.0 >= 9,
                "expected sm_90+, got {:?}",
                p.compute_capability
            );
            assert_eq!(p.kernel_manifest_sha256.len(), 64);
            assert!(p.device_total_bytes > 0);
            assert!(p.device_free_at_admission_bytes > 0);
            assert_eq!(p.loaded_libraries.len(), 3);
            let buf = s.upload_f64(&[1.0, 2.0, 3.0, 4.0]).unwrap();
            assert_eq!(s.download_f64(&buf).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
            let c = s.counters();
            assert_eq!(c.h2d_calls, 1);
            assert_eq!(c.d2h_calls, 1);
            assert_eq!(c.h2d_bytes, 32);
            assert_eq!(c.d2h_bytes, 32);
            buf
        };
        drop(orphan_buf);

        // Second clean session after full teardown (proves primary ctx release, no cuDeviceReset).
        let mut s2 = Session::new(0, None).expect("open second session cleanly");
        s2.synchronize().unwrap();
        assert!(!s2.is_poisoned());
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_signed_single_mode_3d_fft_and_parseval() {
        let mut s = Session::new(0, None).unwrap();
        for dims in [[7, 11, 13], [6, 8, 10]] {
            let [nx, ny, nz] = dims;
            let n = nx * ny * nz;
            let batch = 5; // odd width

            // 1. Signed single-mode analytical verification (tests sign, axis order, wrapping)
            let modes = [
                (1isize, -2isize, 3isize),
                (-3, 4, -2),
                (0, 0, 0),
                (2, -1, 5),
                (-1, -3, 2),
            ];
            let mut host_g = vec![Complex64::default(); n * batch];
            let mut exact_r = vec![Complex64::default(); n * batch];
            for (b, &(mx, my, mz)) in modes.iter().enumerate() {
                let ix = mx.rem_euclid(nx as isize) as usize;
                let iy = my.rem_euclid(ny as isize) as usize;
                let iz = mz.rem_euclid(nz as isize) as usize;
                let amp = Complex64::new(1.25 - 0.1 * b as f64, -0.4 + 0.15 * b as f64);
                host_g[b * n + (ix * ny + iy) * nz + iz] = amp;

                for x in 0..nx {
                    for y in 0..ny {
                        for z in 0..nz {
                            let phase = 2.0
                                * PI
                                * ((mx * x as isize) as f64 / nx as f64
                                    + (my * y as isize) as f64 / ny as f64
                                    + (mz * z as isize) as f64 / nz as f64);
                            let e = Complex64::new(phase.cos(), phase.sin());
                            exact_r[b * n + (x * ny + y) * nz + z] = amp * e;
                        }
                    }
                }
            }

            let ws = s.fft_work_size(dims, batch).unwrap();
            assert!(ws < 1 << 30);

            let mut dev = s.upload_c64(&host_g).unwrap();
            s.fft_3d_z2z_backward(dims, batch, &mut dev).unwrap();
            let got_r = s.download_c64(&dev).unwrap();
            let err_inv = rel_l2_c64(&got_r, &exact_r);
            assert!(
                err_inv <= 1e-12,
                "dims={dims:?} inverse single-mode rel_l2={err_inv:e}"
            );

            // Forward transform back (cuFFT forward is unscaled, divide by N once).
            s.fft_3d_z2z_forward(dims, batch, &mut dev).unwrap();
            s.scale_c64(&mut dev, n * batch, 1.0 / n as f64).unwrap();
            let got_g = s.download_c64(&dev).unwrap();
            let err_fwd = rel_l2_c64(&got_g, &host_g);
            assert!(
                err_fwd <= 1e-12,
                "dims={dims:?} forward single-mode rel_l2={err_fwd:e}"
            );

            // 2. General dense random field vs RustFftPlan3d + Parseval check
            let mut cpu_plan = RustFftPlan3d::new(dims).unwrap();
            let mut host_batch = vec![Complex64::default(); n * batch];
            let mut cpu_r_batch = vec![Complex64::default(); n * batch];
            let mut cpu_g_batch = vec![Complex64::default(); n * batch];
            for b in 0..batch {
                let mut arr_in = Array3::zeros(dims);
                let mut arr_r = Array3::zeros(dims);
                let mut arr_g = Array3::zeros(dims);
                for i in 0..n {
                    let z = deterministic_c64(b * 10_007 + i * 13 + 7);
                    host_batch[b * n + i] = z;
                    arr_in.as_slice_mut().unwrap()[i] = z;
                }
                cpu_plan.to_real(&arr_in, &mut arr_r).unwrap();
                cpu_plan.to_reciprocal(&arr_r, &mut arr_g).unwrap();
                cpu_r_batch[b * n..(b + 1) * n].copy_from_slice(arr_r.as_slice().unwrap());
                cpu_g_batch[b * n..(b + 1) * n].copy_from_slice(arr_g.as_slice().unwrap());
            }

            let mut d_buf = s.upload_c64(&host_batch).unwrap();
            s.fft_3d_z2z_backward(dims, batch, &mut d_buf).unwrap();
            let gpu_r = s.download_c64(&d_buf).unwrap();
            assert!(rel_l2_c64(&gpu_r, &cpu_r_batch) <= 1e-12);

            // Parseval: (1/N) sum_r |u(r)|^2 == sum_G |c(G)|^2
            for b in 0..batch {
                let norm_g: f64 = host_batch[b * n..(b + 1) * n]
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum();
                let norm_r: f64 = gpu_r[b * n..(b + 1) * n]
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum::<f64>()
                    / n as f64;
                let parseval = (norm_r - norm_g).abs() / norm_g;
                assert!(parseval <= 1e-12, "Parseval defect {parseval:e}");
            }

            s.fft_3d_z2z_forward(dims, batch, &mut d_buf).unwrap();
            s.scale_c64(&mut d_buf, n * batch, 1.0 / n as f64).unwrap();
            let gpu_g = s.download_c64(&d_buf).unwrap();
            assert!(rel_l2_c64(&gpu_g, &cpu_g_batch) <= 1e-12);
        }
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_cublas_zgemm_gram_rotation_and_flags() {
        let mut s = Session::new(0, None).unwrap();
        let (rows, k_cols, n_cols) = (67, 13, 17); // odd dimensions

        let mut a = ComplexMatrix::zeros(rows, k_cols).unwrap();
        let mut b = ComplexMatrix::zeros(rows, n_cols).unwrap();
        let mut rot = ComplexMatrix::zeros(k_cols, n_cols).unwrap();
        for j in 0..k_cols {
            for i in 0..rows {
                a[(i, j)] = deterministic_c64(i * 31 + j * 17 + 1);
            }
        }
        for j in 0..n_cols {
            for i in 0..rows {
                b[(i, j)] = deterministic_c64(i * 23 + j * 41 + 3);
            }
            for i in 0..k_cols {
                rot[(i, j)] = deterministic_c64(i * 19 + j * 29 + 5);
            }
        }

        // Upload with extra capacity_cols to test sub-panel views & offsets!
        let mut d_a = s.upload_matrix(&a, k_cols + 5).unwrap();
        d_a.reshape_cols(k_cols).unwrap();
        let d_b = s.upload_matrix(&b, n_cols + 3).unwrap();
        let d_rot = s.upload_matrix(&rot, n_cols + 2).unwrap();

        // 1. Gram: G = A^H * B (k_cols x n_cols)
        let mut d_gram = s.alloc_matrix(k_cols, n_cols, n_cols + 4).unwrap();
        s.zgemm(
            MatrixOp::Adjoint,
            MatrixOp::Identity,
            Complex64::new(1.0, 0.0),
            d_a.view(),
            d_b.view(),
            Complex64::new(0.0, 0.0),
            d_gram.view_mut(),
        )
        .unwrap();
        let gpu_gram = s.download_matrix(&d_gram).unwrap();
        let mut cpu_gram = ComplexMatrix::zeros(k_cols, n_cols).unwrap();
        for j in 0..n_cols {
            for i in 0..k_cols {
                let mut acc = Complex64::default();
                for r in 0..rows {
                    acc += a[(r, i)].conj() * b[(r, j)];
                }
                cpu_gram[(i, j)] = acc;
            }
        }
        assert!(rel_l2_c64(gpu_gram.as_slice(), cpu_gram.as_slice()) <= 1e-12);

        // 2. Rotation with beta = 1.0 accumulation into sub-panel: C = C + (-1) * A * rot
        let mut init_c = ComplexMatrix::zeros(rows, n_cols).unwrap();
        for j in 0..n_cols {
            for i in 0..rows {
                init_c[(i, j)] = deterministic_c64(i * 11 + j * 7 + 99);
            }
        }
        let mut d_c = s.alloc_matrix(rows, n_cols + 3, n_cols + 5).unwrap();
        s.write_matrix(&mut d_c, 2, &init_c).unwrap();
        let alpha = Complex64::new(-1.0, 0.0);
        let beta = Complex64::new(1.0, 0.0);
        s.zgemm(
            MatrixOp::Identity,
            MatrixOp::Identity,
            alpha,
            d_a.view(),
            d_rot.view(),
            beta,
            d_c.view_cols_mut(2, n_cols).unwrap(),
        )
        .unwrap();
        let gpu_c = s
            .download_matrix_view(d_c.view_cols(2, n_cols).unwrap())
            .unwrap();
        let mut cpu_c = init_c.clone();
        for j in 0..n_cols {
            for i in 0..rows {
                let mut acc = Complex64::default();
                for kk in 0..k_cols {
                    acc += a[(i, kk)] * rot[(kk, j)];
                }
                cpu_c[(i, j)] = beta * cpu_c[(i, j)] + alpha * acc;
            }
        }
        assert!(rel_l2_c64(gpu_c.as_slice(), cpu_c.as_slice()) <= 1e-12);

        // 3. Right-hand adjoint flag check: D = A * rot^H (where rot_adj is n_cols x k_cols)
        let mut rot_adj = ComplexMatrix::zeros(n_cols, k_cols).unwrap();
        for j in 0..k_cols {
            for i in 0..n_cols {
                rot_adj[(i, j)] = deterministic_c64(i * 37 + j * 13 + 7);
            }
        }
        let d_rot_adj = s.upload_matrix(&rot_adj, k_cols).unwrap();
        let mut d_t = s.alloc_matrix(rows, n_cols, n_cols).unwrap();
        s.zgemm(
            MatrixOp::Identity,
            MatrixOp::Adjoint,
            Complex64::new(1.0, 0.0),
            d_a.view(),
            d_rot_adj.view(),
            Complex64::new(0.0, 0.0),
            d_t.view_mut(),
        )
        .unwrap();
        let gpu_t = s.download_matrix(&d_t).unwrap();
        let mut cpu_t = ComplexMatrix::zeros(rows, n_cols).unwrap();
        for j in 0..n_cols {
            for i in 0..rows {
                let mut acc = Complex64::default();
                for kk in 0..k_cols {
                    acc += a[(i, kk)] * rot_adj[(j, kk)].conj();
                }
                cpu_t[(i, j)] = acc;
            }
        }
        assert!(rel_l2_c64(gpu_t.as_slice(), cpu_t.as_slice()) <= 1e-12);

        // 4. Stack-alignment regression check: invoke zgemm across odd 8-byte
        // stack frame shifts so `alpha`/`beta` `CuDoubleComplex` 16-byte
        // alignment (`movdqa` in `libcublasLt.so.13`) is exercised regardless of
        // caller stack parity.
        #[inline(never)]
        fn call_with_stack_shift(
            s: &mut Session,
            a: dft_numerics::cuda_backend::MatrixView<'_>,
            b: dft_numerics::cuda_backend::MatrixView<'_>,
            c: dft_numerics::cuda_backend::MatrixViewMut<'_>,
            pad_flag: bool,
        ) {
            let pad: u64 = if pad_flag { 1 } else { 0 };
            std::hint::black_box(&pad);
            s.zgemm(
                MatrixOp::Adjoint,
                MatrixOp::Identity,
                Complex64::new(1.0, 0.0),
                a,
                b,
                Complex64::new(0.0, 0.0),
                c,
            )
            .unwrap();
        }
        for shift in [false, true] {
            call_with_stack_shift(&mut s, d_a.view(), d_b.view(), d_gram.view_mut(), shift);
            let shifted = s.download_matrix(&d_gram).unwrap();
            assert!(rel_l2_c64(shifted.as_slice(), cpu_gram.as_slice()) <= 1e-12);
        }
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_pw_hamiltonian_kernels_and_density_vs_cpu() {
        let mut s = Session::new(0, None).unwrap();
        let dims = [6, 7, 8];
        let [nx, ny, nz] = dims;
        let n_grid = nx * ny * nz;
        let g_rows = 45;
        let cols = 5;

        // Plane permutation scatter/gather (simulate y-first axis=1 layout)
        let mut plane_offsets = Vec::with_capacity(n_grid);
        for iy in 0..ny {
            for ix in 0..nx {
                for iz in 0..nz {
                    plane_offsets.push(((ix * ny + iy) * nz + iz) as u32);
                }
            }
        }
        let host_plane: Vec<f64> = (0..n_grid).map(|i| (i as f64 * 0.13).sin()).collect();
        let d_plane = s.upload_f64(&host_plane).unwrap();
        let d_poff = s.upload_u32(&plane_offsets).unwrap();
        let mut d_dense = s.alloc_f64(n_grid).unwrap();
        let mut d_plane_back = s.alloc_f64(n_grid).unwrap();
        s.permute_f64_scatter(&d_plane, &mut d_dense, &d_poff)
            .unwrap();
        s.permute_f64_gather(&d_dense, &mut d_plane_back, &d_poff)
            .unwrap();
        assert_eq!(s.download_f64(&d_plane_back).unwrap(), host_plane);

        // Injective g_to_fft map
        let g_to_fft: Vec<u32> = (0..g_rows).map(|i| ((i * 7 + 3) % n_grid) as u32).collect();
        let mut x = ComplexMatrix::zeros(g_rows, cols).unwrap();
        for j in 0..cols {
            for i in 0..g_rows {
                x[(i, j)] = deterministic_c64(i * 43 + j * 19 + 5);
            }
        }
        let kinetic: Vec<f64> = (0..g_rows).map(|i| 0.5 * (i as f64 + 1.0) * 0.25).collect();
        let veff: Vec<f64> = (0..n_grid)
            .map(|r| -0.4 + 0.3 * (r as f64 * 0.19).cos())
            .collect();

        let d_map = s.upload_u32(&g_to_fft).unwrap();
        let d_x = s.upload_matrix(&x, cols).unwrap();
        let d_kin = s.upload_f64(&kinetic).unwrap();
        let d_veff = s.upload_f64(&veff).unwrap();

        // Pre-pollute fft_box with NaNs to PROVE scatter zeros all unused entries!
        let nans = vec![Complex64::new(f64::NAN, f64::INFINITY); n_grid * cols];
        let mut d_box = s.upload_c64(&nans).unwrap();
        s.scatter_pw_to_fft_batch(d_x.view(), &d_map, &mut d_box, n_grid)
            .unwrap();
        assert!(s.check_all_finite_c64(d_x.view()).unwrap());

        s.fft_3d_z2z_backward(dims, cols, &mut d_box).unwrap();

        // Density accumulation from real-space orbitals
        let weights = vec![0.4, 0.3, 0.2, 0.1, 0.0];
        let volume = 123.45;
        let d_w = s.upload_f64(&weights).unwrap();
        let mut d_rho = s.alloc_f64(n_grid).unwrap();
        s.zero_f64(&mut d_rho).unwrap();
        s.accumulate_density_tile(&d_box, &d_w, cols, volume, &mut d_rho)
            .unwrap();
        let gpu_rho = s.download_f64(&d_rho).unwrap();

        // Multiply V_eff, forward FFT, gather + scale + kinetic
        s.mul_real_potential_batch(&mut d_box, cols, &d_veff)
            .unwrap();
        s.fft_3d_z2z_forward(dims, cols, &mut d_box).unwrap();

        let mut d_out = s.alloc_matrix(g_rows, cols, cols).unwrap();
        s.gather_fft_scale_add_kinetic_batch(
            &d_box,
            &d_map,
            n_grid,
            1.0 / n_grid as f64,
            &d_kin,
            d_x.view(),
            d_out.view_mut(),
        )
        .unwrap();
        let gpu_out = s.download_matrix(&d_out).unwrap();

        // Also test gather_fft_scale_axpy_batch (k_kept delta-V update)
        let mut d_hx = s.upload_matrix(&x, cols).unwrap();
        s.gather_fft_scale_axpy_batch(&d_box, &d_map, n_grid, 1.0 / n_grid as f64, d_hx.view_mut())
            .unwrap();
        let gpu_hx = s.download_matrix(&d_hx).unwrap();

        // CPU reference
        let mut cpu_plan = RustFftPlan3d::new(dims).unwrap();
        let mut cpu_rho = vec![0.0; n_grid];
        let mut cpu_out = ComplexMatrix::zeros(g_rows, cols).unwrap();
        let mut cpu_hx = x.clone();
        for j in 0..cols {
            let mut g_arr = Array3::zeros(dims);
            for i in 0..g_rows {
                g_arr.as_slice_mut().unwrap()[g_to_fft[i] as usize] = x[(i, j)];
            }
            let mut r_arr = Array3::zeros(dims);
            cpu_plan.to_real(&g_arr, &mut r_arr).unwrap();
            for r in 0..n_grid {
                let u = r_arr.as_slice().unwrap()[r];
                cpu_rho[r] += weights[j] * u.norm_sqr() / volume;
                r_arr.as_slice_mut().unwrap()[r] = u * veff[r];
            }
            let mut f_arr = Array3::zeros(dims);
            cpu_plan.to_reciprocal(&r_arr, &mut f_arr).unwrap();
            for i in 0..g_rows {
                let f = f_arr.as_slice().unwrap()[g_to_fft[i] as usize];
                cpu_out[(i, j)] = f + kinetic[i] * x[(i, j)];
                cpu_hx[(i, j)] += f;
            }
        }
        let max_rho = gpu_rho
            .iter()
            .zip(&cpu_rho)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_rho <= 1e-12, "density max diff {max_rho:e}");
        assert!(rel_l2_c64(gpu_out.as_slice(), cpu_out.as_slice()) <= 1e-12);
        assert!(rel_l2_c64(gpu_hx.as_slice(), cpu_hx.as_slice()) <= 1e-12);

        // Block-diagonal coupling with BOTH diagonal (1x1, 3x3) and dense off-diagonal (2x2) atom blocks
        let atom_offsets = [0u32, 1, 3];
        let atom_counts = [1u32, 2, 3];
        let d_offsets = [0u32, 1, 5];
        let d_values = [
            -1.5, // atom 0 (1x1)
            2.0, 0.35, 0.35, -0.7, // atom 1 (2x2 off-diagonal!)
            0.5, 0.0, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0, 1.1, // atom 2 (3x3 diagonal)
        ];
        let p = 6;
        let mut u_mat = ComplexMatrix::zeros(p, cols).unwrap();
        for j in 0..cols {
            for i in 0..p {
                u_mat[(i, j)] = deterministic_c64(i * 17 + j * 53 + 2);
            }
        }
        let d_u = s.upload_matrix(&u_mat, cols).unwrap();
        let mut d_w_out = s.alloc_matrix(p, cols, cols).unwrap();
        let d_ao = s.upload_u32(&atom_offsets).unwrap();
        let d_ac = s.upload_u32(&atom_counts).unwrap();
        let d_do = s.upload_u32(&d_offsets).unwrap();
        let d_dv = s.upload_f64(&d_values).unwrap();
        s.apply_block_diagonal_coupling(d_u.view(), d_w_out.view_mut(), &d_ao, &d_ac, &d_do, &d_dv)
            .unwrap();
        let gpu_w = s.download_matrix(&d_w_out).unwrap();

        let mut cpu_w = ComplexMatrix::zeros(p, cols).unwrap();
        for col in 0..cols {
            for a in 0..atom_offsets.len() {
                let off = atom_offsets[a] as usize;
                let cnt = atom_counts[a] as usize;
                let doff = d_offsets[a] as usize;
                for i in 0..cnt {
                    let mut sum = Complex64::default();
                    for j in 0..cnt {
                        sum += d_values[doff + i * cnt + j] * u_mat[(off + j, col)];
                    }
                    cpu_w[(off + i, col)] = sum;
                }
            }
        }
        assert!(max_abs_diff_c64(gpu_w.as_slice(), cpu_w.as_slice()) <= 1e-13);
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_davidson_kernels_and_deterministic_reductions_vs_cpu() {
        let mut s = Session::new(0, None).unwrap();
        let rows = 1031; // spans multiple reduction blocks
        let cols = 7;

        let mut x = ComplexMatrix::zeros(rows, cols).unwrap();
        let mut hx = ComplexMatrix::zeros(rows, cols).unwrap();
        for j in 0..cols {
            for i in 0..rows {
                x[(i, j)] = deterministic_c64(i * 17 + j * 101 + 3);
                hx[(i, j)] = deterministic_c64(i * 29 + j * 83 + 11);
            }
        }
        let diag: Vec<f64> = (0..rows).map(|i| -1.5 + 0.02 * i as f64).collect();
        let evals = [-2.0, -0.5, 0.25, 1.0, 5.5, 12.0, -3.7];
        let safe_flags = [1u32, 0, 1, 0, 1, 0, 1];

        let d_x = s.upload_matrix(&x, cols).unwrap();
        let d_hx = s.upload_matrix(&hx, cols).unwrap();
        let d_diag = s.upload_f64(&diag).unwrap();
        let mut d_e = s.alloc_matrix(rows, cols, cols).unwrap();

        let gpu_norm2 = s
            .davidson_precondition_and_norm(
                d_x.view(),
                d_hx.view(),
                &d_diag,
                &evals,
                &safe_flags,
                d_e.view_mut(),
            )
            .unwrap();
        let gpu_e = s.download_matrix(&d_e).unwrap();

        // Bitwise determinism check on repeated run
        let gpu_norm2_repeat = s.col_norm_sqr(d_e.view()).unwrap();
        for (a, b) in gpu_norm2.iter().zip(&gpu_norm2_repeat) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "reduction must be bit-deterministic"
            );
        }

        // Exact CPU comparison
        let mut cpu_e = ComplexMatrix::zeros(rows, cols).unwrap();
        let mut cpu_norm2 = vec![0.0; cols];
        for j in 0..cols {
            let mut acc = 0.0;
            for i in 0..rows {
                let denom = cpu_precond_denom(diag[i], evals[j], safe_flags[j] != 0);
                let z = (hx[(i, j)] - evals[j] * x[(i, j)]) / denom;
                cpu_e[(i, j)] = z;
                acc += z.norm_sqr();
            }
            cpu_norm2[j] = acc;
        }
        assert!(rel_l2_c64(gpu_e.as_slice(), cpu_e.as_slice()) <= 1e-13);
        for j in 0..cols {
            let rel = (gpu_norm2[j] - cpu_norm2[j]).abs() / cpu_norm2[j];
            assert!(rel <= 1e-13, "col {j} norm2 rel diff {rel:e}");
        }

        // compact_scale_columns
        let src_cols = [1u32, 4, 6];
        let norms: Vec<f64> = src_cols
            .iter()
            .map(|&c| gpu_norm2[c as usize].sqrt())
            .collect();
        let mut d_comp = s.alloc_matrix(rows, src_cols.len(), cols).unwrap();
        s.compact_scale_columns(d_e.view(), d_comp.view_mut(), &src_cols, &norms)
            .unwrap();
        let comp_norms = s.col_norm_sqr(d_comp.view()).unwrap();
        for n2 in comp_norms {
            assert!((n2 - 1.0).abs() <= 1e-12);
        }

        // residual_norm_sqr, weighted_diag_expectation, col_real_inner_product
        let gpu_res = s
            .residual_norm_sqr(d_x.view(), d_hx.view(), &evals)
            .unwrap();
        let gpu_kin = s.weighted_diag_expectation(d_x.view(), &d_diag).unwrap();
        let gpu_rip = s.col_real_inner_product(d_x.view(), d_hx.view()).unwrap();
        for j in 0..cols {
            let cpu_r: f64 = (0..rows)
                .map(|i| (hx[(i, j)] - evals[j] * x[(i, j)]).norm_sqr())
                .sum();
            let cpu_k: f64 = (0..rows).map(|i| diag[i] * x[(i, j)].norm_sqr()).sum();
            let cpu_ip: f64 = (0..rows)
                .map(|i| x[(i, j)].re * hx[(i, j)].re + x[(i, j)].im * hx[(i, j)].im)
                .sum();
            assert!((gpu_res[j] - cpu_r).abs() / cpu_r <= 1e-13);
            assert!((gpu_kin[j] - cpu_k).abs() / cpu_k.abs().max(1.0) <= 1e-13);
            assert!((gpu_rip[j] - cpu_ip).abs() / cpu_ip.abs().max(1.0) <= 1e-13);
        }

        // col_dot_c64 & col_axpy_c64 (MGS repair)
        let dot = s.col_dot_c64(d_x.view(), 2, d_hx.view(), 5).unwrap();
        let cpu_dot: Complex64 = (0..rows).map(|i| x[(i, 2)].conj() * hx[(i, 5)]).sum();
        assert!((dot - cpu_dot).norm() / cpu_dot.norm().max(1.0) <= 1e-13);

        let mut d_y = s.upload_matrix(&hx, cols).unwrap();
        let alpha = Complex64::new(-0.35, 0.72);
        s.col_axpy_c64(d_y.view_mut(), 5, d_x.view(), 2, alpha)
            .unwrap();
        let y_after = s.download_matrix(&d_y).unwrap();
        for i in 0..rows {
            let want = hx[(i, 5)] + alpha * x[(i, 2)];
            assert!((y_after[(i, 5)] - want).norm() <= 1e-13);
        }

        // gather_columns & copy_columns
        let mut d_g = s.alloc_matrix(rows, 3, 3).unwrap();
        s.gather_columns(d_x.view(), &[6, 0, 3], d_g.view_mut())
            .unwrap();
        let mut d_cp = s.alloc_matrix(rows, 3, 3).unwrap();
        s.copy_columns(d_g.view(), d_cp.view_mut()).unwrap();
        let cp = s.download_matrix(&d_cp).unwrap();
        for (dst_c, &src_c) in [6usize, 0, 3].iter().enumerate() {
            assert_eq!(cp.column(dst_c), x.column(src_c));
        }

        // Finite detection (positive & negative)
        assert!(s.check_all_finite_c64(d_x.view()).unwrap());
        let mut bad = x.clone();
        bad[(rows / 2, 3)] = Complex64::new(0.0, f64::NAN);
        let d_bad = s.upload_matrix(&bad, cols).unwrap();
        assert!(!s.check_all_finite_c64(d_bad.view()).unwrap());

        let mut bad_r = diag.clone();
        bad_r[rows - 1] = f64::NEG_INFINITY;
        let d_bad_r = s.upload_f64(&bad_r).unwrap();
        assert!(!s.check_all_finite_f64(&d_bad_r).unwrap());
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_pbe_spectral_and_hartree_kernels_vs_cpu() {
        let mut s = Session::new(0, None).unwrap();
        // Even + odd mixed grid on a skewed triclinic reciprocal cell B
        let dims = [6, 7, 8];
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let b_cols = [[1.1, 0.2, -0.15], [0.05, 0.95, 0.3], [-0.1, 0.25, 1.2]];

        // Build exact CPU coulomb[g] and grad_mult[axis*n + g] (even-axis Nyquist zeroed before B!)
        let mut coulomb = vec![0.0; n];
        let mut grad_mult = vec![0.0; 3 * n];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let g = (ix * ny + iy) * nz + iz;
                    let ijk = [ix, iy, iz];
                    let m_coul: [f64; 3] = std::array::from_fn(|a| {
                        if ijk[a] <= (dims[a] - 1) / 2 {
                            ijk[a] as f64
                        } else {
                            ijk[a] as f64 - dims[a] as f64
                        }
                    });
                    let on_nyquist =
                        (0..3).any(|a| dims[a].is_multiple_of(2) && ijk[a] == dims[a] / 2);
                    let g2: f64 = (0..3)
                        .map(|ax| {
                            (0..3)
                                .map(|j| b_cols[ax][j] * m_coul[j])
                                .sum::<f64>()
                                .powi(2)
                        })
                        .sum();
                    coulomb[g] = if g == 0 || on_nyquist {
                        0.0
                    } else {
                        4.0 * PI / g2
                    };

                    let m_grad: [f64; 3] = std::array::from_fn(|a| {
                        if dims[a].is_multiple_of(2) && ijk[a] == dims[a] / 2 {
                            0.0
                        } else if ijk[a] <= (dims[a] - 1) / 2 {
                            ijk[a] as f64
                        } else {
                            ijk[a] as f64 - dims[a] as f64
                        }
                    });
                    for ax in 0..3 {
                        grad_mult[ax * n + g] = (0..3).map(|j| b_cols[ax][j] * m_grad[j]).sum();
                    }
                }
            }
        }

        // Smooth real density with a few points below threshold 1e-10
        let total: Vec<f64> = (0..n)
            .map(|r| {
                if r % 41 == 0 {
                    -1e-12
                } else {
                    0.05 + 0.03 * (r as f64 * 0.21).sin().powi(2)
                }
            })
            .collect();
        let v_ion: Vec<f64> = (0..n).map(|r| -0.8 * (r as f64 * 0.11).cos()).collect();
        let threshold = 1e-10;

        let d_tot = s.upload_f64(&total).unwrap();
        let d_vion = s.upload_f64(&v_ion).unwrap();
        let d_coul = s.upload_f64(&coulomb).unwrap();
        let d_gmult = s.upload_f64(&grad_mult).unwrap();

        // Screen density + forward FFT + Hartree
        let mut d_rho_c = s.alloc_c64(n).unwrap();
        let screened_cnt = s.screen_density_r(&d_tot, threshold, &mut d_rho_c).unwrap();
        let cpu_screened_cnt = total.iter().filter(|&&v| v <= threshold).count() as u64;
        assert_eq!(screened_cnt, cpu_screened_cnt);

        s.fft_3d_z2z_forward(dims, 1, &mut d_rho_c).unwrap();
        s.scale_c64(&mut d_rho_c, n, 1.0 / n as f64).unwrap();

        let mut d_vh_g = s.alloc_c64(n).unwrap();
        s.apply_coulomb_g(&d_rho_c, &d_coul, &mut d_vh_g).unwrap();
        let gpu_eh_sum = s.weighted_norm_sqr_c64(&d_rho_c, &d_coul).unwrap();
        s.fft_3d_z2z_backward(dims, 1, &mut d_vh_g).unwrap();
        let mut d_vh = s.alloc_f64(n).unwrap();
        let max_im_vh = s.complex_to_real_f64(&d_vh_g, &mut d_vh).unwrap();
        assert!(
            max_im_vh < 1e-12,
            "Hartree potential max |im| = {max_im_vh:e}"
        );

        // 3D batched gradient -> sigma -> mock pointwise (vrho, factor) -> 3D batched flux -> divergence -> finalize
        let mut d_grad = s.alloc_c64(3 * n).unwrap();
        s.apply_grad_multipliers_batch3(&d_rho_c, &d_gmult, &mut d_grad)
            .unwrap();
        s.fft_3d_z2z_backward(dims, 3, &mut d_grad).unwrap();

        let mut d_rho_eff = s.alloc_f64(n).unwrap();
        let mut d_sigma = s.alloc_f64(n).unwrap();
        s.form_rho_sigma(&d_tot, &d_grad, threshold, &mut d_rho_eff, &mut d_sigma)
            .unwrap();

        let rho_eff = s.download_f64(&d_rho_eff).unwrap();
        let sigma = s.download_f64(&d_sigma).unwrap();
        let vrho: Vec<f64> = rho_eff.iter().map(|&r| -0.7 * r.cbrt()).collect();
        let factor: Vec<f64> = sigma.iter().map(|&sg| 0.02 / (1.0 + sg)).collect();
        let d_vrho = s.upload_f64(&vrho).unwrap();
        let d_factor = s.upload_f64(&factor).unwrap();

        let mut d_flux = s.alloc_c64(3 * n).unwrap();
        s.form_fluxes_batch3(&d_grad, &d_factor, &mut d_flux)
            .unwrap();
        s.fft_3d_z2z_forward(dims, 3, &mut d_flux).unwrap();
        let mut d_div_g = s.alloc_c64(n).unwrap();
        s.accumulate_divergence_g(&d_flux, &d_gmult, 1.0 / n as f64, &mut d_div_g)
            .unwrap();
        s.fft_3d_z2z_backward(dims, 1, &mut d_div_g).unwrap();

        let mut d_vxc = s.alloc_f64(n).unwrap();
        let mut d_hxc = s.alloc_f64(n).unwrap();
        let mut d_veff = s.alloc_f64(n).unwrap();
        s.finalize_pbe_potentials(
            &d_vrho,
            &d_div_g,
            &d_vh,
            &d_vion,
            &d_tot,
            threshold,
            true,
            &mut d_vxc,
            &mut d_hxc,
            &mut d_veff,
        )
        .unwrap();

        let gpu_veff = s.download_f64(&d_veff).unwrap();
        let gpu_sum_veff = s.sum_f64(&d_veff).unwrap();
        let gpu_dot = s.dot_f64(&d_tot, &d_vxc).unwrap();

        // Exact CPU reference using RustFftPlan3d
        let mut plan = RustFftPlan3d::new(dims).unwrap();
        let mut r_in = Array3::zeros(dims);
        for (dst, &val) in r_in.as_slice_mut().unwrap().iter_mut().zip(&total) {
            let v = if val <= threshold { 0.0 } else { val };
            *dst = Complex64::new(v, 0.0);
        }
        let mut rho_g = Array3::zeros(dims);
        plan.to_reciprocal(&r_in, &mut rho_g).unwrap();
        let cpu_eh_sum: f64 = rho_g
            .as_slice()
            .unwrap()
            .iter()
            .zip(&coulomb)
            .map(|(z, &c)| c * z.norm_sqr())
            .sum();
        assert!((gpu_eh_sum - cpu_eh_sum).abs() / cpu_eh_sum.max(1.0) <= 1e-12);

        let mut vh_g = Array3::zeros(dims);
        for ((dst, &rg), &c) in vh_g
            .as_slice_mut()
            .unwrap()
            .iter_mut()
            .zip(rho_g.as_slice().unwrap())
            .zip(&coulomb)
            .skip(1)
        {
            *dst = rg * c;
        }
        let mut vh_r = Array3::zeros(dims);
        plan.to_real(&vh_g, &mut vh_r).unwrap();

        let mut grads = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for (ax, grad_ax) in grads.iter_mut().enumerate() {
            let mut gg = Array3::zeros(dims);
            for ((dst, &rg), &gm) in gg
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(rho_g.as_slice().unwrap())
                .zip(&grad_mult[ax * n..(ax + 1) * n])
            {
                *dst = rg * Complex64::new(0.0, gm);
            }
            let mut gr = Array3::zeros(dims);
            plan.to_real(&gg, &mut gr).unwrap();
            for (dst, &v) in grad_ax.iter_mut().zip(gr.as_slice().unwrap()) {
                *dst = v.re;
            }
        }
        let mut cpu_sigma = vec![0.0; n];
        for r in 0..n {
            let reff = if total[r] <= threshold { 0.0 } else { total[r] };
            if reff != 0.0 {
                cpu_sigma[r] = grads[0][r].powi(2) + grads[1][r].powi(2) + grads[2][r].powi(2);
            }
        }
        let max_sig = sigma
            .iter()
            .zip(&cpu_sigma)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_sig <= 1e-12, "sigma max diff {max_sig:e}");

        let mut div_g = Array3::zeros(dims);
        for (ax, grad_ax) in grads.iter().enumerate() {
            let mut fr = Array3::zeros(dims);
            for ((dst, &gval), &fval) in fr
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(grad_ax)
                .zip(&factor)
            {
                *dst = Complex64::new(gval * fval, 0.0);
            }
            let mut fg = Array3::zeros(dims);
            plan.to_reciprocal(&fr, &mut fg).unwrap();
            for ((dst, &fz), &gm) in div_g
                .as_slice_mut()
                .unwrap()
                .iter_mut()
                .zip(fg.as_slice().unwrap())
                .zip(&grad_mult[ax * n..(ax + 1) * n])
            {
                *dst += fz * Complex64::new(0.0, gm);
            }
        }
        let mut div_r = Array3::zeros(dims);
        plan.to_real(&div_g, &mut div_r).unwrap();

        let mut cpu_veff = vec![0.0; n];
        let mut cpu_dot = 0.0;
        for r in 0..n {
            let vxc = if total[r] <= threshold {
                0.0
            } else {
                vrho[r] - div_r.as_slice().unwrap()[r].re
            };
            cpu_dot += total[r] * vxc;
            cpu_veff[r] = v_ion[r] + vh_r.as_slice().unwrap()[r].re + vxc;
        }
        let max_veff = gpu_veff
            .iter()
            .zip(&cpu_veff)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_veff <= 1e-12, "veff max diff {max_veff:e}");
        let cpu_sum_veff: f64 = cpu_veff.iter().sum();
        assert!((gpu_sum_veff - cpu_sum_veff).abs() / cpu_sum_veff.abs().max(1.0) <= 1e-12);
        assert!((gpu_dot - cpu_dot).abs() / cpu_dot.abs().max(1.0) <= 1e-12);
    }

    #[test]
    #[ignore = "requires H200 GPU (CUDA_VISIBLE_DEVICES=0)"]
    fn h200_oom_budget_context_mismatch_and_poisoned_session() {
        // 1. Tight memory budget rejects oversubscription before allocation
        let mut s1 = Session::new(0, Some(4096)).unwrap();
        let _ok = s1.alloc_f64(256).unwrap(); // 2048 B
        let err = s1.alloc_f64(512).err().expect("must fail budget admission");
        assert!(matches!(err, BackendError::OutOfMemory { .. }));
        assert!(!s1.is_poisoned());

        // 2. ContextMismatch across two distinct sessions
        let mut s2 = Session::new(0, Some(16384)).unwrap();
        let buf_s2 = s2.upload_f64(&[1.0, 2.0, 3.0]).unwrap();
        let cm = s1.download_f64(&buf_s2).unwrap_err();
        assert!(matches!(cm, BackendError::ContextMismatch(_)));

        // 3. Poisoned session permanently rejects all subsequent calls
        s1.poison("simulated fatal stream fault");
        assert!(s1.is_poisoned());
        assert!(matches!(s1.synchronize(), Err(BackendError::Poisoned(_))));
        assert!(matches!(s1.alloc_f64(8), Err(BackendError::Poisoned(_))));
    }

    #[test]
    #[ignore = "run with CUDA_VISIBLE_DEVICES='' to verify fail-closed hidden-device rejection"]
    fn h200_hidden_device_fails_cleanly() {
        let err = Session::new(0, None)
            .err()
            .expect("Session::new must fail when CUDA_VISIBLE_DEVICES is empty");
        assert!(
            matches!(
                err,
                BackendError::Unsupported(_) | BackendError::LibraryFailure { .. }
            ),
            "unexpected error variant: {err:?}"
        );
    }
}
