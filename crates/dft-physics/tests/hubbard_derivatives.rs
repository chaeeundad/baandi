//! DFTU-2 first slice: fixed-orbital complex matrix oracles, not SCF forces.
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm};
use dft_physics::hubbard::{self, Occupations, ProjectorKind, Site, forces, projectors};
use num_complex::Complex64 as C;

fn matrix(rows: usize, cols: usize, f: impl Fn(usize, usize) -> C) -> ComplexMatrix {
    let mut a = ComplexMatrix::zeros(rows, cols).unwrap();
    for j in 0..cols {
        for i in 0..rows {
            a[(i, j)] = f(i, j);
        }
    }
    a
}
fn ao() -> ComplexMatrix {
    matrix(8, 4, |i, j| {
        C::new(
            if i == j {
                1.
            } else {
                0.07 * ((i + j + 1) as f64).sin()
            },
            0.06 * ((2 * i + j + 1) as f64).cos(),
        )
    })
}
fn q() -> Vec<[f64; 3]> {
    (0..8)
        .map(|i| {
            [
                0.13 * (i as f64 - 3.),
                0.17 * ((i % 3) as f64 - 1.),
                0.11 * ((i % 4) as f64 - 1.5),
            ]
        })
        .collect()
}
fn shifted(a: &ComplexMatrix, atom: usize, axis: usize, h: f64) -> ComplexMatrix {
    let qs = q();
    matrix(a.rows(), a.cols(), |i, j| {
        a[(i, j)]
            * if [0, 0, 0, 1][j] == atom {
                C::from_polar(1., -h * qs[i][axis])
            } else {
                C::new(1., 0.)
            }
    })
}
fn projections(a: &ComplexMatrix, psi: &ComplexMatrix) -> ComplexMatrix {
    gemm(a, MatrixOp::Adjoint, psi, MatrixOp::Identity).unwrap()
}
fn state(p: &ComplexMatrix, spin_count: usize, sites: &[Site]) -> Occupations {
    let mut n = Occupations::for_sites(spin_count, sites).unwrap();
    for spin in 0..spin_count {
        for band in 0..p.cols() {
            n.add_band(
                spin,
                p.column(band),
                [0.37, 0.19][band] * (1. - spin as f64 * 0.2),
            );
        }
    }
    n.hermitize();
    n
}
fn energy(
    a: &ComplexMatrix,
    psi: &ComplexMatrix,
    kind: ProjectorKind,
    spins: usize,
    sites: &[Site],
) -> f64 {
    let cols = projectors::hubbard_columns(a, &[0, 1, 2], kind, 0).unwrap();
    hubbard::energy(
        &state(&projections(&cols.columns, psi), spins, sites),
        sites,
    )
    .unwrap()
    .total_ha
}

#[test]
fn atomic_and_full_loewdin_forces_follow_central_difference_trend() {
    let a = ao();
    let psi = matrix(8, 2, |i, j| {
        C::new(
            ((i + 2 * j + 1) as f64).sin(),
            ((2 * i + j + 1) as f64).cos(),
        ) * 0.2
    });
    let sites = [Site {
        atom: 0,
        l: 1,
        u_eff_ha: 0.21,
    }];
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        for spins in [1, 2] {
            let cols = projectors::hubbard_columns(&a, &[0, 1, 2], kind, 0).unwrap();
            let p = projections(&cols.columns, &psi);
            let n = state(&p, spins, &sites);
            let mut v = n.clone();
            hubbard::potential(&n, &sites, &mut v).unwrap();
            for atom in 0..2 {
                for axis in 0..3 {
                    let dao =
                        forces::atomic_displacement(&a, &q(), &[0, 0, 0, 1], atom, axis).unwrap();
                    let dc = forces::projector_derivative(&a, &dao, &[0, 1, 2], kind, 0).unwrap();
                    let dp = projections(&dc, &psi);
                    let mut exact = 0.;
                    for spin in 0..spins {
                        exact += forces::energy_derivative(
                            &p,
                            &dp,
                            &v,
                            spin,
                            &[
                                0.37 * (1. - spin as f64 * 0.2),
                                0.19 * (1. - spin as f64 * 0.2),
                            ],
                        )
                        .unwrap();
                    }
                    let mut errors = Vec::new();
                    let mut fds = Vec::new();
                    for h in [0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625] {
                        let fd = (energy(&shifted(&a, atom, axis, h), &psi, kind, spins, &sites)
                            - energy(&shifted(&a, atom, axis, -h), &psi, kind, spins, &sites))
                            / (2. * h);
                        errors.push((fd - exact).abs());
                        fds.push(fd);
                    }
                    println!(
                        "{kind:?} spins={spins} atom={atom} axis={axis} dE={exact:e} abs_errors={errors:?}"
                    );
                    if kind == ProjectorKind::Atomic && atom == 1 {
                        assert_eq!(exact, 0.);
                        assert!(errors.iter().all(|&e| e == 0.));
                    } else {
                        let best = fds
                            .windows(2)
                            .map(|v| ((4. * v[1] - v[0]) / 3. - exact).abs() / exact.abs())
                            .fold(f64::INFINITY, f64::min);
                        println!("Richardson relative={best:e}");
                        assert!(best < 1e-8, "Richardson relative {best:e}");
                        assert!(
                            errors[1] < 0.4 * errors[0] && errors[2] < 0.4 * errors[1],
                            "missing h^2 trend: {errors:?}"
                        );
                        // In particular, moving atom 1 changes only the Loewdin term.
                        assert!(exact.abs() > 1e-9);
                    }
                }
            }
        }
    }
}

#[test]
fn loewdin_frechet_matches_inverse_sqrt_fd_and_handles_degeneracy() {
    let o = matrix(3, 3, |i, j| {
        if i == j {
            C::new([1., 1., 2.][i], 0.)
        } else {
            C::default()
        }
    });
    let d = matrix(3, 3, |i, j| {
        C::new(0.13 * ((i + j + 1) as f64), 0.07 * (i as f64 - j as f64))
    });
    let zero = matrix(3, 3, |_, _| C::default());
    let (_, dx) = forces::inverse_sqrt_derivative(&o, &d, 0).unwrap();
    let mut best = f64::INFINITY;
    let mut previous: Option<ComplexMatrix> = None;
    let mut raw_errors = Vec::new();
    for h in [0.004, 0.002, 0.001, 0.0005] {
        let plus = matrix(3, 3, |i, j| o[(i, j)] + h * d[(i, j)]);
        let minus = matrix(3, 3, |i, j| o[(i, j)] - h * d[(i, j)]);
        let (xp, _) = forces::inverse_sqrt_derivative(&plus, &zero, 0).unwrap();
        let (xm, _) = forces::inverse_sqrt_derivative(&minus, &zero, 0).unwrap();
        let fd = matrix(3, 3, |i, j| (xp[(i, j)] - xm[(i, j)]) / (2. * h));
        let mut extrap_error = 0_f64;
        let mut err = 0_f64;
        let mut scale = 0_f64;
        for j in 0..3 {
            for i in 0..3 {
                err = err.max(((xp[(i, j)] - xm[(i, j)]) / (2. * h) - dx[(i, j)]).norm());
                scale = scale.max(dx[(i, j)].norm());
                if let Some(old) = &previous {
                    extrap_error = extrap_error
                        .max(((4. * fd[(i, j)] - old[(i, j)]) / 3. - dx[(i, j)]).norm());
                }
            }
        }
        println!("dX h={h:e} relative={:e}", err / scale);
        raw_errors.push(err / scale);
        if previous.is_some() {
            best = best.min(extrap_error / scale);
        }
        previous = Some(fd);
    }
    assert!(raw_errors[1] < 0.4 * raw_errors[0] && raw_errors[2] < 0.4 * raw_errors[1]);
    println!("dX Richardson relative={best:e}");
    assert!(best <= 1e-10, "dX Richardson relative={best:e}");
}

#[test]
fn malformed_or_singular_derivatives_reject_and_zero_u_is_zero() {
    let a = ao();
    let z = matrix(8, 4, |_, _| C::default());
    assert!(forces::atomic_displacement(&a, &q(), &[0, 0, 0, 1], 0, 3).is_err());
    assert!(forces::projector_derivative(&a, &z, &[4], ProjectorKind::Atomic, 0).is_err());
    let singular = matrix(2, 2, |_, _| C::new(1., 0.));
    assert!(forces::inverse_sqrt_derivative(&singular, &singular, 3).is_err());
    let p = matrix(3, 2, |_, _| C::new(0.2, 0.1));
    let sites = [Site {
        atom: 0,
        l: 1,
        u_eff_ha: 0.,
    }];
    let n = state(&p, 1, &sites);
    let mut v = n.clone();
    hubbard::potential(&n, &sites, &mut v).unwrap();
    assert_eq!(
        forces::energy_derivative(&p, &p, &v, 0, &[0.3, 0.2])
            .unwrap()
            .to_bits(),
        0_f64.to_bits()
    );
    assert!(forces::energy_derivative(&p, &p, &v, 1, &[0.3, 0.2]).is_err());
    v.block_mut(0, 0)[1] = C::new(0., 1.);
    assert!(forces::energy_derivative(&p, &p, &v, 0, &[0.3, 0.2]).is_err());
}

/// No SCF: expose radial normalization versus finite-PW normalization for the
/// independently hash-checked Zn/O fixture. Not a QE compatibility claim.
#[test]
#[ignore = "external pinned Zn/O UPFs; no SCF; set DFTU208_NC_DIR"]
fn real_nc_zno_projector_normalization_receipt() {
    use dft_basis::PlaneWaveBasis;
    use dft_geometry::Cell;
    use dft_physics::hubbard::AoChannel;
    use dft_units::Hartree;
    let dir = std::path::PathBuf::from(std::env::var("DFTU208_NC_DIR").unwrap());
    let zinc = dft_upf::parse_upf(&std::fs::read_to_string(dir.join("Zn.upf")).unwrap()).unwrap();
    let oxygen = dft_upf::parse_upf(&std::fs::read_to_string(dir.join("O.upf")).unwrap()).unwrap();
    let cell = Cell::from_user_rows_bohr([[0., 4.3, 4.3], [4.3, 0., 4.3], [4.3, 4.3, 0.]]).unwrap();
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(40.), [0.125, 0.25, 0.125]).unwrap();
    let mut channels = Vec::new();
    for (atom, (label, pp, position)) in [
        ("Zn", &zinc, [0., 0., 0.]),
        ("O", &oxygen, [0.27, 0.25, 0.25]),
    ]
    .iter()
    .enumerate()
    {
        for (channel, w) in pp.atomic_wavefunctions().unwrap().iter().enumerate() {
            let n = projectors::radial_norm_squared(pp, channel).unwrap();
            eprintln!(
                "RADIAL_NORM species={label} channel={channel} l={} norm_squared={n:.17e} scale={:.17e}",
                w.l,
                1. / n.sqrt()
            );
            channels.push(AoChannel {
                atom,
                position_cartesian_bohr: cell.fractional_to_cartesian_bohr(*position),
                potential: pp,
                channel,
                l: w.l,
            });
        }
    }
    let a = projectors::atomic_orbital_columns(
        &basis,
        cell.volume_bohr3(),
        &channels,
        Default::default(),
    )
    .unwrap();
    assert_eq!(a.cols(), 14, "full Zn3s/3p/3d/4s + O2s/2p AO set");
    let selected = [4, 5, 6, 7, 8]; // Zn3d; no selected O shell.
    let atomic = projectors::hubbard_columns(&a, &selected, ProjectorKind::Atomic, 0).unwrap();
    let mut max_atomic_norm_defect = 0_f64;
    for (j, &column) in selected.iter().enumerate() {
        assert_eq!(atomic.columns.column(j), a.column(column));
        let n: f64 = a.column(column).iter().map(|c| c.norm_sqr()).sum();
        max_atomic_norm_defect = max_atomic_norm_defect.max((n - 1.).abs());
        eprintln!("FINITE_PW_NORM Zn3d_column={j} norm_squared={n:.17e}");
    }
    assert!(
        max_atomic_norm_defect > 1e-3,
        "atomic must not be normalized in the finite PW sphere"
    );
    let ortho = projectors::hubbard_columns(&a, &selected, ProjectorKind::OrthoAtomic, 0).unwrap();
    assert!(ortho.orthonormality_defect < 1e-12);
    eprintln!(
        "ORTHO_RECEIPT full_ao={} selected={} defect={:.17e}",
        a.cols(),
        selected.len(),
        ortho.orthonormality_defect
    );
}
