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

fn synthetic_stress_upf(
    element: &str,
    z: f64,
    chis: &[(&str, usize, f64)],
) -> dft_upf::Pseudopotential {
    use std::f64::consts::PI;
    let points = 301usize;
    let (end, r0) = (10.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.17e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            if rv == 0.0 {
                -4.0 * z / PI.sqrt()
            } else {
                -2.0 * z * dft_physics::data::erf(rv) / rv
            }
        })
        .collect();
    let rho: Vec<f64> = r
        .iter()
        .map(|&rv| z * 4.0 * PI * rv * rv * (1.0 / PI).powf(1.5) * (-rv * rv).exp())
        .collect();
    let lmax = chis.iter().map(|c| c.1).max().unwrap_or(0);
    let beta: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv).exp()).collect();
    let beta_xml = format!(
        "<PP_BETA.1 index=\"1\" angular_momentum=\"0\" cutoff_radius=\"10\" cutoff_radius_index=\"{points}\">{}</PP_BETA.1>",
        fmt(&beta)
    );
    let render = |w: &[Vec<f64>]| {
        let mut wfc = String::new();
        for (i, ((label, l, _), v)) in chis.iter().zip(w).enumerate() {
            wfc.push_str(&format!(
                "<PP_CHI.{n} l=\"{l}\" label=\"{label}\" occupation=\"1.0\">{}</PP_CHI.{n}>",
                fmt(v),
                n = i + 1
            ));
        }
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="{element}" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="{lmax}" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="{}" number_of_proj="1" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="10" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{beta_xml}<PP_DIJ>0.0</PP_DIJ></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC>{wfc}</PP_PSWFC></UPF>"#,
            chis.len(),
            fmt(&r),
            fmt(&rab),
            fmt(&local),
            fmt(&rho)
        )
    };
    let raw: Vec<Vec<f64>> = chis
        .iter()
        .map(|(_, l, a)| {
            r.iter()
                .map(|rv| rv.powi(*l as i32 + 1) * (-a * rv * rv).exp())
                .collect()
        })
        .collect();
    let pp = dft_upf::parse_upf(&render(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    dft_upf::parse_upf(&render(&normalized)).unwrap()
}

fn strain_nonsymmetric(
    cell: &dft_geometry::Cell,
    a: usize,
    b: usize,
    h: f64,
) -> dft_geometry::Cell {
    let c = cell.lattice_columns_bohr();
    let mut d = c;
    for (dst, &src) in d[a].iter_mut().zip(&c[b]) {
        *dst += h * src;
    }
    dft_geometry::Cell::from_user_rows_bohr(std::array::from_fn(|i| {
        std::array::from_fn(|j| d[j][i])
    }))
    .unwrap()
}

#[test]
fn atomic_strain_derivatives_match_frozen_miller_fd_all_9_components_and_l0_to_3() {
    use dft_basis::PlaneWaveBasis;
    use dft_geometry::Cell;
    use dft_physics::hubbard::{AoChannel, stress};
    use dft_units::Hartree;
    use dft_upf::radial::RadialEvenRule;

    let metal = synthetic_stress_upf(
        "M",
        4.0,
        &[
            ("1S", 0, 0.7),
            ("2P", 1, 0.9),
            ("3D", 2, 1.1),
            ("4F", 3, 1.3),
        ],
    );
    let neighbor = synthetic_stress_upf("O", 2.0, &[("2S", 0, 0.8), ("2P", 1, 1.0)]);
    let cell =
        Cell::from_user_rows_bohr([[6.2, 0.35, -0.15], [0.25, 6.0, 0.20], [0.10, -0.18, 6.4]])
            .unwrap();
    let frac_m = [0.11, 0.23, 0.07];
    let frac_o = [0.53, 0.47, 0.61];
    let build_channels = |c: &Cell| {
        vec![
            AoChannel {
                atom: 0,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_m),
                potential: &metal,
                channel: 0,
                l: 0,
            },
            AoChannel {
                atom: 0,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_m),
                potential: &metal,
                channel: 1,
                l: 1,
            },
            AoChannel {
                atom: 0,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_m),
                potential: &metal,
                channel: 2,
                l: 2,
            },
            AoChannel {
                atom: 0,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_m),
                potential: &metal,
                channel: 3,
                l: 3,
            },
            AoChannel {
                atom: 1,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_o),
                potential: &neighbor,
                channel: 0,
                l: 0,
            },
            AoChannel {
                atom: 1,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_o),
                potential: &neighbor,
                channel: 1,
                l: 1,
            },
        ]
    };

    for kpt in [[0.0, 0.0, 0.0], [0.125, -0.25, 0.175]] {
        let basis = PlaneWaveBasis::at_k(&cell, Hartree(1.5), kpt).unwrap();
        let channels = build_channels(&cell);
        let dao = stress::atomic_strain_derivatives(
            &basis,
            cell.volume_bohr3(),
            &channels,
            RadialEvenRule::Simpson3_8,
        )
        .unwrap();

        for (a, dao_row) in dao.iter().enumerate() {
            for (b, dao_ab) in dao_row.iter().enumerate() {
                let mut errs = [0.0; 2];
                let mut scale = 0.0_f64;
                for i in 0..dao_ab.rows() {
                    for j in 0..dao_ab.cols() {
                        scale = scale.max(dao_ab[(i, j)].norm());
                    }
                }
                assert!(scale > 1e-4, "expected nontrivial derivative for ({a},{b})");
                for (ih, h) in [1e-3, 5e-4].into_iter().enumerate() {
                    let cp = strain_nonsymmetric(&cell, a, b, h);
                    let cm = strain_nonsymmetric(&cell, a, b, -h);
                    let bp = basis.in_cell(&cp).unwrap();
                    let bm = basis.in_cell(&cm).unwrap();
                    assert_eq!(bp.momenta().len(), basis.momenta().len());
                    assert_eq!(bm.momenta().len(), basis.momenta().len());
                    let aop = projectors::atomic_orbital_columns(
                        &bp,
                        cp.volume_bohr3(),
                        &build_channels(&cp),
                        RadialEvenRule::Simpson3_8,
                    )
                    .unwrap();
                    let aom = projectors::atomic_orbital_columns(
                        &bm,
                        cm.volume_bohr3(),
                        &build_channels(&cm),
                        RadialEvenRule::Simpson3_8,
                    )
                    .unwrap();
                    let mut max_err = 0.0_f64;
                    for j in 0..dao_ab.cols() {
                        for i in 0..dao_ab.rows() {
                            let fd = (aop[(i, j)] - aom[(i, j)]) / (2.0 * h);
                            max_err = max_err.max((fd - dao_ab[(i, j)]).norm());
                        }
                    }
                    errs[ih] = max_err / scale;
                }
                assert!(
                    errs[1] < 1e-6 && errs[1] < 0.30 * errs[0],
                    "k={kpt:?} ({a},{b}): rel_errs={errs:?}"
                );
            }
        }
    }
}

#[test]
fn term_isolated_hubbard_stress_matches_fd_and_is_symmetric_atomic_and_ortho() {
    use dft_basis::PlaneWaveBasis;
    use dft_geometry::Cell;
    use dft_physics::hubbard::{AoChannel, stress};
    use dft_units::Hartree;
    use dft_upf::radial::RadialEvenRule;

    let metal = synthetic_stress_upf("M", 4.0, &[("1S", 0, 0.7), ("3D", 2, 1.1)]);
    let neighbor = synthetic_stress_upf("O", 2.0, &[("2S", 0, 0.8), ("2P", 1, 1.0)]);
    let cell =
        Cell::from_user_rows_bohr([[6.1, 0.30, -0.12], [0.22, 5.9, 0.18], [0.14, -0.15, 6.3]])
            .unwrap();
    let frac_m = [0.09, 0.17, 0.13];
    let frac_o = [0.47, 0.52, 0.56];
    let build_channels = |c: &Cell| {
        vec![
            AoChannel {
                atom: 0,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_m),
                potential: &metal,
                channel: 0,
                l: 0,
            },
            AoChannel {
                atom: 0,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_m),
                potential: &metal,
                channel: 1,
                l: 2,
            },
            AoChannel {
                atom: 1,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_o),
                potential: &neighbor,
                channel: 0,
                l: 0,
            },
            AoChannel {
                atom: 1,
                position_cartesian_bohr: c.fractional_to_cartesian_bohr(frac_o),
                potential: &neighbor,
                channel: 1,
                l: 1,
            },
        ]
    };

    let basis = PlaneWaveBasis::at_k(&cell, Hartree(1.6), [0.125, -0.20, 0.15]).unwrap();
    let ng = basis.momenta().len();
    let channels = build_channels(&cell);
    let ao_mat = projectors::atomic_orbital_columns(
        &basis,
        cell.volume_bohr3(),
        &channels,
        RadialEvenRule::Simpson3_8,
    )
    .unwrap();
    let dao = stress::atomic_strain_derivatives(
        &basis,
        cell.volume_bohr3(),
        &channels,
        RadialEvenRule::Simpson3_8,
    )
    .unwrap();
    let selected = [1, 2, 3, 4, 5]; // M 3D (5 columns); O 2s/2p are non-U neighbors (cols 6..10)
    let sites = [Site {
        atom: 0,
        l: 2,
        u_eff_ha: 0.22,
    }];
    let psi = matrix(ng, 2, |i, j| {
        let phase = (0.37 * (i + 1) as f64 + 1.13 * (j + 1) as f64).sin();
        let phase2 = (0.53 * (i + 2) as f64 - 0.71 * (j + 1) as f64).cos();
        C::new(phase, phase2) / (ng as f64).sqrt()
    });

    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        for spins in [1usize, 2] {
            let cols = projectors::hubbard_columns(&ao_mat, &selected, kind, 0).unwrap();
            let p = projections(&cols.columns, &psi);
            let n = state(&p, spins, &sites);
            let mut v = n.clone();
            hubbard::potential(&n, &sites, &mut v).unwrap();

            let mut analytic = [[0.0; 3]; 3];
            for spin in 0..spins {
                let w = [
                    0.37 * (1.0 - spin as f64 * 0.2),
                    0.19 * (1.0 - spin as f64 * 0.2),
                ];
                let part = stress::stress_contribution(
                    &ao_mat,
                    &dao,
                    &selected,
                    kind,
                    0,
                    &psi,
                    &p,
                    &v,
                    spin,
                    &w,
                    cell.volume_bohr3(),
                )
                .unwrap();
                for (dst_row, src_row) in analytic.iter_mut().zip(&part) {
                    for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                        *dst += src;
                    }
                }
            }

            // Exact rotational invariance: unsymmetrized tensor must be symmetric (incl. xz vs zx).
            for (a, row) in analytic.iter().enumerate() {
                for (b, &val) in row.iter().enumerate().skip(a + 1) {
                    let asym = (val - analytic[b][a]).abs();
                    assert!(
                        asym <= 1e-13,
                        "{kind:?} spins={spins} ({a},{b}) vs ({b},{a}): asym={asym:e}"
                    );
                }
            }

            let eval_eu = |c: &Cell| -> f64 {
                let b_str = basis.in_cell(c).unwrap();
                let ao_s = projectors::atomic_orbital_columns(
                    &b_str,
                    c.volume_bohr3(),
                    &build_channels(c),
                    RadialEvenRule::Simpson3_8,
                )
                .unwrap();
                let cols_s = projectors::hubbard_columns(&ao_s, &selected, kind, 0).unwrap();
                let ps = projections(&cols_s.columns, &psi);
                hubbard::energy(&state(&ps, spins, &sites), &sites)
                    .unwrap()
                    .total_ha
            };

            let vol = cell.volume_bohr3();
            for (a, row) in analytic.iter().enumerate() {
                for (b, &exact) in row.iter().enumerate() {
                    let mut fds = [0.0; 3];
                    let mut errs = [0.0; 3];
                    for (ih, h) in [2e-3, 1e-3, 5e-4].into_iter().enumerate() {
                        let ep = eval_eu(&strain_nonsymmetric(&cell, a, b, h));
                        let em = eval_eu(&strain_nonsymmetric(&cell, a, b, -h));
                        fds[ih] = (ep - em) / (2.0 * h * vol);
                        errs[ih] = (fds[ih] - exact).abs();
                    }
                    let rich = (4.0 * fds[2] - fds[1]) / 3.0;
                    let rel = (rich - exact).abs() / exact.abs().max(1e-12);
                    assert!(
                        rel <= 1e-8,
                        "{kind:?} spins={spins} ({a},{b}): analytic={exact:.12e} rich={rich:.12e} rel={rel:e}"
                    );
                    assert!(
                        errs[2] < 0.35 * errs[1] || errs[2] < 1e-12,
                        "{kind:?} spins={spins} ({a},{b}): missing O(h^2): {errs:?}"
                    );
                }
            }
        }
    }

    // Verify non-U neighbor O strain response is active for OrthoAtomic and zero for Atomic.
    let mut dao_no_neighbor = dao.clone();
    for row in &mut dao_no_neighbor {
        for mat in row {
            for j in 6..mat.cols() {
                for i in 0..mat.rows() {
                    mat[(i, j)] = C::default();
                }
            }
        }
    }
    let w = [0.37, 0.19];
    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let cols = projectors::hubbard_columns(&ao_mat, &selected, kind, 0).unwrap();
        let p = projections(&cols.columns, &psi);
        let n = state(&p, 1, &sites);
        let mut v = n.clone();
        hubbard::potential(&n, &sites, &mut v).unwrap();
        let full = stress::stress_contribution(
            &ao_mat,
            &dao,
            &selected,
            kind,
            0,
            &psi,
            &p,
            &v,
            0,
            &w,
            cell.volume_bohr3(),
        )
        .unwrap();
        let truncated = stress::stress_contribution(
            &ao_mat,
            &dao_no_neighbor,
            &selected,
            kind,
            0,
            &psi,
            &p,
            &v,
            0,
            &w,
            cell.volume_bohr3(),
        )
        .unwrap();
        let diff = full
            .iter()
            .flatten()
            .zip(truncated.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if kind == ProjectorKind::Atomic {
            assert_eq!(diff, 0.0, "Atomic must not depend on non-U neighbor");
        } else {
            assert!(
                diff > 1e-7,
                "OrthoAtomic must include non-U neighbor strain response, got diff={diff:e}"
            );
        }
    }
}
