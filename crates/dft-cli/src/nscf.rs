//! `baandi nscf` (R1, `docs/roadmap/rpa-crpa-plan.md`): reference SCF, then a
//! many-band fixed-density solve on the `[nscf]` k points with the selected
//! solver. Outputs (Hartree record, eV views): `nscf.json`,
//! `nscf_eigenvalues.csv`, VASP-layout `EIGENVAL` (absolute eV, not VBM
//! referenced). Optional per-k `nscf_bands_v1` checkpoint units with resume.
use crate::bands::{
    Context, HubbardScfRecord, err, ev, hubbard_metadata_json, hubbard_spin_metadata_json,
};
use dft_cli::{nscf_store::NscfStore, run::RunError, run::sha256};
use dft_engine::{
    parallel::SharedComm,
    refscf::{
        self,
        nscf::{BandOptions, BandSolver, NoStore},
    },
    refstart::StartInput,
};
use dft_geometry::kpoints::KPoint;
use serde_json::json;
use std::{collections::BTreeMap, fmt::Write as _, path::Path};

const OUTPUTS: [&str; 4] = [
    "nscf.json",
    "nscf_eigenvalues.csv",
    "EIGENVAL",
    "results.json",
];

fn gamma_mesh(n: [usize; 3]) -> Result<Vec<KPoint>, RunError> {
    if n.contains(&0) {
        return Err(err(1, "nscf.k_mesh entries must be positive"));
    }
    let total = (n[0] * n[1] * n[2]) as f64;
    let mut points = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                points.push(KPoint {
                    fractional: [
                        i as f64 / n[0] as f64,
                        j as f64 / n[1] as f64,
                        k as f64 / n[2] as f64,
                    ],
                    weight: 1. / total,
                });
            }
        }
    }
    Ok(points)
}

pub fn execute(
    input: &Path,
    output: Option<&Path>,
    checkpoint_dir: Option<&Path>,
) -> Result<(), RunError> {
    let ctx = Context::load_postscf(
        input,
        output,
        dft_cli::driver_select::Command::Bands,
        &OUTPUTS,
    )?;
    let section = ctx
        .config
        .nscf
        .as_ref()
        .ok_or_else(|| err(1, "nscf requires an [nscf] table"))?;
    if !ctx.selection.reference() {
        return Err(err(1, "nscf requires the reference driver"));
    }
    // USPP-PAW-NSCF-BANDS: augmented runs use the generalized Davidson (the
    // default solver of this command is dense for norm-conserving runs).
    let augmented = ctx
        .potentials
        .iter()
        .any(|(_, p)| p.class() != dft_upf::PseudopotentialClass::NormConserving);
    let name =
        section
            .band_solver
            .as_deref()
            .unwrap_or(if augmented { "davidson" } else { "dense" });
    if augmented && name != "davidson" {
        return Err(err(
            1,
            format!(
                "nscf.band_solver = {name:?}: USPP/PAW runs support only \"davidson\" (generalized H x = eps S x)"
            ),
        ));
    }
    if augmented && checkpoint_dir.is_some() {
        return Err(err(
            1,
            "nscf --checkpoint-dir: per-k nscf_bands_v1 units are not supported with USPP/PAW pseudopotentials (stage S5)",
        ));
    }
    let solver = BandSolver::parse(name).ok_or_else(|| {
        err(
            1,
            format!("nscf.band_solver = {name:?}: use davidson, dense or chebyshev"),
        )
    })?;
    let tolerance = section.eigen_tolerance_ha.unwrap_or(1e-6);
    let mut band_options = BandOptions::new(section.bands, tolerance, solver);
    band_options.buffer = section.buffer_bands;
    if let Some(d) = section.filter_degree {
        band_options.degree = d;
    }
    if let Some(m) = section.max_iterations {
        band_options.max_iterations = m;
    }
    if solver != BandSolver::Chebyshev
        && (section.buffer_bands.is_some()
            || section.filter_degree.is_some()
            || section.max_iterations.is_some())
    {
        return Err(err(
            1,
            "nscf.buffer_bands/filter_degree/max_iterations apply only to band_solver = \"chebyshev\"",
        ));
    }
    if ctx.options.mixed_basis.is_some() && solver == BandSolver::Chebyshev {
        return Err(err(
            1,
            "nscf: band_solver = \"chebyshev\" is not supported with [mixed_basis] (use \"davidson\" or \"dense\")",
        ));
    }
    let points = match section.k_mesh {
        Some(n) => gamma_mesh(n)?,
        None => ctx.config.basis.resolve_kpoints().map_err(|e| err(1, e))?,
    };
    let scf = ctx.scf()?;
    let density_bytes: Vec<u8> = scf
        .density
        .iter()
        .flat_map(|s| s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .collect();
    let density_sha = sha256(&density_bytes);
    let ranks = SharedComm::active().map_or(1, |c| dft_mpi::Collective::size(&c));
    println!(
        "NSCF: {} k points, {} bands per channel, solver {}, residual certificate {tolerance} Ha",
        points.len(),
        section.bands,
        solver.name()
    );
    let potentials: Vec<_> = ctx
        .potentials
        .iter()
        .map(|(label, potential)| dft_engine::SpeciesPotential { label, potential })
        .collect();
    let input_state = StartInput {
        cell: &ctx.cell,
        atoms: &ctx.atoms,
        potentials: &potentials,
        options: &ctx.options,
    };
    enum HubbardNscfDiag {
        Unpolarized {
            min_ov: Vec<f64>,
            ortho_def: f64,
            prov_sha: String,
            v_sha: String,
        },
        CollinearSpin {
            min_ov: Vec<f64>,
            ortho_def: f64,
            prov_sha: String,
            v_sha: String,
            v_spin_sha: [String; 2],
        },
    }
    let mut store = None;
    let mut hubbard_nscf_diag: Option<HubbardNscfDiag> = None;
    let result = if augmented {
        let state = ctx.augmented_state(&scf)?;
        refscf::nscf::nscf_bands_augmented(input_state, &scf.density, state, &points, band_options)
    } else if let Some(dir) = checkpoint_dir {
        let points_bits: Vec<u8> = points
            .iter()
            .flat_map(|p| {
                p.fractional
                    .iter()
                    .chain(std::iter::once(&p.weight))
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            })
            .collect();
        let pp = ctx
            .pp_metadata
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|p| p["sha256"].as_str().unwrap_or("").to_owned())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        let hubbard_key = match &scf.hubbard {
            Some(h) => h.nscf_store_hubbard_key(),
            None => "none".to_owned(),
        };
        let fingerprint: BTreeMap<String, String> = [
            ("input_sha256", ctx.input_hash.clone()),
            ("upf_sha256", pp),
            ("density_sha256", density_sha.clone()),
            ("points_sha256", sha256(&points_bits)),
            ("solver", solver.name().to_owned()),
            ("bands", section.bands.to_string()),
            ("tolerance_ha_bits", tolerance.to_bits().to_string()),
            ("buffer_bands", format!("{:?}", band_options.buffer)),
            ("filter_degree", band_options.degree.to_string()),
            ("ranks", ranks.to_string()),
            ("threads", ctx.options.threads.to_string()),
            (
                "platform",
                format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            ),
            (
                "backend",
                if dft_numerics::MKL_BACKEND {
                    "mkl"
                } else {
                    "faer"
                }
                .to_owned(),
            ),
            ("code_version", env!("CARGO_PKG_VERSION").to_owned()),
            ("functional", ctx.options.functional.name().to_owned()),
            (
                "pw92_prefactor",
                ctx.options.pw92_prefactor.name().to_owned(),
            ),
            (
                "mixed_basis",
                refscf::frozen_hubbard::mixed_basis_descriptor(ctx.options.mixed_basis.as_deref()),
            ),
            ("hubbard", hubbard_key),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let mut s = NscfStore::new(dir, fingerprint).map_err(|e| err(5, e))?;
        let r = if ctx.options.hubbard.is_some() {
            let hub_scf = scf.hubbard.as_ref().ok_or_else(|| {
                err(
                    4,
                    "hubbard: missing certified FrozenHubbard SCF handoff; refusing NSCF",
                )
            })?;
            match hub_scf {
                HubbardScfRecord::Unpolarized(meta) => {
                    let fh = match SharedComm::active() {
                        Some(comm) => refscf::frozen_hubbard::nscf_bands_frozen_hubbard_staged(
                            input_state,
                            &scf.density,
                            &points,
                            band_options,
                            &meta.frozen,
                            &comm,
                            &mut s,
                        ),
                        None => refscf::frozen_hubbard::nscf_bands_frozen_hubbard_staged(
                            input_state,
                            &scf.density,
                            &points,
                            band_options,
                            &meta.frozen,
                            &refscf::metric::Serial,
                            &mut s,
                        ),
                    };
                    fh.map(|res| {
                        hubbard_nscf_diag = Some(HubbardNscfDiag::Unpolarized {
                            min_ov: res.min_overlap_eigenvalue,
                            ortho_def: res.orthonormality_defect,
                            prov_sha: res.provenance_sha256,
                            v_sha: res.v_frozen_sha256,
                        });
                        res.nscf
                    })
                }
                HubbardScfRecord::CollinearSpin(meta) => {
                    let fh = match SharedComm::active() {
                        Some(comm) => {
                            refscf::frozen_hubbard::nscf_spin_bands_frozen_hubbard_staged(
                                input_state,
                                &scf.density,
                                &points,
                                band_options,
                                &meta.frozen,
                                &comm,
                                &mut s,
                            )
                        }
                        None => refscf::frozen_hubbard::nscf_spin_bands_frozen_hubbard_staged(
                            input_state,
                            &scf.density,
                            &points,
                            band_options,
                            &meta.frozen,
                            &refscf::metric::Serial,
                            &mut s,
                        ),
                    };
                    fh.map(|res| {
                        hubbard_nscf_diag = Some(HubbardNscfDiag::CollinearSpin {
                            min_ov: res.min_overlap_eigenvalue,
                            ortho_def: res.orthonormality_defect,
                            prov_sha: res.provenance_sha256,
                            v_sha: res.v_frozen_sha256,
                            v_spin_sha: res.v_frozen_spin_sha256,
                        });
                        res.nscf
                    })
                }
            }
        } else {
            refscf::nscf::nscf_bands(input_state, &scf.density, &points, band_options, &mut s)
        };
        store = Some(s);
        r
    } else if ctx.options.hubbard.is_some() {
        let hub_scf = scf.hubbard.as_ref().ok_or_else(|| {
            err(
                4,
                "hubbard: missing certified FrozenHubbard SCF handoff; refusing NSCF",
            )
        })?;
        match hub_scf {
            HubbardScfRecord::Unpolarized(meta) => {
                let fh = match SharedComm::active() {
                    Some(comm) => refscf::frozen_hubbard::nscf_bands_frozen_hubbard_staged(
                        input_state,
                        &scf.density,
                        &points,
                        band_options,
                        &meta.frozen,
                        &comm,
                        &mut NoStore,
                    ),
                    None => refscf::frozen_hubbard::nscf_bands_frozen_hubbard_staged(
                        input_state,
                        &scf.density,
                        &points,
                        band_options,
                        &meta.frozen,
                        &refscf::metric::Serial,
                        &mut NoStore,
                    ),
                };
                fh.map(|res| {
                    hubbard_nscf_diag = Some(HubbardNscfDiag::Unpolarized {
                        min_ov: res.min_overlap_eigenvalue,
                        ortho_def: res.orthonormality_defect,
                        prov_sha: res.provenance_sha256,
                        v_sha: res.v_frozen_sha256,
                    });
                    res.nscf
                })
            }
            HubbardScfRecord::CollinearSpin(meta) => {
                let fh = match SharedComm::active() {
                    Some(comm) => refscf::frozen_hubbard::nscf_spin_bands_frozen_hubbard_staged(
                        input_state,
                        &scf.density,
                        &points,
                        band_options,
                        &meta.frozen,
                        &comm,
                        &mut NoStore,
                    ),
                    None => refscf::frozen_hubbard::nscf_spin_bands_frozen_hubbard_staged(
                        input_state,
                        &scf.density,
                        &points,
                        band_options,
                        &meta.frozen,
                        &refscf::metric::Serial,
                        &mut NoStore,
                    ),
                };
                fh.map(|res| {
                    hubbard_nscf_diag = Some(HubbardNscfDiag::CollinearSpin {
                        min_ov: res.min_overlap_eigenvalue,
                        ortho_def: res.orthonormality_defect,
                        prov_sha: res.provenance_sha256,
                        v_sha: res.v_frozen_sha256,
                        v_spin_sha: res.v_frozen_spin_sha256,
                    });
                    res.nscf
                })
            }
        }
    } else {
        refscf::nscf::nscf_bands(
            input_state,
            &scf.density,
            &points,
            band_options,
            &mut NoStore,
        )
    }
    .map_err(|e| err(4, e))?;
    if let Some(s) = &store {
        let units: Vec<(usize, usize)> = (0..result.channels.len())
            .flat_map(|c| (0..points.len()).map(move |k| (c, k)))
            .collect();
        match SharedComm::active() {
            Some(c) => s.write_manifest(&c, &units),
            None => s.write_manifest(&refscf::metric::Serial, &units),
        }
        .map_err(|e| err(5, e))?;
        println!(
            "NSCF checkpoint: {} units resumed (re-certified), {} written",
            s.resumed.len(),
            s.written.len()
        );
    }
    let eigenvalues: Vec<Vec<Vec<f64>>> = result
        .channels
        .iter()
        .map(|c| c.iter().map(|b| b.eigenvalues.clone()).collect())
        .collect();
    let residuals: Vec<Vec<Vec<f64>>> = result
        .channels
        .iter()
        .map(|c| c.iter().map(|b| b.residuals.clone()).collect())
        .collect();
    let max_residual = residuals
        .iter()
        .flatten()
        .flatten()
        .copied()
        .fold(0., f64::max);
    let polarized = eigenvalues.len() == 2;
    let mut csv = String::from(
        "# baandi nscf (R1): absolute Kohn-Sham eigenvalues of the fixed SCF density; energy_ha Hartree, energy_ev eV, residual_ha = fresh ||H psi - e psi|| (Ha)\nchannel,k_index,kx,ky,kz,weight,band,energy_ha,energy_ev,residual_ha\n",
    );
    for (c, channel) in eigenvalues.iter().enumerate() {
        for (k, values) in channel.iter().enumerate() {
            let p = &points[k];
            for (b, e) in values.iter().enumerate() {
                writeln!(
                    csv,
                    "{c},{k},{:.16e},{:.16e},{:.16e},{:.16e},{},{e:.16e},{:.16e},{:.6e}",
                    p.fractional[0],
                    p.fractional[1],
                    p.fractional[2],
                    p.weight,
                    b + 1,
                    ev(*e),
                    residuals[c][k][b]
                )
                .unwrap();
            }
        }
    }
    let mut eigenval = ctx.vasp_header(true, polarized);
    writeln!(
        eigenval,
        "{:.0} {} {}",
        result.electrons,
        points.len(),
        section.bands
    )
    .unwrap();
    for (k, p) in points.iter().enumerate() {
        writeln!(
            eigenval,
            "\n{:.16e} {:.16e} {:.16e} {:.16e}",
            p.fractional[0], p.fractional[1], p.fractional[2], p.weight
        )
        .unwrap();
        #[allow(clippy::needless_range_loop)]
        for b in 0..section.bands {
            if polarized {
                writeln!(
                    eigenval,
                    "{} {:.16e} {:.16e} {:.1} {:.1}",
                    b + 1,
                    ev(eigenvalues[0][k][b]),
                    ev(eigenvalues[1][k][b]),
                    if b < scf.occupied[0] { 1.0 } else { 0.0 },
                    if b < scf.occupied[1] { 1.0 } else { 0.0 }
                )
                .unwrap();
            } else {
                writeln!(
                    eigenval,
                    "{} {:.16e} {:.1}",
                    b + 1,
                    ev(eigenvalues[0][k][b]),
                    if b < scf.occupied[0] { 2.0 } else { 0.0 }
                )
                .unwrap();
            }
        }
    }
    let mut meta = json!({
        "schema_version": 1,
        "kind": "baandi_nscf_r1",
        "code": "rust-dft",
        "code_version": env!("CARGO_PKG_VERSION"),
        "title": ctx.config.system.name,
        "input_sha256": ctx.input_hash,
        "pseudopotentials": ctx.pp_metadata,
        "scf_density_sha256": density_sha,
        "scf_energy_hartree": scf.energy,
        "scf_iterations": scf.iterations,
        "scf_path": scf.path,
        "functional": ctx.options.functional.name(),
        "pw92_prefactor": ctx.options.pw92_prefactor.name(),
        "cutoff_hartree": ctx.options.cutoff_hartree,
        "threads": ctx.options.threads,
        "ranks": ranks,
        "electrons": result.electrons,
        "occupied_bands": scf.occupied,
        "nbands": section.bands,
        "band_solver": solver.name(),
        "eigen_tolerance_hartree": tolerance,
        "max_residual_hartree": max_residual,
        "energy_reference": "absolute Kohn-Sham eigenvalues (Hartree), BAANDI G=0 convention; not VBM referenced",
        "hartree_to_ev": ev(1.0),
        "k_mesh": section.k_mesh,
        "k_sampling": if section.k_mesh.is_some() { "Gamma-centered full mesh, no symmetry reduction" } else { "[basis] k points" },
        "lattice_columns_bohr": ctx.cell.lattice_columns_bohr(),
        "atoms": ctx.atoms.iter().map(|a| json!({"species": a.species, "fractional": a.fractional_position})).collect::<Vec<_>>(),
        "kpoints": points.iter().map(|p| json!({"fractional": p.fractional, "weight": p.weight})).collect::<Vec<_>>(),
        "stats": result.stats.iter().map(|c| c.iter().map(|s| json!({
            "basis_size": s.basis_size, "resumed": s.resumed,
            "iterations": s.iterations, "h_columns": s.h_columns})).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "band_data": {"ordering": "channel_k_band",
            "shape": [eigenvalues.len(), points.len(), section.bands],
            "eigenvalues_ha": eigenvalues, "residuals_ha": residuals},
        "checkpoint": store.as_ref().map(|s| json!({
            "directory": checkpoint_dir.map(|d| d.display().to_string()),
            "format": "nscf_bands_v1 (docs/checkpoint-format.md)",
            "resumed_units": s.resumed, "written_units": s.written})),
    });
    ctx.selection.record(&mut meta);
    if let Some(a) = crate::bands::augmented_json(&result, scf.occupied[0]) {
        meta["augmented"] = a;
    }
    if let Some(mb) = &ctx.options.mixed_basis {
        meta["mixed_basis"] = json!({
            "ecut_pw_ha": ctx.options.cutoff_hartree,
            "ecut_aug_ha": mb.ecut_aug_ha,
            "enrichment": mb.enrichment.label(),
            "overlap_threshold": mb.overlap_threshold,
            "descriptor": refscf::frozen_hubbard::mixed_basis_descriptor(Some(mb)),
        });
    }
    if ctx.options.hubbard.is_some() {
        match (&scf.hubbard, &hubbard_nscf_diag) {
            (
                Some(HubbardScfRecord::Unpolarized(hub_scf)),
                Some(HubbardNscfDiag::Unpolarized {
                    min_ov,
                    ortho_def,
                    prov_sha,
                    v_sha,
                }),
            ) => {
                meta["hubbard"] = hubbard_metadata_json(
                    hub_scf,
                    &scf.density,
                    min_ov,
                    *ortho_def,
                    prov_sha,
                    v_sha,
                )?;
            }
            (
                Some(HubbardScfRecord::CollinearSpin(hub_scf)),
                Some(HubbardNscfDiag::CollinearSpin {
                    min_ov,
                    ortho_def,
                    prov_sha,
                    v_sha,
                    v_spin_sha,
                }),
            ) => {
                meta["schema_version"] = json!(2);
                let f = &hub_scf.frozen;
                meta["spin"] = json!({
                    "mode": "collinear",
                    "channel_order": ["up", "down"],
                    "constraint": f.constraint().label(),
                    "electrons": f.electrons(),
                    "channel_electrons": f.channel_electrons(),
                    "total_moment_mu_b": f.total_moment_mu_b(),
                    "temperature_ha": f.constraint().theta_ha(),
                    "chemical_potentials_ha": f.chemical_potentials_ha(),
                    "occupied_bands": scf.occupied,
                });
                meta["hubbard"] = hubbard_spin_metadata_json(
                    hub_scf,
                    &scf.density,
                    min_ov,
                    *ortho_def,
                    prov_sha,
                    v_sha,
                    v_spin_sha,
                )?;
            }
            _ => {
                return Err(err(
                    4,
                    "hubbard: missing frozen-V_U provenance record; refusing to emit NSCF outputs",
                ));
            }
        }
    }
    ctx.write("nscf_eigenvalues.csv", &csv)?;
    ctx.write("EIGENVAL", &eigenval)?;
    ctx.json("nscf.json", &meta)?;
    ctx.json("results.json", &meta)?;
    println!(
        "NSCF done: max certified residual {max_residual:.3e} Ha; outputs in {}",
        ctx.out.display()
    );
    Ok(())
}
