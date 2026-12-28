//! `baandi subspace` (R4a, `docs/roadmap/rpa-crpa-plan.md` 2.8, 2.11, 3.6;
//! ADR 0059; R4A-PROJECTORS slice 1): reference SCF, then atomic-orbital
//! subspace projection with Loewdin orthonormalization and Wigner-Seitz
//! real-space hoppings `H(R)`, or an imported Wannier90 gauge.
//!
//! Outputs:
//! - `subspace.json` (complete record, units, conventions, `projector_fingerprint`,
//!   per-orbital populations, per-k overlap/orthogonality/spilling metrics, `H(R)`
//!   summary, Marzari-Vanderbilt spreads and centers, window reference kind,
//!   per-channel records, the validated cRPA handoff summary)
//! - `subspace_hr.dat` (Wannier90 `seedname_hr.dat` layout, hoppings in eV via
//!   `dft_units`; collinear spin: `subspace_up_hr.dat`, `subspace_down_hr.dat`)
//! - `subspace_populations.csv` (per-orbital raw and Loewdin populations, spreads
//!   and centers in Bohr^2/Bohr and Angstrom^2/Angstrom, per spin channel)
//! - `subspace_weights.csv` (per-k, per-band energies, weights `p_nk`, occupations)
//! - `subspace_bands.csv` (optional, when `[bands]` path is present in input)
//! - `subspace_wf_<i>.xsf` (opt-in `[subspace] write_functions = true`): real and
//!   imaginary parts of the real-space functions on the home cell plus a margin,
//!   XSF (public XCrySDen format description), coordinates in Angstrom
//! - `results.json` (copy of `subspace.json`)
use crate::bands::{Context, err, ev};
use crate::wannier::{GAUGE_CHECK_VERSION, matrix_bits_sha256, parse_amn, projections_from_json};
use dft_cli::run::{RunError, sha256};
use dft_engine::{
    refscf::nscf::BandSolver,
    refstart::StartInput,
    response::{
        subspace::{
            BandWindow, ProjectionSelector, RealSpaceHamiltonian, ReferenceKind,
            SubspaceOccupations, SubspaceOptions, SubspaceResult, WannierGrid, subspace,
        },
        wannier::{
            DEFAULT_GAUGE_TOLERANCE, GAUGE_IMPORT_TOLERANCE, GaugeImportCheck,
            ImportedSubspaceResult, WannierImportOptions, subspace_from_wannier,
        },
    },
};
use dft_geometry::kpath;
use dft_units::{LengthUnit, from_bohr};
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

const OUTPUTS: [&str; 10] = [
    "subspace.json",
    "subspace_hr.dat",
    "subspace_up_hr.dat",
    "subspace_down_hr.dat",
    "subspace_populations.csv",
    "subspace_weights.csv",
    "subspace_bands.csv",
    "subspace_u.mat",
    "subspace_u_dis.mat",
    "results.json",
];

/// Wannier90 `_u.mat` / `_u_dis.mat` text (public Wannier90 3.x file
/// description: comment line, `num_kpts num_wann rows`, then per k a blank
/// line, the fractional k point and the matrix column by column, one
/// `Re Im` pair per line). `rows = None` writes the `num_wann x num_wann`
/// identity (`_u.mat`); `Some(bands)` writes the Loewdin gauge on all
/// `bands` solved bands, zero outside the window (`_u_dis.mat`, row = band
/// index, the layout `baandi subspace` / `crpa` read back with
/// `method = "wannier90"`). Values with 17 significant digits (exact f64
/// round trip); dimensionless.
fn format_gauge_mat(res: &SubspaceResult, rows: Option<usize>) -> String {
    let ch = &res.channels[0];
    let n = res.orbitals.len();
    let (what, nrows) = match rows {
        None => ("_u.mat: identity rotation", n),
        Some(b) => (
            "_u_dis.mat: Loewdin gauge U(k) (rows = all solved bands, zero outside the window)",
            b,
        ),
    };
    let mut out = format!(
        "written by BAANDI subspace (R4-SLICE1B, atomic-projection Loewdin gauge); {what}\n{:>12}{n:>12}{nrows:>12}\n",
        res.k_points.len()
    );
    for (pt, proj) in res.k_points.iter().zip(&ch.projections) {
        writeln!(
            out,
            "\n{:>18.12}{:>18.12}{:>18.12}",
            pt.fractional[0], pt.fractional[1], pt.fractional[2]
        )
        .unwrap();
        for i in 0..n {
            for r in 0..nrows {
                let z = match rows {
                    None => {
                        if r == i {
                            dft_physics::data::Complex64::new(1.0, 0.0)
                        } else {
                            dft_physics::data::Complex64::new(0.0, 0.0)
                        }
                    }
                    Some(_) => proj
                        .window_bands
                        .binary_search(&r)
                        .map(|w| proj.gauge[(w, i)])
                        .unwrap_or_default(),
                };
                writeln!(out, "{:>25.16e}{:>25.16e}", z.re, z.im).unwrap();
            }
        }
    }
    out
}

fn ang(bohr: f64) -> f64 {
    from_bohr(bohr, LengthUnit::Angstrom)
}

fn ang2(bohr2: f64) -> f64 {
    let s = from_bohr(1.0, LengthUnit::Angstrom);
    bohr2 * s * s
}

/// Spin channel name in the records: `total` (unpolarized), `up`, `down`.
fn channel_name(channels: usize, s: usize) -> &'static str {
    match (channels, s) {
        (1, _) => "total",
        (_, 0) => "up",
        _ => "down",
    }
}

pub(crate) fn parse_solver(name: Option<&str>) -> Result<BandSolver, RunError> {
    let label = name.unwrap_or("dense");
    BandSolver::parse(label).ok_or_else(|| {
        err(
            1,
            format!("subspace.band_solver '{label}' must be 'dense', 'davidson' or 'chebyshev'"),
        )
    })
}

fn parse_window(sub: &dft_cli::config::Subspace) -> Result<BandWindow, RunError> {
    match (sub.window_ha, sub.band_range) {
        (Some(_), Some(_)) => Err(err(
            1,
            "subspace: set either window_ha or band_range, not both",
        )),
        (Some([min_ha, max_ha]), None) => {
            if !min_ha.is_finite() || !max_ha.is_finite() || min_ha >= max_ha {
                return Err(err(1, "subspace.window_ha must satisfy min < max"));
            }
            Ok(BandWindow::EnergyRelative { min_ha, max_ha })
        }
        (None, Some([first, last])) => {
            if first == 0 || first > last {
                return Err(err(
                    1,
                    "subspace.band_range uses 1-based inclusive indices with first <= last",
                ));
            }
            Ok(BandWindow::BandRange {
                first: first - 1,
                last: last - 1,
            })
        }
        (None, None) => Ok(BandWindow::All),
    }
}

pub(crate) fn parse_projections(
    sub: &dft_cli::config::Subspace,
) -> Result<Vec<ProjectionSelector>, RunError> {
    let has_shorthand = sub.species.is_some()
        || sub.l.is_some()
        || sub.orbitals.is_some()
        || sub.atoms.is_some()
        || sub.channel.is_some();
    let has_list = !sub.projections.is_empty();
    if has_shorthand && has_list {
        return Err(err(
            1,
            "subspace: use either shorthand keys (species/l/orbitals) or [[subspace.projections]], not both",
        ));
    }
    if has_list {
        return Ok(sub
            .projections
            .iter()
            .map(|p| ProjectionSelector {
                species: p.species.clone(),
                atoms: p.atoms.clone(),
                l: p.l,
                channel: p.channel.clone(),
                orbitals: p.orbitals.clone().unwrap_or_default(),
            })
            .collect());
    }
    let species = sub.species.clone().ok_or_else(|| {
        err(
            1,
            "subspace: provide either 'species' (with 'l' or 'orbitals') or [[subspace.projections]]",
        )
    })?;
    Ok(vec![ProjectionSelector {
        species,
        atoms: sub.atoms.clone(),
        l: sub.l,
        channel: sub.channel.clone(),
        orbitals: sub.orbitals.clone().unwrap_or_default(),
    }])
}

/// Deterministic SHA-256 of everything that defines the projector. The
/// payload of a spin-unpolarized insulator is unchanged from ADR 0059 (same
/// fingerprint for the same input); Fermi-Dirac and collinear runs add their
/// occupation and channel keys.
fn projector_fingerprint(
    ctx: &Context,
    res: &SubspaceResult,
    window: BandWindow,
    frozen_window: Option<BandWindow>,
    disentangle_opts: Option<(usize, f64, f64)>,
) -> String {
    let relative = match res.reference_kind {
        ReferenceKind::ValenceMaximum => "window_ha_relative_vbm",
        ReferenceKind::FermiLevel => "window_ha_relative_fermi",
    };
    let encode_window = |w: BandWindow| match w {
        BandWindow::All => json!({"kind": "all"}),
        BandWindow::BandRange { first, last } => {
            json!({"kind": "band_range_1based", "first": first + 1, "last": last + 1})
        }
        BandWindow::EnergyRelative { min_ha, max_ha } => {
            json!({"kind": relative, "min_bits": min_ha.to_bits(), "max_bits": max_ha.to_bits()})
        }
    };
    let window_json = encode_window(window);
    let mut payload = json!({
        "version": "baandi_subspace_projector_v1",
        "method": "atomic-projection",
        "orthonormalization": "lowdin",
        "harmonic_convention": "dft_upf::radial::real_spherical_harmonic(Condon-Shortley,(-1)^m)",
        "k_mesh": res.k_mesh,
        "window": window_json,
        "pseudopotentials": ctx.pp_metadata,
        "orbitals": res.orbitals.iter().map(|o| json!({
            "index": o.index,
            "atom_index": o.atom_index,
            "species": o.species,
            "orbital_name": o.orbital_name,
            "channel_labels": o.channel_labels,
            "l_values": o.l_values,
            "terms": o.terms.iter().map(|t| json!([t.channel_index, t.l, t.m, t.coeff.to_bits()])).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    });
    if let Some(theta) = res.smearing_ha {
        payload["occupations"] = json!({"kind": "fermi_dirac", "smearing_bits": theta.to_bits()});
    }
    if res.channels.len() == 2 {
        payload["spin_channels"] = json!(2);
    }
    if let Some(fw) = frozen_window {
        payload["frozen_window"] = encode_window(fw);
        if let Some((max_iter, mix, tol)) = disentangle_opts {
            payload["disentangle"] = json!({
                "max_iter": max_iter,
                "mix_bits": mix.to_bits(),
                "tol_bits": tol.to_bits(),
            });
        }
    }
    let canonical = serde_json::to_string(&payload).expect("serializable fingerprint payload");
    sha256(canonical.as_bytes())
}

/// Wannier90 `seedname_hr.dat` text representation (public Wannier90 format
/// specification): 1-based orbital indices, WS degeneracies 15 per line,
/// hoppings in eV via `dft_units`.
fn format_hr_dat_from_real_space(hr: &RealSpaceHamiltonian, tag: &str) -> String {
    let n = hr.num_wann;
    let nrpts = hr.points.len();
    let mut out = String::new();
    writeln!(
        out,
        "written by BAANDI subspace ({tag}); energies in eV, k_mesh={}x{}x{}",
        hr.mesh[0], hr.mesh[1], hr.mesh[2]
    )
    .unwrap();
    writeln!(out, "{n:>12}").unwrap();
    writeln!(out, "{nrpts:>12}").unwrap();
    for (idx, pt) in hr.points.iter().enumerate() {
        write!(out, "{:>5}", pt.degeneracy).unwrap();
        if (idx + 1) % 15 == 0 || idx + 1 == nrpts {
            out.push('\n');
        }
    }
    for (pt, mat) in hr.points.iter().zip(&hr.hoppings) {
        for j in 0..n {
            for i in 0..n {
                let z = mat[(i, j)];
                writeln!(
                    out,
                    "{:>5}{:>5}{:>5}{:>5}{:>5}{:>16.8}{:>16.8}",
                    pt.r[0],
                    pt.r[1],
                    pt.r[2],
                    i + 1,
                    j + 1,
                    ev(z.re),
                    ev(z.im)
                )
                .unwrap();
            }
        }
    }
    out
}

fn format_populations_csv(res: &SubspaceResult) -> String {
    let spin = if res.channels.len() == 1 {
        "spin-unpolarized (factor 2)"
    } else {
        "collinear spin (factor 1 per channel)"
    };
    let mut out = format!(
        "# baandi subspace populations (R4a, ADR 0059; spreads R4A-PROJECTORS); {spin}; 1-based orbital_index, 0-based atom_index; Marzari-Vanderbilt spreads in Bohr^2 and Angstrom^2, centers (Cartesian) in Bohr and Angstrom\norbital_index,atom_index,species,orbital,l_values,channels,raw_all_bands,raw_in_window,lowdin_in_window,spin,spread_bohr2,spread_ang2,center_x_bohr,center_y_bohr,center_z_bohr,center_x_ang,center_y_ang,center_z_ang\n"
    );
    for (s, ch) in res.channels.iter().enumerate() {
        for (i, orb) in res.orbitals.iter().enumerate() {
            let ls = orb
                .l_values
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("+");
            let chs = orb.channel_labels.join("+");
            let sp = ch.spreads.orbital_spreads_bohr2[i];
            let c = ch.spreads.centers_bohr[i];
            writeln!(
                out,
                "{},{},{},{},{},{},{:.12e},{:.12e},{:.12e},{},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}",
                i + 1,
                orb.atom_index,
                orb.species,
                orb.orbital_name,
                ls,
                chs,
                ch.raw_populations_all[i],
                ch.raw_populations_window[i],
                ch.lowdin_populations[i],
                channel_name(res.channels.len(), s),
                sp,
                ang2(sp),
                c[0],
                c[1],
                c[2],
                ang(c[0]),
                ang(c[1]),
                ang(c[2])
            )
            .unwrap();
        }
    }
    out
}

fn format_weights_csv(res: &SubspaceResult) -> String {
    let mut out = String::from(
        "# baandi subspace band weights p_nk = sum_i |U_ni(k)|^2 (R4a, ADR 0059); 1-based band_index; energies in Ha and eV relative to reference_energy_ha; occupation fraction in [0, 1] per spin channel (without the spin factor)\nk_index,k1,k2,k3,band_index,energy_ha,energy_rel_ev,in_window,weight_p_nk,spin,occupation\n",
    );
    for (s, ch) in res.channels.iter().enumerate() {
        for (k, (pt, proj)) in res.k_points.iter().zip(&ch.projections).enumerate() {
            for (b, &e_ha) in ch.eigenvalues[k].iter().enumerate() {
                let in_win = u8::from(proj.window_bands.binary_search(&b).is_ok());
                writeln!(
                    out,
                    "{},{:.12e},{:.12e},{:.12e},{},{:.12e},{:.12e},{},{:.12e},{},{:.12e}",
                    k,
                    pt.fractional[0],
                    pt.fractional[1],
                    pt.fractional[2],
                    b + 1,
                    e_ha,
                    ev(e_ha - res.reference_energy_ha),
                    in_win,
                    proj.band_weights[b],
                    channel_name(res.channels.len(), s),
                    ch.occupations[k][b]
                )
                .unwrap();
            }
        }
    }
    out
}

/// Wannier-interpolated bands along the `[bands]` path. One `total` channel
/// keeps the R4a layout; two channels add a `spin` column.
fn write_interpolated_bands_from_hr(
    ctx: &Context,
    channels: &[(&str, &RealSpaceHamiltonian)],
    reference_energy_ha: f64,
    tag: &str,
) -> Result<Option<usize>, RunError> {
    let Some(bands_cfg) = &ctx.config.bands else {
        return Ok(None);
    };
    let vertices = match (&bands_cfg.preset, &bands_cfg.points) {
        (Some(name), None) => kpath::preset(&ctx.cell, name).map_err(|e| err(1, e))?,
        (None, Some(points)) => points
            .iter()
            .map(|p| kpath::Vertex {
                label: p.label.clone(),
                fractional: p.fractional,
                break_before: p.break_before,
            })
            .collect(),
        _ => {
            return Err(err(
                1,
                "supply exactly one of bands.preset and bands.points",
            ));
        }
    };
    if bands_cfg.points_per_segment.is_some() && bands_cfg.spacing_inv_bohr.is_some() {
        return Err(err(1, "choose points_per_segment or spacing_inv_bohr"));
    }
    let path = kpath::generate(
        &ctx.cell,
        &vertices,
        bands_cfg.points_per_segment.unwrap_or(20),
        bands_cfg.spacing_inv_bohr,
    )
    .map_err(|e| err(1, format!("bands path: {e}")))?;
    let spin_column = channels.len() > 1;
    let mut csv = format!(
        "# baandi subspace Wannier-interpolated bands ({tag}); energies in Ha and eV relative to reference_energy_ha\nk_index,distance_inv_bohr,k1,k2,k3,band_index,energy_ha,energy_rel_ev{}\n",
        if spin_column { ",spin" } else { "" }
    );
    for (name, hr) in channels {
        for (k_idx, (&frac, &dist)) in path.fractional.iter().zip(&path.distances).enumerate() {
            let evals = hr.interpolate_eigenvalues(frac).map_err(|e| err(4, e))?;
            for (b, &e_ha) in evals.iter().enumerate() {
                write!(
                    csv,
                    "{},{:.12e},{:.12e},{:.12e},{:.12e},{},{:.12e},{:.12e}",
                    k_idx,
                    dist,
                    frac[0],
                    frac[1],
                    frac[2],
                    b + 1,
                    e_ha,
                    ev(e_ha - reference_energy_ha)
                )
                .unwrap();
                if spin_column {
                    write!(csv, ",{name}").unwrap();
                }
                csv.push('\n');
            }
        }
    }
    if dft_cli::parallel::rank() == 0 {
        std::fs::write(ctx.out.join("subspace_bands.csv"), csv)?;
    }
    Ok(Some(path.fractional.len()))
}

/// Refuse to replace a non-regular or multiply linked file (outputs named
/// only after the run, so outside the preflight of `Context::load`).
fn check_target(path: &Path) -> Result<(), RunError> {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            return Err(err(
                5,
                format!("refusing nonregular output {}", path.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() > 1 {
                return Err(err(5, "refusing hard-linked output"));
            }
        }
    }
    Ok(())
}

/// XSF text of one complex function on its box (public XSF description:
/// CRYSTAL, PRIMVEC, PRIMCOORD, one BLOCK_DATAGRID_3D with two
/// DATAGRID_3D grids `real` and `imaginary`; general grid, first index
/// fastest). The box is not periodic: `n` points span `(n - 1) / n_cell`
/// lattice vectors from the origin of the first cell. Coordinates in
/// Angstrom; values in Bohr^-3/2 (XSF carries no unit; stated in the
/// comment and in `subspace.json`). Atoms of unknown element are written as
/// atomic number 0 (dummy atom).
fn format_function_xsf(
    ctx: &Context,
    grid: &WannierGrid,
    values_index: usize,
    title: &str,
) -> String {
    let cols = ctx.cell.lattice_columns_bohr();
    let a: [[f64; 3]; 3] = std::array::from_fn(|j| [cols[0][j], cols[1][j], cols[2][j]]);
    let gb = grid.grid_box;
    let p = gb.points();
    let mut out = String::new();
    writeln!(out, "# {title}").unwrap();
    writeln!(
        out,
        "# BAANDI subspace real-space function (R4A-PROJECTORS); coordinates in Angstrom; values in Bohr^-3/2; real and imaginary parts; box first cell {:?}, cells {:?}, grid per cell {:?}; first index fastest",
        gb.first_cell, gb.cells, gb.dims
    )
    .unwrap();
    writeln!(out, "CRYSTAL\nPRIMVEC").unwrap();
    for v in a {
        writeln!(
            out,
            "{:.12e} {:.12e} {:.12e}",
            ang(v[0]),
            ang(v[1]),
            ang(v[2])
        )
        .unwrap();
    }
    writeln!(out, "PRIMCOORD\n{} 1", ctx.atoms.len()).unwrap();
    for atom in &ctx.atoms {
        let z = ctx
            .potentials
            .iter()
            .find(|(label, _)| *label == atom.species)
            .and_then(|(_, pp)| dft_cli::run::volumetric_out::atomic_number(pp.element()).ok())
            .unwrap_or(0);
        let r = ctx
            .cell
            .fractional_to_cartesian_bohr(atom.fractional_position);
        writeln!(
            out,
            "{z} {:.12e} {:.12e} {:.12e}",
            ang(r[0]),
            ang(r[1]),
            ang(r[2])
        )
        .unwrap();
    }
    writeln!(
        out,
        "BEGIN_BLOCK_DATAGRID_3D\nbaandi_function_{}",
        values_index + 1
    )
    .unwrap();
    let origin: [f64; 3] = std::array::from_fn(|c| {
        (0..3)
            .map(|j| gb.first_cell[j] as f64 * a[j][c])
            .sum::<f64>()
    });
    let values = &grid.values[values_index];
    for (name, part) in [("real", 0usize), ("imaginary", 1)] {
        writeln!(out, "BEGIN_DATAGRID_3D_{name}\n{} {} {}", p[0], p[1], p[2]).unwrap();
        writeln!(
            out,
            "{:.12e} {:.12e} {:.12e}",
            ang(origin[0]),
            ang(origin[1]),
            ang(origin[2])
        )
        .unwrap();
        for j in 0..3 {
            let f = (p[j] - 1) as f64 / gb.dims[j] as f64;
            writeln!(
                out,
                "{:.12e} {:.12e} {:.12e}",
                ang(f * a[j][0]),
                ang(f * a[j][1]),
                ang(f * a[j][2])
            )
            .unwrap();
        }
        let mut count = 0usize;
        for z in 0..p[2] {
            for y in 0..p[1] {
                for x in 0..p[0] {
                    let v = values[(x * p[1] + y) * p[2] + z];
                    let w = if part == 0 { v.re } else { v.im };
                    write!(out, "{w:.12e}").unwrap();
                    count += 1;
                    out.push(if count.is_multiple_of(6) { '\n' } else { ' ' });
                }
            }
        }
        if !count.is_multiple_of(6) {
            out.push('\n');
        }
        writeln!(out, "END_DATAGRID_3D").unwrap();
    }
    writeln!(out, "END_BLOCK_DATAGRID_3D").unwrap();
    out
}

fn spreads_json(s: &dft_engine::response::wannier::SpreadReport) -> Value {
    json!({
        "omega_i_bohr2": s.omega_i_bohr2,
        "omega_tilde_bohr2": s.omega_tilde_bohr2,
        "omega_total_bohr2": s.omega_total_bohr2,
        "omega_i_ang2": ang2(s.omega_i_bohr2),
        "omega_tilde_ang2": ang2(s.omega_tilde_bohr2),
        "omega_total_ang2": ang2(s.omega_total_bohr2),
        "orbital_spreads_bohr2": s.orbital_spreads_bohr2,
        "orbital_spreads_ang2": s.orbital_spreads_bohr2.iter().map(|&v| ang2(v)).collect::<Vec<_>>(),
        "centers_bohr": s.centers_bohr,
        "centers_ang": s.centers_bohr.iter().map(|c| [ang(c[0]), ang(c[1]), ang(c[2])]).collect::<Vec<_>>(),
    })
}

fn disentangle_json(r: &dft_engine::response::subspace::DisentangleReport) -> Value {
    json!({
        "initial_omega_i_bohr2": r.initial_omega_i_bohr2,
        "final_omega_i_bohr2": r.final_omega_i_bohr2,
        "initial_omega_i_ang2": ang2(r.initial_omega_i_bohr2),
        "final_omega_i_ang2": ang2(r.final_omega_i_bohr2),
        "iterations": r.iterations,
        "converged": r.converged,
        "max_frozen_eigenvalue_error_ha": r.max_frozen_eigenvalue_error_ha,
        "max_frozen_eigenvalue_error_ev": ev(r.max_frozen_eigenvalue_error_ha),
        "max_frozen_weight_defect": r.max_frozen_weight_defect,
    })
}

/// Inputs of the Wannier90 gauge import, read and checked before any
/// computation (`[subspace] method = "wannier90"`; shared by `baandi
/// subspace` and `baandi crpa`).
pub(crate) struct WannierPlan {
    pub seedname: String,
    pub u_path: PathBuf,
    pub u_dis_path: PathBuf,
    pub export_path: PathBuf,
    pub record: Value,
    pub amn_file_sha: String,
    pub options: WannierImportOptions,
}

impl WannierPlan {
    /// Read and check `wannier_export.json`, the `.amn` and the `_u.mat` /
    /// `_u_dis.mat` gauges. Fermi-Dirac ground states reject: the import
    /// builds insulator occupations, so a metal would get integer
    /// occupations (or an odd-electron error); metals use the
    /// atomic-projection subspace until the import re-solves the Fermi level.
    pub(crate) fn prepare(
        input: &Path,
        ctx: &Context,
        section: &dft_cli::config::Subspace,
    ) -> Result<Self, RunError> {
        if ctx.smearing_ha.is_some() {
            return Err(err(
                1,
                "subspace(wannier90): the gauge import supports fixed (insulator) occupations only; use method = 'atomic-projection' for a Fermi-Dirac ground state",
            ));
        }
        if section.write_gauge.is_some() {
            return Err(err(
                1,
                "subspace.write_gauge is implemented for method = 'atomic-projection' only",
            ));
        }
        let k_mesh = section
            .k_mesh
            .or_else(|| ctx.config.response.as_ref().map(|r| r.k_mesh))
            .ok_or_else(|| {
                err(
                    1,
                    "subspace(wannier90) requires k_mesh (or [response].k_mesh)",
                )
            })?;
        let solver = parse_solver(section.band_solver.as_deref())?;
        let eigen_tolerance = section.eigen_tolerance_ha.unwrap_or(1e-6);
        if !eigen_tolerance.is_finite() || eigen_tolerance <= 0.0 {
            return Err(err(1, "subspace.eigen_tolerance_ha must be positive"));
        }
        let gauge_tolerance = section.gauge_tolerance.unwrap_or(DEFAULT_GAUGE_TOLERANCE);
        if !gauge_tolerance.is_finite() || gauge_tolerance <= 0.0 {
            return Err(err(1, "subspace.gauge_tolerance must be positive"));
        }
        let seedname = section.seedname.as_deref().unwrap_or("baandi");
        let wdir_rel = section.wannier_dir.as_ref().ok_or_else(|| {
            err(
                1,
                "subspace.method = 'wannier90' requires subspace.wannier_dir",
            )
        })?;
        let wdir = input.parent().unwrap_or(Path::new(".")).join(wdir_rel);
        let u_path = wdir.join(format!("{seedname}_u.mat"));
        let u_dis_path = wdir.join(format!("{seedname}_u_dis.mat"));

        // Gauge-import consistency record of the export (R4A-PROJECTORS item 5).
        let export_path = wdir.join("wannier_export.json");
        let export: Value = serde_json::from_slice(&std::fs::read(&export_path).map_err(|e| {
            err(
                1,
                format!(
                    "subspace(wannier90): {} is required (the gauge must be checked against the export; re-export with this BAANDI version): {e}",
                    export_path.display()
                ),
            )
        })?)
        .map_err(|e| err(1, format!("{}: {e}", export_path.display())))?;
        let record = export["gauge_consistency"].clone();
        if record["version"] != GAUGE_CHECK_VERSION {
            return Err(err(
                1,
                format!(
                    "subspace(wannier90): {} has no '{GAUGE_CHECK_VERSION}' gauge_consistency record; re-export",
                    export_path.display()
                ),
            ));
        }
        let amn_name = record["amn_file"]
            .as_str()
            .ok_or_else(|| err(1, "gauge_consistency.amn_file missing"))?;
        let amn_path = wdir.join(amn_name);
        let amn_bytes = std::fs::read(&amn_path)?;
        let amn_file_sha = sha256(&amn_bytes);
        if record["amn_file_sha256"].as_str() != Some(amn_file_sha.as_str()) {
            return Err(err(
                1,
                format!(
                    "subspace(wannier90): {} changed after the export (SHA-256 differs from wannier_export.json); re-export",
                    amn_path.display()
                ),
            ));
        }
        let exported_amn = parse_amn(&amn_path)?;
        let check = GaugeImportCheck {
            projections: projections_from_json(&record["projections"])?,
            exported_amn,
            tolerance: GAUGE_IMPORT_TOLERANCE,
        };

        let (k_fractional, u_matrices) = crate::wannier::parse_wannier_mat(&u_path)?;
        let u_dis_matrices = if u_dis_path.is_file() {
            let (k_dis, mats) = crate::wannier::parse_wannier_mat(&u_dis_path)?;
            if k_dis.len() != k_fractional.len() {
                return Err(err(
                    1,
                    "subspace(wannier90): _u_dis.mat k-point count does not match _u.mat",
                ));
            }
            Some(mats)
        } else {
            None
        };
        Ok(Self {
            seedname: seedname.to_owned(),
            u_path,
            u_dis_path,
            export_path,
            record,
            amn_file_sha,
            options: WannierImportOptions {
                k_mesh,
                solver,
                eigen_tolerance,
                k_fractional,
                u_matrices,
                u_dis_matrices,
                gauge_tolerance,
                gauge_check: check,
            },
        })
    }

    /// The imported subspace on the SCF density (collective).
    pub(crate) fn import(
        &self,
        ctx: &Context,
        density: &[dft_physics::data::Array3<f64>],
    ) -> Result<ImportedSubspaceResult, RunError> {
        let potentials: Vec<_> = ctx
            .potentials
            .iter()
            .map(|(label, potential)| dft_engine::SpeciesPotential { label, potential })
            .collect();
        let start = StartInput {
            cell: &ctx.cell,
            atoms: &ctx.atoms,
            potentials: &potentials,
            options: &ctx.options,
        };
        subspace_from_wannier(start, density, &self.options).map_err(|e| err(4, e))
    }

    fn per_k(&self) -> Vec<Value> {
        self.record["per_k"].as_array().cloned().unwrap_or_default()
    }

    /// Projector fingerprint of the imported gauge (ADR 0060 amendment):
    /// gauge files, export hashes and pseudopotentials.
    pub(crate) fn fingerprint(
        &self,
        ctx: &Context,
        res: &ImportedSubspaceResult,
    ) -> Result<String, RunError> {
        let u_bytes = std::fs::read(&self.u_path)?;
        let u_dis_sha = if self.u_dis_path.is_file() {
            Some(sha256(&std::fs::read(&self.u_dis_path)?))
        } else {
            None
        };
        let export_hashes: Vec<Value> = self
            .per_k()
            .iter()
            .map(|e| json!([e["coefficients_sha256"], e["amn_sha256"]]))
            .collect();
        let fp_payload = json!({
            "version": "baandi_subspace_projector_v1",
            "method": "wannier90",
            "k_mesh": res.k_mesh,
            "seedname": self.seedname,
            "u_mat_sha256": sha256(&u_bytes),
            "u_dis_mat_sha256": u_dis_sha,
            "pseudopotentials": ctx.pp_metadata,
            "export_gauge": {
                "amn_file_sha256": self.amn_file_sha,
                "per_k_coefficients_amn_sha256": export_hashes,
            },
        });
        Ok(sha256(
            serde_json::to_string(&fp_payload).unwrap().as_bytes(),
        ))
    }

    /// The `gauge_import_check` record of `subspace.json` and `crpa.json`.
    pub(crate) fn check_json(&self, res: &ImportedSubspaceResult) -> Value {
        let per_k = self.per_k();
        let coefficients_bit_identical: Vec<bool> = res
            .eigenvectors
            .iter()
            .enumerate()
            .map(|(k, c)| {
                per_k.get(k).and_then(|e| e["coefficients_sha256"].as_str())
                    == Some(matrix_bits_sha256(c).as_str())
            })
            .collect();
        json!({
            "version": GAUGE_CHECK_VERSION,
            "export_record": self.export_path.display().to_string(),
            "amn_file_sha256": self.amn_file_sha,
            "tolerance_relative": GAUGE_IMPORT_TOLERANCE,
            "max_relative_defect": max_gauge_defect(res),
            "per_k_relative_defect": res.gauge_check_defects,
            "coefficients_bit_identical": coefficients_bit_identical,
        })
    }
}

pub(crate) fn max_gauge_defect(res: &ImportedSubspaceResult) -> f64 {
    res.gauge_check_defects
        .iter()
        .fold(0.0_f64, |a, &b| a.max(b))
}

fn execute_wannier_import(
    input: &Path,
    ctx: &Context,
    section: &dft_cli::config::Subspace,
) -> Result<(), RunError> {
    if section.write_functions.is_some() || section.function_margin.is_some() {
        return Err(err(
            1,
            "subspace.write_functions is implemented for method = 'atomic-projection' only",
        ));
    }
    if section.frozen_window_ha.is_some()
        || section.disentangle_max_iter.is_some()
        || section.disentangle_mix.is_some()
        || section.disentangle_tol.is_some()
    {
        return Err(err(
            1,
            "subspace.frozen_window_ha and disentangle_* are implemented for method = 'atomic-projection' only",
        ));
    }
    let plan = WannierPlan::prepare(input, ctx, section)?;
    let seedname = plan.seedname.as_str();
    let (u_path, u_dis_path) = (&plan.u_path, &plan.u_dis_path);

    let scf = ctx.scf()?;
    let res = plan.import(ctx, &scf.density)?;
    let interp_k_points = write_interpolated_bands_from_hr(
        ctx,
        &[("total", &res.real_space)],
        res.reference_energy_ha,
        "R4b Wannier90, ADR 0060",
    )?;

    if dft_cli::parallel::rank() == 0 {
        let fingerprint = plan.fingerprint(ctx, &res)?;
        let handoff = res
            .correlated_subspace(fingerprint.clone())
            .map_err(|e| err(4, e))?;

        let mut pop_csv = String::from(
            "# baandi subspace Wannier90 orbital populations (R4b, ADR 0060); spin-unpolarized (factor 2)\norbital_index,population,spread_bohr2,spread_ang2,center_x_ang,center_y_ang,center_z_ang\n",
        );
        for j in 0..res.num_wann {
            let sp = res.spreads.orbital_spreads_bohr2[j];
            let c = res.spreads.centers_bohr[j];
            writeln!(
                pop_csv,
                "{},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}",
                j + 1,
                res.populations[j],
                sp,
                ang2(sp),
                ang(c[0]),
                ang(c[1]),
                ang(c[2])
            )
            .unwrap();
        }
        let mut weights_csv = String::from(
            "# baandi subspace Wannier90 band weights p_nk = sum_j |U_tot_nj(k)|^2 (R4b, ADR 0060)\nk_index,k1,k2,k3,band_index,energy_ha,energy_rel_ev,weight_p_nk\n",
        );
        for (k, (pt, proj)) in res.k_points.iter().zip(&res.projections).enumerate() {
            for (b, &e_ha) in res.eigenvalues[k].iter().enumerate() {
                writeln!(
                    weights_csv,
                    "{},{:.12e},{:.12e},{:.12e},{},{:.12e},{:.12e},{:.12e}",
                    k,
                    pt.fractional[0],
                    pt.fractional[1],
                    pt.fractional[2],
                    b + 1,
                    e_ha,
                    ev(e_ha - res.reference_energy_ha),
                    proj.band_weights[b]
                )
                .unwrap();
            }
        }

        let max_defect = max_gauge_defect(&res);
        let record = json!({
            "kind": "baandi_subspace_r4b_wannier90",
            "schema_version": 1,
            "adr": "0060",
            "method": "wannier90",
            "seedname": seedname,
            "u_mat": u_path.display().to_string(),
            "u_dis_mat": u_dis_path.is_file().then(|| u_dis_path.display().to_string()),
            "projector_fingerprint": fingerprint,
            "input_sha256": ctx.input_hash,
            "pseudopotentials": ctx.pp_metadata,
            "scf": {
                "total_energy_ha": scf.energy,
                "iterations": scf.iterations,
                "path": scf.path,
            },
            "gauge_import_check": plan.check_json(&res),
            "handoff": {
                "gauge_kind": handoff.gauge_kind().name(),
                "reference_kind": handoff.reference_kind().name(),
                "max_orthonormality_defect": handoff.max_orthonormality_defect(),
                "max_weight_sum_defect": handoff.max_weight_sum_defect(),
                "n_orb": handoff.n_orb(),
                "k_points": handoff.nk(),
                "channels": handoff.channels().len(),
            },
            "summary": {
                "num_wann": res.num_wann,
                "bands": res.bands,
                "electrons": res.electrons,
                "occupied_bands": res.occupied,
                "reference_energy_ha": res.reference_energy_ha,
                "reference_kind": "vbm",
                "max_nscf_residual_ha": res.max_residual_ha,
                "max_orthonormality_defect": res.max_orthonormality_defect,
                "wigner_seitz_points": res.real_space.points.len(),
                "hr_hermiticity_defect_ha": res.hr_hermiticity_defect,
                "max_mmn_adjoint_defect": res.max_mmn_adjoint_defect,
                "interpolated_band_kpoints": interp_k_points,
                "total_population": res.populations.iter().sum::<f64>(),
                "spreads": {
                    "omega_i_bohr2": res.spreads.omega_i_bohr2,
                    "omega_tilde_bohr2": res.spreads.omega_tilde_bohr2,
                    "omega_total_bohr2": res.spreads.omega_total_bohr2,
                    "omega_i_ang2": ang2(res.spreads.omega_i_bohr2),
                    "omega_tilde_ang2": ang2(res.spreads.omega_tilde_bohr2),
                    "omega_total_ang2": ang2(res.spreads.omega_total_bohr2),
                },
            },
            "outputs": {
                "json": "subspace.json",
                "hr_dat": "subspace_hr.dat",
                "populations_csv": "subspace_populations.csv",
                "weights_csv": "subspace_weights.csv",
                "bands_csv": interp_k_points.map(|_| "subspace_bands.csv"),
            },
        });
        let text = serde_json::to_string_pretty(&record).expect("json");
        std::fs::write(ctx.out.join("subspace.json"), &text)?;
        std::fs::write(ctx.out.join("results.json"), &text)?;
        std::fs::write(
            ctx.out.join("subspace_hr.dat"),
            format_hr_dat_from_real_space(&res.real_space, "R4b Wannier90, ADR 0060"),
        )?;
        std::fs::write(ctx.out.join("subspace_populations.csv"), pop_csv)?;
        std::fs::write(ctx.out.join("subspace_weights.csv"), weights_csv)?;
        println!(
            "Subspace R4b (wannier90) complete: {} wann, Omega_I={:.4} Ang^2, Omega={:.4} Ang^2, max orth defect {:.3e}, gauge-import check max relative defect {:.3e}",
            res.num_wann,
            ang2(res.spreads.omega_i_bohr2),
            ang2(res.spreads.omega_total_bohr2),
            res.max_orthonormality_defect,
            max_defect
        );
    }
    Ok(())
}

pub fn execute(input: &Path, output: Option<&Path>) -> Result<(), RunError> {
    // Fermi-Dirac inputs admitted (R4-SLICE1B; the engine re-solves the Fermi
    // level on the subspace mesh). Fixed-occupation runs are unchanged.
    let ctx = Context::load_finite(
        input,
        output,
        dft_cli::driver_select::Command::Bands,
        &OUTPUTS,
    )?;
    let section = ctx
        .config
        .subspace
        .as_ref()
        .ok_or_else(|| err(1, "subspace requires a [subspace] table"))?;
    if !ctx.selection.reference() {
        return Err(err(1, "subspace requires the reference driver"));
    }
    let method = section.method.as_deref().unwrap_or("atomic-projection");
    if method == "wannier90" {
        return execute_wannier_import(input, &ctx, section);
    }
    if method != "atomic-projection" {
        return Err(err(
            1,
            format!("subspace.method '{method}' must be 'atomic-projection' or 'wannier90'"),
        ));
    }
    let k_mesh = section
        .k_mesh
        .or_else(|| ctx.config.response.as_ref().map(|r| r.k_mesh))
        .ok_or_else(|| err(1, "subspace requires k_mesh (or [response].k_mesh)"))?;
    let solver = parse_solver(section.band_solver.as_deref())?;
    let window = parse_window(section)?;
    let frozen_window = match section.frozen_window_ha {
        Some([min_ha, max_ha]) => {
            if !min_ha.is_finite() || !max_ha.is_finite() || min_ha >= max_ha {
                return Err(err(1, "subspace.frozen_window_ha must satisfy min < max"));
            }
            Some(BandWindow::EnergyRelative { min_ha, max_ha })
        }
        None => None,
    };
    let disentangle_max_iter = section
        .disentangle_max_iter
        .unwrap_or(dft_engine::response::subspace::DEFAULT_DISENTANGLE_MAX_ITER);
    if disentangle_max_iter == 0 {
        return Err(err(1, "subspace.disentangle_max_iter must be positive"));
    }
    let disentangle_mix = section
        .disentangle_mix
        .unwrap_or(dft_engine::response::subspace::DEFAULT_DISENTANGLE_MIX);
    if !disentangle_mix.is_finite() || disentangle_mix <= 0.0 || disentangle_mix > 1.0 {
        return Err(err(
            1,
            "subspace.disentangle_mix must be finite and in (0, 1]",
        ));
    }
    let disentangle_tol = section
        .disentangle_tol
        .unwrap_or(dft_engine::response::subspace::DEFAULT_DISENTANGLE_TOL);
    if !disentangle_tol.is_finite() || disentangle_tol <= 0.0 {
        return Err(err(1, "subspace.disentangle_tol must be positive"));
    }
    let projections = parse_projections(section)?;
    let eigen_tolerance = section.eigen_tolerance_ha.unwrap_or(1e-6);
    if !eigen_tolerance.is_finite() || eigen_tolerance <= 0.0 {
        return Err(err(1, "subspace.eigen_tolerance_ha must be positive"));
    }
    let singular_tolerance = section
        .singular_tolerance
        .unwrap_or(dft_engine::response::subspace::DEFAULT_SINGULAR_TOLERANCE);
    let function_margin = match (section.write_functions, section.function_margin) {
        (Some(true), m) => Some(m.unwrap_or(1)),
        (_, Some(_)) => {
            return Err(err(
                1,
                "subspace.function_margin requires subspace.write_functions = true",
            ));
        }
        _ => None,
    };
    let write_gauge = section.write_gauge == Some(true);
    if write_gauge && ctx.config.collinear() {
        return Err(err(
            1,
            "subspace.write_gauge: the Wannier90 gauge import is spin-unpolarized; collinear gauges are not written",
        ));
    }
    // The subspace driver re-solves ONE Fermi level over both channels
    // (`Constraint::Total`); a fixed-moment FD ground state has two channel
    // chemical potentials, so it would be re-occupied inconsistently.
    if ctx.smearing_ha.is_some()
        && ctx.config.collinear()
        && ctx.config.finite_constraint() != dft_physics::occupations::Constraint::Total
    {
        return Err(err(
            1,
            "subspace: a fixed-moment Fermi-Dirac ground state has one chemical potential per channel; the subspace re-solves one Fermi level (free moment only); remove spin.total_moment / n_up / n_down",
        ));
    }
    // Fermi-Dirac ground states (the only smearing the input layer accepts:
    // non-monotone schemes are rejected by `occupations.mode`).
    let occupations = match ctx.smearing_ha {
        Some(theta_ha) => SubspaceOccupations::FermiDirac { theta_ha },
        None => SubspaceOccupations::Fixed,
    };

    let scf = ctx.scf()?;
    let potentials: Vec<_> = ctx
        .potentials
        .iter()
        .map(|(label, potential)| dft_engine::SpeciesPotential { label, potential })
        .collect();
    let start = StartInput {
        cell: &ctx.cell,
        atoms: &ctx.atoms,
        potentials: &potentials,
        options: &ctx.options,
    };
    let mut opts = SubspaceOptions::new(k_mesh, projections);
    opts.bands = section.bands;
    opts.solver = solver;
    opts.eigen_tolerance = eigen_tolerance;
    opts.window = window;
    opts.frozen_window = frozen_window;
    opts.disentangle_max_iter = disentangle_max_iter;
    opts.disentangle_mix = disentangle_mix;
    opts.disentangle_tol = disentangle_tol;
    opts.singular_tolerance = singular_tolerance;
    opts.occupations = occupations;
    opts.function_margin = function_margin;

    let res = subspace(start, &scf.density, &opts).map_err(|e| err(4, e))?;
    let fingerprint = projector_fingerprint(
        &ctx,
        &res,
        window,
        frozen_window,
        frozen_window.map(|_| (disentangle_max_iter, disentangle_mix, disentangle_tol)),
    );
    let handoff = res
        .correlated_subspace(fingerprint.clone())
        .map_err(|e| err(4, e))?;
    let nch = res.channels.len();
    let hr_list: Vec<(&str, &RealSpaceHamiltonian)> = res
        .channels
        .iter()
        .enumerate()
        .map(|(s, c)| (channel_name(nch, s), &c.real_space))
        .collect();
    let interp_k_points =
        write_interpolated_bands_from_hr(&ctx, &hr_list, res.reference_energy_ha, "R4a, ADR 0059")?;

    if dft_cli::parallel::rank() == 0 {
        let ch0 = &res.channels[0];
        let on_site_ha: Vec<Vec<[f64; 2]>> = ch0
            .real_space
            .points
            .iter()
            .position(|p| p.r == [0, 0, 0])
            .map(|idx| {
                let h0 = &ch0.real_space.hoppings[idx];
                (0..ch0.real_space.num_wann)
                    .map(|i| {
                        (0..ch0.real_space.num_wann)
                            .map(|j| [h0[(i, j)].re, h0[(i, j)].im])
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();
        let hr_names: Vec<String> = if nch == 1 {
            vec!["subspace_hr.dat".into()]
        } else {
            (0..nch)
                .map(|s| format!("subspace_{}_hr.dat", channel_name(nch, s)))
                .collect()
        };

        // Real-space functions (opt-in XSF).
        let mut function_files: Vec<Vec<String>> = Vec::new();
        for (s, ch) in res.channels.iter().enumerate() {
            let mut names = Vec::new();
            if let Some(grid) = &ch.functions {
                for i in 0..grid.values.len() {
                    let name = if nch == 1 {
                        format!("subspace_wf_{}.xsf", i + 1)
                    } else {
                        format!("subspace_wf_{}_{}.xsf", channel_name(nch, s), i + 1)
                    };
                    let path = ctx.out.join(&name);
                    check_target(&path)?;
                    let o = &res.orbitals[i];
                    let title = format!(
                        "function {} ({} on atom {} {}), spin {}",
                        i + 1,
                        o.orbital_name,
                        o.atom_index,
                        o.species,
                        channel_name(nch, s)
                    );
                    std::fs::write(&path, format_function_xsf(&ctx, grid, i, &title))?;
                    names.push(name);
                }
            }
            function_files.push(names);
        }

        let channels_json: Vec<Value> = res
            .channels
            .iter()
            .enumerate()
            .map(|(s, ch)| {
                let functions = ch.functions.as_ref().zip(ch.function_checks.as_ref()).map(|(g, c)| {
                    json!({
                        "files": function_files[s],
                        "format": "XSF BLOCK_DATAGRID_3D with DATAGRID_3D_real and DATAGRID_3D_imaginary; non-periodic general grid, first index fastest",
                        "coordinate_units": "Angstrom",
                        "value_units": "Bohr^-3/2",
                        "normalization": "integral over the BvK supercell of |w_i0|^2 = 1",
                        "box_first_cell": g.grid_box.first_cell,
                        "box_cells": g.grid_box.cells,
                        "grid_per_cell": g.grid_box.dims,
                        "box_norms": c.box_norms,
                        "supercell_norm_defect": c.supercell_norm_defect,
                        "m0_defect": c.m0_defect,
                        "grid_vs_spread_center_distance_bohr": c.center_distance_bohr,
                        "grid_vs_spread_center_distance_ang": c.center_distance_bohr.iter().map(|&d| ang(d)).collect::<Vec<_>>(),
                        "lost_in_format": "units of the values and the spin channel (stated here and in the comment line); atoms of unknown element are written as atomic number 0",
                    })
                });
                json!({
                    "spin": channel_name(nch, s),
                    "occupied_bands": ch.occupied,
                    "window_electrons": ch.window_electrons,
                    "max_orthonormality_defect": ch.max_orthonormality_defect,
                    "min_overlap_eigenvalue": ch.min_overlap_eigenvalue,
                    "mean_spilling": ch.mean_spilling,
                    "hr_hermiticity_defect_ha": ch.hr_hermiticity_defect,
                    "hr_dat": hr_names[s],
                    "total_lowdin_population": ch.lowdin_populations.iter().sum::<f64>(),
                    "lowdin_populations": ch.lowdin_populations,
                    "raw_populations_window": ch.raw_populations_window,
                    "raw_populations_all_bands": ch.raw_populations_all,
                    "spreads": spreads_json(&ch.spreads),
                    "disentangle": ch.disentangle.as_ref().map(disentangle_json),
                    "functions": functions,
                })
            })
            .collect();
        let moments: Option<Vec<f64>> = (nch == 2).then(|| {
            res.channels[0]
                .lowdin_populations
                .iter()
                .zip(&res.channels[1].lowdin_populations)
                .map(|(u, d)| u - d)
                .collect()
        });

        let mut record = json!({
            "kind": "baandi_subspace_r4a",
            "schema_version": 1,
            "adr": "0059",
            "method": "atomic-projection",
            "orthonormalization": "lowdin",
            "harmonic_convention": "dft_upf::radial::real_spherical_harmonic(Condon-Shortley,(-1)^m)",
            "projector_fingerprint": fingerprint,
            "input_sha256": ctx.input_hash,
            "pseudopotentials": ctx.pp_metadata,
            "scf": {
                "total_energy_ha": scf.energy,
                "iterations": scf.iterations,
                "path": scf.path,
            },
            "settings": {
                "k_mesh": res.k_mesh,
                "k_points": res.k_points.len(),
                "bands": res.bands,
                "band_solver": solver.name(),
                "eigen_tolerance_ha": eigen_tolerance,
                "singular_tolerance": singular_tolerance,
                "window": match window {
                    BandWindow::All => json!({"kind": "all"}),
                    BandWindow::BandRange { first, last } => {
                        json!({"kind": "band_range", "first_1based": first + 1, "last_1based": last + 1})
                    }
                    BandWindow::EnergyRelative { min_ha, max_ha } => {
                        json!({"kind": "window_ha", "min_ha": min_ha, "max_ha": max_ha})
                    }
                },
                "frozen_window_ha": section.frozen_window_ha,
                "disentangle_max_iter": frozen_window.map(|_| disentangle_max_iter),
                "disentangle_mix": frozen_window.map(|_| disentangle_mix),
                "disentangle_tol": frozen_window.map(|_| disentangle_tol),
                "occupations": match res.smearing_ha {
                    Some(theta) => json!({"kind": "fermi_dirac", "smearing_ha": theta}),
                    None => json!({"kind": "fixed"}),
                },
                "spin_channels": nch,
                "function_margin_cells": function_margin,
            },
            "summary": {
                "num_wann": res.orbitals.len(),
                "electrons": res.electrons,
                "occupied_bands": ch0.occupied,
                "reference_kind": res.reference_kind.name(),
                "reference_energy_ha": res.reference_energy_ha,
                "fermi_level_ha": (res.reference_kind == ReferenceKind::FermiLevel).then_some(res.reference_energy_ha),
                "fermi_edge_fraction": res.fermi_edge_fraction,
                "valence_maximum_ha": res.valence_maximum_ha,
                "conduction_minimum_ha": res.conduction_minimum_ha,
                "max_nscf_residual_ha": res.max_residual_ha,
                "basis_sizes": [res.basis_sizes.0, res.basis_sizes.1],
                "max_orthonormality_defect": ch0.max_orthonormality_defect,
                "min_overlap_eigenvalue": ch0.min_overlap_eigenvalue,
                "mean_spilling": ch0.mean_spilling,
                "wigner_seitz_points": ch0.real_space.points.len(),
                "hr_hermiticity_defect_ha": ch0.hr_hermiticity_defect,
                "interpolated_band_kpoints": interp_k_points,
                "total_lowdin_population": ch0.lowdin_populations.iter().sum::<f64>(),
                "total_raw_population_window": ch0.raw_populations_window.iter().sum::<f64>(),
                "total_raw_population_all_bands": ch0.raw_populations_all.iter().sum::<f64>(),
                "b1_shells": res.b1_shells,
                "b1_completeness_residual": res.b1_completeness_residual,
                "spreads": spreads_json(&ch0.spreads),
                "disentangle": ch0.disentangle.as_ref().map(disentangle_json),
                "lowdin_moments": moments,
            },
            "channels": channels_json,
            "handoff": {
                "gauge_kind": handoff.gauge_kind().name(),
                "reference_kind": handoff.reference_kind().name(),
                "max_orthonormality_defect": handoff.max_orthonormality_defect(),
                "max_weight_sum_defect": handoff.max_weight_sum_defect(),
                "n_orb": handoff.n_orb(),
                "k_points": handoff.nk(),
                "channels": handoff.channels().len(),
            },
            "orbitals": res.orbitals.iter().enumerate().map(|(i, o)| json!({
                "index_1based": i + 1,
                "atom_index": o.atom_index,
                "species": o.species,
                "position_fractional": o.position_fractional,
                "position_cartesian_bohr": o.position_cartesian_bohr,
                "orbital_name": o.orbital_name,
                "l_values": o.l_values,
                "channel_labels": o.channel_labels,
                "raw_population_all_bands": ch0.raw_populations_all[i],
                "raw_population_window": ch0.raw_populations_window[i],
                "lowdin_population": ch0.lowdin_populations[i],
                "spread_bohr2": ch0.spreads.orbital_spreads_bohr2[i],
                "spread_ang2": ang2(ch0.spreads.orbital_spreads_bohr2[i]),
                "center_bohr": ch0.spreads.centers_bohr[i],
                "center_ang": ch0.spreads.centers_bohr[i].map(ang),
            })).collect::<Vec<_>>(),
            "k_projections": res.k_points.iter().zip(&ch0.projections).enumerate().map(|(k, (pt, p))| json!({
                "k_index": k,
                "k_fractional": pt.fractional,
                "weight": pt.weight,
                "window_bands_1based": p.window_bands.iter().map(|b| b + 1).collect::<Vec<_>>(),
                "overlap_eigenvalues": p.overlap_eigenvalues,
                "orthonormality_defect": p.orthonormality_defect,
                "spilling": p.spilling,
                "hermiticity_defect_ha": p.hermiticity_defect,
            })).collect::<Vec<_>>(),
            "on_site_hamiltonian_ha": on_site_ha,
            "outputs": {
                "json": "subspace.json",
                "hr_dat": if nch == 1 { json!("subspace_hr.dat") } else { json!(hr_names) },
                "populations_csv": "subspace_populations.csv",
                "weights_csv": "subspace_weights.csv",
                "bands_csv": interp_k_points.map(|_| "subspace_bands.csv"),
                "functions_xsf": function_files.concat(),
            },
        });
        if write_gauge {
            record["outputs"]["gauge_mat"] = json!({
                "u_mat": "subspace_u.mat",
                "u_dis_mat": "subspace_u_dis.mat",
                "layout": "Wannier90 _u.mat / _u_dis.mat (num_kpts num_wann rows; per k: fractional k, column-major Re Im pairs); _u.mat = identity, _u_dis.mat rows = all solved bands (zero outside the window); 17 significant digits",
                "import": "copy to <seedname>_u.mat / <seedname>_u_dis.mat next to the wannier-export files of the same bands, mesh, solver and projections; [subspace] method = 'wannier90'",
            });
            std::fs::write(ctx.out.join("subspace_u.mat"), format_gauge_mat(&res, None))?;
            std::fs::write(
                ctx.out.join("subspace_u_dis.mat"),
                format_gauge_mat(&res, Some(res.bands)),
            )?;
        }
        let text = serde_json::to_string_pretty(&record).expect("json");
        std::fs::write(ctx.out.join("subspace.json"), &text)?;
        std::fs::write(ctx.out.join("results.json"), &text)?;
        for (s, ch) in res.channels.iter().enumerate() {
            std::fs::write(
                ctx.out.join(&hr_names[s]),
                format_hr_dat_from_real_space(&ch.real_space, "R4a, ADR 0059"),
            )?;
        }
        std::fs::write(
            ctx.out.join("subspace_populations.csv"),
            format_populations_csv(&res),
        )?;
        std::fs::write(
            ctx.out.join("subspace_weights.csv"),
            format_weights_csv(&res),
        )?;
        println!(
            "Subspace R4a complete: {} orbitals, {} channel(s), {} WS points, max orth defect {:.3e}, min S eig {:.3e}, mean spilling {:.4}, Omega_I {:.4} Ang^2, reference {} {:.6} Ha",
            res.orbitals.len(),
            nch,
            ch0.real_space.points.len(),
            ch0.max_orthonormality_defect,
            ch0.min_overlap_eigenvalue,
            ch0.mean_spilling,
            ang2(ch0.spreads.omega_i_bohr2),
            res.reference_kind.name(),
            res.reference_energy_ha
        );
        if let Some(dis) = &ch0.disentangle {
            println!(
                "Subspace SMV frozen-window disentanglement: {} iters (converged={}), Omega_I {:.4} -> {:.4} Ang^2, max frozen eig err {:.3e} Ha ({:.3e} eV), max frozen weight defect {:.3e}",
                dis.iterations,
                dis.converged,
                ang2(dis.initial_omega_i_bohr2),
                ang2(dis.final_omega_i_bohr2),
                dis.max_frozen_eigenvalue_error_ha,
                ev(dis.max_frozen_eigenvalue_error_ha),
                dis.max_frozen_weight_defect,
            );
        }
    }
    Ok(())
}

/// Ephemeral scratch directory removed automatically on drop so in-process NEGF
/// subspace runs never create a stray `results/` directory in CWD.
struct EphemeralSubspaceScratch(PathBuf);

impl EphemeralSubspaceScratch {
    fn resolve_base(override_base: Option<&std::ffi::OsStr>) -> Result<PathBuf, RunError> {
        match override_base {
            Some(raw) => {
                let path = PathBuf::from(raw);
                if !path.is_absolute() {
                    return Err(err(1, "BAANDI_TEST_TMP must be a nonempty absolute path"));
                }
                Ok(path)
            }
            None => Ok(std::env::temp_dir()),
        }
    }

    fn new() -> Result<Self, RunError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let base = Self::resolve_base(dft_numerics::switches::os(
            dft_numerics::switches::Id::TEST_TMP,
        ))?;
        let dir = base.join(format!("baandi-negf-sub-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for EphemeralSubspaceScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run BAANDI's native in-process SCF + atomic-orbital Löwdin `subspace` projection
/// directly for `[task] type = "negf"` without spawning a child `baandi` process
/// and without creating stray output files in the working directory.
pub(crate) fn run_in_process_for_negf(
    input: &Path,
) -> Result<dft_cli::negf_workflow::SubspaceComponentOutput, RunError> {
    let scratch = EphemeralSubspaceScratch::new()?;
    let ctx = Context::load_finite(
        input,
        Some(&scratch.0),
        dft_cli::driver_select::Command::Bands,
        &[],
    )?;
    let section = ctx
        .config
        .subspace
        .as_ref()
        .ok_or_else(|| err(1, "subspace requires a [subspace] table"))?;
    if !ctx.selection.reference() {
        return Err(err(1, "subspace requires the reference driver"));
    }
    let method = section.method.as_deref().unwrap_or("atomic-projection");
    if method != "atomic-projection" {
        return Err(err(
            1,
            format!(
                "NEGF in-process subspace supports method = 'atomic-projection' only (found '{method}')"
            ),
        ));
    }
    if ctx.config.collinear() {
        return Err(err(
            1,
            "NEGF TOML workflow supports spin-unpolarized orthonormal Hamiltonians only; collinear DFT inputs are out of scope",
        ));
    }

    let k_mesh = section
        .k_mesh
        .or_else(|| ctx.config.response.as_ref().map(|r| r.k_mesh))
        .ok_or_else(|| err(1, "subspace requires k_mesh (or [response].k_mesh)"))?;
    let solver = parse_solver(section.band_solver.as_deref())?;
    if section.frozen_window_ha.is_some()
        || section.disentangle_max_iter.is_some()
        || section.disentangle_mix.is_some()
        || section.disentangle_tol.is_some()
    {
        return Err(err(
            1,
            "NEGF in-process subspace does not support frozen windows or disentanglement",
        ));
    }
    let window = parse_window(section)?;
    let projections = parse_projections(section)?;
    let eigen_tolerance = section.eigen_tolerance_ha.unwrap_or(1e-6);
    if !eigen_tolerance.is_finite() || eigen_tolerance <= 0.0 {
        return Err(err(1, "subspace.eigen_tolerance_ha must be positive"));
    }
    let singular_tolerance = section
        .singular_tolerance
        .unwrap_or(dft_engine::response::subspace::DEFAULT_SINGULAR_TOLERANCE);
    let occupations = match ctx.smearing_ha {
        Some(theta_ha) => SubspaceOccupations::FermiDirac { theta_ha },
        None => SubspaceOccupations::Fixed,
    };

    let scf = ctx.scf()?;
    let strict_certified = scf.path["certified"].as_bool() == Some(true);
    let standard_verified = scf.path["verified"].as_bool() == Some(true);
    if !strict_certified && !standard_verified {
        return Err(err(
            3,
            "reference SCF is neither strict-certified nor fixed-point verified; refusing to feed unverified state into NEGF cache",
        ));
    }
    let verification_status = if strict_certified {
        "strict_certified".to_string()
    } else {
        "fixed_point_verified".to_string()
    };

    let potentials: Vec<_> = ctx
        .potentials
        .iter()
        .map(|(label, potential)| dft_engine::SpeciesPotential { label, potential })
        .collect();
    let start = StartInput {
        cell: &ctx.cell,
        atoms: &ctx.atoms,
        potentials: &potentials,
        options: &ctx.options,
    };
    let mut opts = SubspaceOptions::new(k_mesh, projections);
    opts.bands = section.bands;
    opts.solver = solver;
    opts.eigen_tolerance = eigen_tolerance;
    opts.window = window;
    opts.singular_tolerance = singular_tolerance;
    opts.occupations = occupations;

    let res = subspace(start, &scf.density, &opts).map_err(|e| err(4, e))?;
    if res.channels.len() != 1 {
        return Err(err(
            1,
            "NEGF TOML workflow requires a single spin-unpolarized subspace channel",
        ));
    }
    let fingerprint = projector_fingerprint(&ctx, &res, window, None, None);
    let handoff = res
        .correlated_subspace(fingerprint.clone())
        .map_err(|e| err(4, e))?;
    let ch0 = &res.channels[0];
    let hamiltonian =
        dft_cli::negf::from_subspace_real_space(&ch0.real_space).map_err(|e| err(4, e))?;

    let cols = ctx.cell.lattice_columns_bohr();
    let lattice_vectors_bohr = [
        [cols[0][0], cols[1][0], cols[2][0]],
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
    ];
    let orbitals = res
        .orbitals
        .iter()
        .enumerate()
        .map(|(i, o)| dft_cli::negf_workflow::OrbitalMetadataRecord {
            index: i + 1,
            atom_index: o.atom_index,
            species: o.species.clone(),
            position_fractional: o.position_fractional,
            orbital_name: o.orbital_name.clone(),
            l_values: o.l_values.clone(),
            channel_labels: o.channel_labels.clone(),
        })
        .collect();

    Ok(dft_cli::negf_workflow::SubspaceComponentOutput {
        certified_scf: true,
        scf_summary: dft_cli::negf_workflow::ScfSummaryRecord {
            converged: true,
            iterations: scf.iterations,
            total_energy_ha: scf.energy,
            verification_status,
            scf_path: scf.path,
        },
        projector_fingerprint: fingerprint,
        gauge_kind: handoff.gauge_kind().name().to_string(),
        reference_kind: res.reference_kind.name().to_string(),
        reference_energy_ha: res.reference_energy_ha,
        lattice_vectors_bohr,
        orbitals,
        wigner_seitz_points: ch0.real_space.points.len(),
        hr_hermiticity_defect_ha: ch0.hr_hermiticity_defect,
        hamiltonian,
    })
}

/// Native in-process [`dft_cli::negf_workflow::SubspaceProvider`] for `baandi`.
pub(crate) struct InProcessNegfSubspaceProvider;

impl dft_cli::negf_workflow::SubspaceProvider for InProcessNegfSubspaceProvider {
    fn compute_component(
        &mut self,
        dft_toml_path: &Path,
    ) -> Result<
        dft_cli::negf_workflow::SubspaceComponentOutput,
        dft_cli::negf_workflow::WorkflowError,
    > {
        run_in_process_for_negf(dft_toml_path)
            .map_err(|e| dft_cli::negf_workflow::WorkflowError::Provider(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dft_numerics::switches::RunConfig;
    use std::ffi::OsString;

    #[test]
    fn ephemeral_subspace_scratch_uses_test_tmp_switch_and_cleans_up_on_drop() {
        let root = std::env::temp_dir().join(format!(
            "baandi-ephemeral-scratch-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let cfg = RunConfig::resolve_with(
            |name| (name == "BAANDI_TEST_TMP").then(|| root.as_os_str().to_os_string()),
            &[],
        )
        .unwrap();
        let created = {
            let _scope = cfg.enter();
            let scratch = EphemeralSubspaceScratch::new().unwrap();
            assert!(scratch.0.starts_with(&root));
            assert!(scratch.0.is_dir());
            scratch.0.clone()
        };
        assert!(!created.exists(), "scratch dir must be removed on drop");

        // Unset falls back to platform temp dir and still cleans up.
        let unset_cfg = RunConfig::resolve_with(|_| None, &[]).unwrap();
        let default_created = {
            let _scope = unset_cfg.enter();
            let scratch = EphemeralSubspaceScratch::new().unwrap();
            assert!(scratch.0.starts_with(std::env::temp_dir()));
            assert!(scratch.0.is_dir());
            scratch.0.clone()
        };
        assert!(
            !default_created.exists(),
            "default scratch dir must be removed on drop"
        );

        // Relative or empty BAANDI_TEST_TMP is rejected cleanly.
        for bad in ["", "relative/scratch"] {
            let bad_cfg = RunConfig::resolve_with(
                |name| (name == "BAANDI_TEST_TMP").then(|| OsString::from(bad)),
                &[],
            )
            .unwrap();
            let _scope = bad_cfg.enter();
            let err = EphemeralSubspaceScratch::new()
                .err()
                .expect("relative/empty BAANDI_TEST_TMP must fail");
            assert!(
                err.to_string()
                    .contains("BAANDI_TEST_TMP must be a nonempty absolute path"),
                "unexpected error for {bad:?}: {err}"
            );
        }

        // Preserve non-Unicode absolute OS paths on Unix without lossy UTF-8 conversion.
        #[cfg(unix)]
        {
            use std::os::unix::ffi::{OsStrExt, OsStringExt};
            let mut bytes = root.as_os_str().as_bytes().to_vec();
            bytes.extend_from_slice(b"/non-utf8-\xff-root");
            let non_utf8_root = PathBuf::from(OsString::from_vec(bytes));
            let non_utf8_cfg = RunConfig::resolve_with(
                |name| {
                    (name == "BAANDI_TEST_TMP").then(|| non_utf8_root.as_os_str().to_os_string())
                },
                &[],
            )
            .unwrap();
            let _scope = non_utf8_cfg.enter();
            let resolved = EphemeralSubspaceScratch::resolve_base(dft_numerics::switches::os(
                dft_numerics::switches::Id::TEST_TMP,
            ))
            .unwrap();
            assert_eq!(resolved, non_utf8_root);

            #[cfg(target_os = "linux")]
            {
                let non_utf8_created = {
                    let scratch = EphemeralSubspaceScratch::new().unwrap();
                    assert!(scratch.0.starts_with(&non_utf8_root));
                    assert!(scratch.0.is_dir());
                    scratch.0.clone()
                };
                assert!(
                    !non_utf8_created.exists(),
                    "non-UTF-8 scratch dir must be removed on drop"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
