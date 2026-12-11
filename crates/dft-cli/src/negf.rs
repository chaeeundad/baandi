//! Phase 2a/2b/3 NEGF bulk, supercell device, and fixed-H finite-bias I–V CLI
//! adapters and Wannier90 `*_hr.dat` / `*_htB.dat` file I/O (issue #222,
//! ADR 0017 & ADR 0072).
//!
//! All file parsing, formatting, and energy/SI unit conversions (`eV <-> Ha`,
//! 2019 SI `e, h, k_B` via `dft_units`) live here; `crates/dft-negf` stays pure
//! numerical core with zero file I/O, serde, or logging.

use clap::{Args, ValueEnum};
use dft_engine::response::subspace::RealSpaceHamiltonian as SubspaceRealSpaceHamiltonian;
use dft_negf::device_junction::{
    AlignmentMode, DeviceJunctionSpec, DeviceMapping, EnergyFrame, InterfaceTolerances, LeadGauge,
    WrapAroundPolicy, device_transmission,
};
use dft_negf::landauer_iv::{
    DEFAULT_ABS_TOL, DEFAULT_MAX_EVALUATIONS, DEFAULT_REL_TOL, DEFAULT_TAIL_MULTIPLIER,
    LandauerIvConfig, device_landauer_iv,
};
use dft_negf::principal_layer::{
    DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy, PrincipalLayerLead, RealSpaceHamiltonian,
    TransportAxis, TransverseMesh, build_principal_layer, bulk_transmission,
    folded_band_parity_error,
};
use dft_negf::two_terminal::SolverSettings;
use dft_units::dynamics::{ELEMENTARY_CHARGE_C, PLANCK_H_J_S, kelvin_to_ha};
use dft_units::{EnergyUnit, HARTREE_IN_EV, from_hartree, to_hartree};
use serde_json::json;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

/// Parsed Wannier90 `seedname_hr.dat` file (converted to Hartree a.u., with raw
/// `H(R)` and Wigner-Seitz degeneracies `g(R)` preserved separately so `1/g(R)`
/// is applied exactly once inside `dft-negf`).
#[derive(Clone, Debug)]
pub struct ParsedHrDat {
    pub header: String,
    pub hamiltonian: RealSpaceHamiltonian,
}

/// Convert an in-memory BAANDI `subspace::RealSpaceHamiltonian` (Hartree a.u.)
/// directly into `dft_negf::principal_layer::RealSpaceHamiltonian` without
/// text quantization loss and without pre-dividing by `g(R)`.
pub fn from_subspace_real_space(
    src: &SubspaceRealSpaceHamiltonian,
) -> Result<RealSpaceHamiltonian, String> {
    let nw = src.num_wann;
    if src.points.len() != src.hoppings.len() {
        return Err(format!(
            "subspace RealSpaceHamiltonian mismatch: {} WS points vs {} hopping matrices",
            src.points.len(),
            src.hoppings.len()
        ));
    }
    let mut blocks = Vec::with_capacity(src.points.len());
    for (pt, mat) in src.points.iter().zip(&src.hoppings) {
        if mat.rows() != nw || mat.cols() != nw {
            return Err(format!(
                "subspace hopping block at R={:?} has shape ({}, {}), expected ({nw}, {nw})",
                pt.r,
                mat.rows(),
                mat.cols()
            ));
        }
        let mut col_major = Vec::with_capacity(nw * nw);
        for j in 0..nw {
            for i in 0..nw {
                let z = mat[(i, j)];
                col_major.push((z.re, z.im));
            }
        }
        let blk = HoppingBlock::from_col_major(pt.r, pt.degeneracy, nw, &col_major)
            .map_err(|e| e.to_string())?;
        blocks.push(blk);
    }
    Ok(RealSpaceHamiltonian::new(nw, blocks, "Ha"))
}

/// Parse a Wannier90 `seedname_hr.dat` text payload (energies in eV per public
/// Wannier90 format specification) into Hartree a.u. `RealSpaceHamiltonian`.
///
/// Validates completeness, uniqueness, 1-based orbital bounds, `g(R) >= 1`,
/// and fail-closed Hermiticity/degeneracy symmetry via `dft_negf`. Never divides
/// `H(R)` by `g(R)`.
pub fn parse_hr_dat(text: &str, hermiticity_tol: f64) -> Result<ParsedHrDat, String> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| "hr.dat: missing header line".to_string())?
        .trim()
        .to_string();
    let num_wann: usize = lines
        .next()
        .ok_or_else(|| "hr.dat: missing num_wann line".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("hr.dat: invalid num_wann: {e}"))?;
    let nrpts: usize = lines
        .next()
        .ok_or_else(|| "hr.dat: missing nrpts line".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("hr.dat: invalid nrpts: {e}"))?;
    if num_wann == 0 || nrpts == 0 {
        return Err(format!(
            "hr.dat: num_wann ({num_wann}) and nrpts ({nrpts}) must be positive"
        ));
    }

    let mut degeneracies = Vec::with_capacity(nrpts);
    while degeneracies.len() < nrpts {
        let line = lines.next().ok_or_else(|| {
            format!(
                "hr.dat: unexpected EOF reading degeneracies (got {} of {nrpts})",
                degeneracies.len()
            )
        })?;
        for tok in line.split_whitespace() {
            let g: usize = tok
                .parse()
                .map_err(|e| format!("hr.dat: invalid degeneracy token {tok:?}: {e}"))?;
            if g == 0 {
                return Err("hr.dat: Wigner-Seitz degeneracy g(R) must be >= 1".to_string());
            }
            degeneracies.push(g);
        }
    }
    if degeneracies.len() != nrpts {
        return Err(format!(
            "hr.dat: expected {nrpts} degeneracies, found {} on degeneracy lines",
            degeneracies.len()
        ));
    }

    let n2 = num_wann
        .checked_mul(num_wann)
        .ok_or_else(|| "hr.dat: num_wann^2 overflow".to_string())?;
    let expected_rows = nrpts
        .checked_mul(n2)
        .ok_or_else(|| "hr.dat: nrpts * num_wann^2 overflow".to_string())?;

    let mut r_order: Vec<[i32; 3]> = Vec::with_capacity(nrpts);
    let mut r_index: BTreeMap<[i32; 3], usize> = BTreeMap::new();
    let mut raw_entries: Vec<Vec<Option<(f64, f64)>>> = Vec::with_capacity(nrpts);
    let mut filled_per_r: Vec<usize> = Vec::with_capacity(nrpts);
    let mut current_slot: Option<usize> = None;
    let mut row_count = 0usize;

    for (line_idx, line) in lines.enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() != 7 {
            return Err(format!(
                "hr.dat: malformed hopping row {} (expected 7 columns, found {}): {trimmed:?}",
                line_idx + 1,
                cols.len()
            ));
        }
        let r = [
            cols[0]
                .parse::<i32>()
                .map_err(|e| format!("hr.dat: invalid R0 on row {}: {e}", line_idx + 1))?,
            cols[1]
                .parse::<i32>()
                .map_err(|e| format!("hr.dat: invalid R1 on row {}: {e}", line_idx + 1))?,
            cols[2]
                .parse::<i32>()
                .map_err(|e| format!("hr.dat: invalid R2 on row {}: {e}", line_idx + 1))?,
        ];
        let m: usize = cols[3]
            .parse()
            .map_err(|e| format!("hr.dat: invalid orbital m on row {}: {e}", line_idx + 1))?;
        let n: usize = cols[4]
            .parse()
            .map_err(|e| format!("hr.dat: invalid orbital n on row {}: {e}", line_idx + 1))?;
        if !(1..=num_wann).contains(&m) || !(1..=num_wann).contains(&n) {
            return Err(format!(
                "hr.dat: orbital indices ({m}, {n}) out of 1..={num_wann} on row {}",
                line_idx + 1
            ));
        }
        let re_ev: f64 = cols[5]
            .parse()
            .map_err(|e| format!("hr.dat: invalid Re(H) on row {}: {e}", line_idx + 1))?;
        let im_ev: f64 = cols[6]
            .parse()
            .map_err(|e| format!("hr.dat: invalid Im(H) on row {}: {e}", line_idx + 1))?;
        if !re_ev.is_finite() || !im_ev.is_finite() {
            return Err(format!(
                "hr.dat: non-finite hopping on row {}",
                line_idx + 1
            ));
        }
        let re_ha = to_hartree(re_ev, EnergyUnit::ElectronVolt);
        let im_ha = to_hartree(im_ev, EnergyUnit::ElectronVolt);

        let slot = match r_index.get(&r) {
            Some(&idx) => {
                if current_slot != Some(idx) {
                    return Err(format!(
                        "hr.dat: non-contiguous rows for R={r:?} on row {} (cannot safely bind degeneracies)",
                        line_idx + 1
                    ));
                }
                idx
            }
            None => {
                if let Some(prev) = current_slot
                    && filled_per_r[prev] != n2
                {
                    return Err(format!(
                        "hr.dat: R={:?} ended with {} of {n2} entries before R={r:?} started on row {}",
                        r_order[prev],
                        filled_per_r[prev],
                        line_idx + 1
                    ));
                }
                let idx = r_order.len();
                if idx >= nrpts {
                    return Err(format!(
                        "hr.dat: found more than nrpts ({nrpts}) distinct lattice vectors (extra R={r:?})"
                    ));
                }
                r_order.push(r);
                r_index.insert(r, idx);
                raw_entries.push(vec![None; n2]);
                filled_per_r.push(0);
                current_slot = Some(idx);
                idx
            }
        };
        let flat = (n - 1) * num_wann + (m - 1);
        if raw_entries[slot][flat].is_some() {
            return Err(format!(
                "hr.dat: duplicate matrix entry for R={r:?}, m={m}, n={n}"
            ));
        }
        raw_entries[slot][flat] = Some((re_ha, im_ha));
        filled_per_r[slot] += 1;
        row_count += 1;
    }

    if row_count != expected_rows || r_order.len() != nrpts {
        return Err(format!(
            "hr.dat: incomplete file (got {row_count} rows and {} R vectors; expected {expected_rows} rows and {nrpts} R vectors)",
            r_order.len()
        ));
    }

    let mut blocks = Vec::with_capacity(nrpts);
    for (idx, (&r, &g)) in r_order.iter().zip(&degeneracies).enumerate() {
        let mut col_major = Vec::with_capacity(n2);
        for (flat, cell) in raw_entries[idx].iter().enumerate() {
            let Some(val) = cell else {
                let m = (flat % num_wann) + 1;
                let n = (flat / num_wann) + 1;
                return Err(format!("hr.dat: missing entry for R={r:?}, m={m}, n={n}"));
            };
            col_major.push(*val);
        }
        let blk =
            HoppingBlock::from_col_major(r, g, num_wann, &col_major).map_err(|e| e.to_string())?;
        blocks.push(blk);
    }

    let hamiltonian = RealSpaceHamiltonian::new(num_wann, blocks, "Ha");
    hamiltonian
        .validate(hermiticity_tol)
        .map_err(|e| format!("hr.dat validation failed: {e}"))?;
    Ok(ParsedHrDat {
        header,
        hamiltonian,
    })
}

/// Read and parse a Wannier90 `*_hr.dat` file from disk.
pub fn read_hr_dat_file(path: &Path, hermiticity_tol: f64) -> Result<ParsedHrDat, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    parse_hr_dat(&text, hermiticity_tol)
}

/// Format a `dft_negf::principal_layer::RealSpaceHamiltonian` in Wannier90's
/// public `seedname_hr.dat` layout (energies converted to eV via `dft_units`,
/// 15 Wigner-Seitz degeneracies per line, 8-decimal eV hopping entries matching
/// `baandi subspace`, preserving raw `H(R)` without dividing by `g(R)`).
pub fn format_hr_dat(hr: &RealSpaceHamiltonian, header: &str) -> Result<String, String> {
    if hr.num_wann == 0 || hr.blocks.is_empty() {
        return Err(
            "format_hr_dat: Hamiltonian must have num_wann > 0 and at least one block".into(),
        );
    }
    let convert_to_ev = |v: f64| -> Result<f64, String> {
        match hr.energy_unit.as_str() {
            "Ha" | "Hartree" => Ok(from_hartree(v, EnergyUnit::ElectronVolt)),
            "eV" => Ok(v),
            other => Err(format!(
                "hr.dat requires energies in Ha or eV for unit conversion; found {other:?}"
            )),
        }
    };
    let clean_header = header.replace(['\r', '\n'], " ");
    let n = hr.num_wann;
    let nrpts = hr.blocks.len();
    let mut out = String::new();
    writeln!(out, "{clean_header}").unwrap();
    writeln!(out, "{n:>12}").unwrap();
    writeln!(out, "{nrpts:>12}").unwrap();
    for (idx, blk) in hr.blocks.iter().enumerate() {
        write!(out, "{:>5}", blk.degeneracy).unwrap();
        if (idx + 1) % 15 == 0 || idx + 1 == nrpts {
            out.push('\n');
        }
    }
    for blk in &hr.blocks {
        if blk.matrix.nrows() != n || blk.matrix.ncols() != n {
            return Err(format!(
                "format_hr_dat: block R={:?} has shape ({}, {}), expected ({n}, {n})",
                blk.r,
                blk.matrix.nrows(),
                blk.matrix.ncols()
            ));
        }
        for j in 0..n {
            for i in 0..n {
                let z = blk.matrix[(i, j)];
                let re_ev = convert_to_ev(z.re)?;
                let im_ev = convert_to_ev(z.im)?;
                writeln!(
                    out,
                    "{:>5}{:>5}{:>5}{:>5}{:>5}{:>16.8}{:>16.8}",
                    blk.r[0],
                    blk.r[1],
                    blk.r[2],
                    i + 1,
                    j + 1,
                    re_ev,
                    im_ev
                )
                .unwrap();
            }
        }
    }
    Ok(out)
}

/// Format a real-valued principal-layer lead `(H00, H01)` in Wannier90's public
/// `seedname_htB.dat` (`tran_read_ht = .true.`, `transport_mode = bulk`) layout
/// in eV (6 real values per line, Fortran column-major `i` fastest then `j`).
///
/// Fails closed if either `H00` or `H01` contains imaginary parts exceeding
/// `imag_tol` (in the lead's input unit), because Wannier90's `seedname_htB.dat`
/// format only carries real-valued matrices and must never silently drop complex
/// phases (AGENTS.md output formats policy).
pub fn format_htb_dat(lead: &PrincipalLayerLead, imag_tol: f64) -> Result<String, String> {
    if !imag_tol.is_finite() || imag_tol < 0.0 {
        return Err(format!("invalid imag_tol: {imag_tol}"));
    }
    let dim = lead.layer_dim();
    let convert_to_ev = |v: f64| -> Result<f64, String> {
        match lead.energy_unit.as_str() {
            "Ha" | "Hartree" => Ok(from_hartree(v, EnergyUnit::ElectronVolt)),
            "eV" => Ok(v),
            other => Err(format!(
                "htB.dat requires energies in Ha or eV for unit conversion; found {other:?}"
            )),
        }
    };

    let mut max_im = 0.0_f64;
    let mut h00_ev = Vec::with_capacity(dim * dim);
    let mut h01_ev = Vec::with_capacity(dim * dim);
    for j in 0..dim {
        for i in 0..dim {
            let (re0, im0) = lead.h00_entry(i, j);
            let (re1, im1) = lead.h01_entry(i, j);
            max_im = max_im.max(im0.abs()).max(im1.abs());
            h00_ev.push(convert_to_ev(re0)?);
            h01_ev.push(convert_to_ev(re1)?);
        }
    }
    if max_im > imag_tol {
        return Err(format!(
            "cannot write Wannier90 htB.dat: principal-layer blocks have non-real imaginary part {max_im:.3e} > {imag_tol:.3e} (htB.dat carries real matrices only)"
        ));
    }

    let mut out = String::new();
    writeln!(
        out,
        "written by BAANDI negf-bulk; real principal-layer H00/H01 in eV (column-major); axis=a{}, k_perp=[{:.6},{:.6}], n_pl={}, num_wann={}",
        lead.axis.index(),
        lead.k_perp[0],
        lead.k_perp[1],
        lead.n_pl,
        lead.num_wann
    )
    .unwrap();
    write_htb_block(&mut out, dim, &h00_ev);
    write_htb_block(&mut out, dim, &h01_ev);
    Ok(out)
}

fn write_htb_block(out: &mut String, dim: usize, col_major_ev: &[f64]) {
    writeln!(out, "{dim:>12}").unwrap();
    for (idx, &val) in col_major_ev.iter().enumerate() {
        write!(out, "{val:>20.12}").unwrap();
        if (idx + 1) % 6 == 0 || idx + 1 == col_major_ev.len() {
            out.push('\n');
        }
    }
}

/// Parsed Wannier90 `seedname_htB.dat` payload (dimension, column-major `H00` and `H01` in eV).
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedHtbDat {
    pub header: String,
    pub dim: usize,
    pub h00_col_major_ev: Vec<f64>,
    pub h01_col_major_ev: Vec<f64>,
}

/// Independent parser of Wannier90 `seedname_htB.dat` (public format specification).
pub fn parse_htb_dat(text: &str) -> Result<ParsedHtbDat, String> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| "htB.dat: missing header line".to_string())?
        .trim()
        .to_string();
    let tokens: Vec<&str> = lines.flat_map(str::split_whitespace).collect();
    if tokens.is_empty() {
        return Err("htB.dat: missing matrix dimension".to_string());
    }
    let dim0: usize = tokens[0]
        .parse()
        .map_err(|e| format!("htB.dat: invalid H00 dimension: {e}"))?;
    if dim0 == 0 {
        return Err("htB.dat: dimension must be positive".to_string());
    }
    let n2 = dim0
        .checked_mul(dim0)
        .ok_or_else(|| "htB.dat: dim^2 overflow".to_string())?;
    let expected_tokens = 2 + 2 * n2;
    if tokens.len() != expected_tokens {
        return Err(format!(
            "htB.dat: expected {expected_tokens} numeric tokens for dim={dim0}, found {}",
            tokens.len()
        ));
    }
    let mut h00 = Vec::with_capacity(n2);
    for &tok in &tokens[1..1 + n2] {
        let v: f64 = tok
            .parse()
            .map_err(|e| format!("htB.dat: invalid H00 float {tok:?}: {e}"))?;
        if !v.is_finite() {
            return Err("htB.dat: non-finite H00 entry".to_string());
        }
        h00.push(v);
    }
    let dim1: usize = tokens[1 + n2]
        .parse()
        .map_err(|e| format!("htB.dat: invalid H01 dimension: {e}"))?;
    if dim1 != dim0 {
        return Err(format!(
            "htB.dat: H01 dimension ({dim1}) does not match H00 dimension ({dim0})"
        ));
    }
    let mut h01 = Vec::with_capacity(n2);
    for &tok in &tokens[2 + n2..] {
        let v: f64 = tok
            .parse()
            .map_err(|e| format!("htB.dat: invalid H01 float {tok:?}: {e}"))?;
        if !v.is_finite() {
            return Err("htB.dat: non-finite H01 entry".to_string());
        }
        h01.push(v);
    }
    Ok(ParsedHtbDat {
        header,
        dim: dim0,
        h00_col_major_ev: h00,
        h01_col_major_ev: h01,
    })
}

/// CLI arguments for `baandi negf-bulk` (P2a zero-bias bulk transmission from `*_hr.dat`).
#[derive(Args, Clone, Debug)]
pub struct NegfBulkArgs {
    /// Input Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    pub hr_file: PathBuf,
    /// Output directory for `negf_bulk.json`, `negf_bulk_transmission.csv`, and optional `*_htB.dat`.
    #[arg(long)]
    pub output_dir: PathBuf,
    /// Primitive lattice transport axis index: 0 (a_0), 1 (a_1), or 2 (a_2).
    #[arg(long, default_value_t = 2)]
    pub axis: usize,
    /// Uniform Gamma-centered transverse k_perp mesh formatted as `N0xN1` (e.g. `1x1`, `4x4`).
    #[arg(long, default_value = "1x1")]
    pub k_perp: String,
    /// Comma-separated energy list in Hartree (mutually exclusive with `--e-min`/`--e-max`).
    #[arg(long, allow_hyphen_values = true)]
    pub energies: Option<String>,
    /// Minimum energy in Hartree for a uniform energy grid (default `-0.1`).
    #[arg(long, allow_hyphen_values = true, default_value_t = -0.1)]
    pub e_min: f64,
    /// Maximum energy in Hartree for a uniform energy grid (default `+0.1`).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.1)]
    pub e_max: f64,
    /// Number of uniform grid points when `--energies` is not supplied (default `5`).
    #[arg(long, default_value_t = 5)]
    pub e_points: usize,
    /// Retarded energy broadening eta in Hartree (default `1e-9`).
    #[arg(long, default_value_t = 1e-9)]
    pub eta: f64,
    /// Relative Hermiticity validation tolerance for H(R) == H(-R)^H (default `1e-12`).
    #[arg(long, default_value_t = DEFAULT_HERMITICITY_TOL)]
    pub hermiticity_tol: f64,
    /// Opt-in principal-layer truncation cell cap (must be paired with `--max-dropped-norm`).
    #[arg(long, requires = "max_dropped_norm")]
    pub max_layer_cells: Option<usize>,
    /// Opt-in maximum allowed dropped hopping norm in Ha (must be paired with `--max-layer-cells`).
    #[arg(long, requires = "max_layer_cells")]
    pub max_dropped_norm: Option<f64>,
    /// Optional seedname to write `<seedname>_htB.dat` at k_perp = [0, 0] (real blocks only).
    #[arg(long)]
    pub write_htb: Option<String>,
}

fn parse_k_perp_mesh(spec: &str) -> Result<([usize; 2], TransverseMesh), String> {
    let parts: Vec<&str> = spec.split(['x', 'X']).collect();
    if parts.len() != 2 {
        return Err(format!(
            "invalid --k-perp {spec:?}: expected N0xN1 (e.g. 4x4)"
        ));
    }
    let n0: usize = parts[0]
        .trim()
        .parse()
        .map_err(|e| format!("invalid --k-perp N0 in {spec:?}: {e}"))?;
    let n1: usize = parts[1]
        .trim()
        .parse()
        .map_err(|e| format!("invalid --k-perp N1 in {spec:?}: {e}"))?;
    let mesh = TransverseMesh::uniform([n0, n1], [0.0, 0.0]).map_err(|e| e.to_string())?;
    Ok(([n0, n1], mesh))
}

fn parse_energy_grid(args: &NegfBulkArgs) -> Result<Vec<f64>, String> {
    if let Some(list) = &args.energies {
        let mut out = Vec::new();
        for tok in list.split(',') {
            let trimmed = tok.trim();
            if trimmed.is_empty() {
                continue;
            }
            let e: f64 = trimmed
                .parse()
                .map_err(|err| format!("invalid energy {trimmed:?} in --energies: {err}"))?;
            if !e.is_finite() {
                return Err(format!("non-finite energy {trimmed:?}"));
            }
            out.push(e);
        }
        if out.is_empty() {
            return Err("--energies must contain at least one value".to_string());
        }
        return Ok(out);
    }
    if !args.e_min.is_finite() || !args.e_max.is_finite() || args.e_points == 0 {
        return Err("invalid uniform energy grid parameters".to_string());
    }
    if args.e_points == 1 {
        return Ok(vec![args.e_min]);
    }
    if args.e_max < args.e_min {
        return Err(format!(
            "--e-max ({}) must be >= --e-min ({})",
            args.e_max, args.e_min
        ));
    }
    let step = (args.e_max - args.e_min) / ((args.e_points - 1) as f64);
    Ok((0..args.e_points)
        .map(|i| args.e_min + (i as f64) * step)
        .collect())
}

/// Execute `baandi negf-bulk`, writing `negf_bulk.json`, `negf_bulk_transmission.csv`,
/// and optional `<seedname>_htB.dat`.
pub fn execute_bulk(args: &NegfBulkArgs) -> Result<(), String> {
    let axis = TransportAxis::from_index(args.axis).map_err(|e| e.to_string())?;
    let (k_dims, k_mesh) = parse_k_perp_mesh(&args.k_perp)?;
    let energies = parse_energy_grid(args)?;
    let policy = match (args.max_layer_cells, args.max_dropped_norm) {
        (Some(max_layer_cells), Some(max_dropped_norm)) => PackingPolicy::Truncated {
            max_layer_cells,
            max_dropped_norm,
        },
        (None, None) => PackingPolicy::default(),
        _ => {
            return Err(
                "--max-layer-cells and --max-dropped-norm must be supplied together".to_string(),
            );
        }
    };

    let parsed = read_hr_dat_file(&args.hr_file, args.hermiticity_tol)?;
    let solver_settings = SolverSettings {
        eta: args.eta,
        hermiticity_tol: args.hermiticity_tol,
        ..SolverSettings::default()
    };

    let result = bulk_transmission(
        &parsed.hamiltonian,
        axis,
        &k_mesh,
        &energies,
        policy,
        &solver_settings,
    )
    .map_err(|e| format!("negf-bulk solve failed: {e}"))?;

    // Independent folded-band parity check at representative k_t points for k_perp[0].
    let pl_gamma = build_principal_layer(
        &parsed.hamiltonian,
        axis,
        [0.0, 0.0],
        policy,
        args.hermiticity_tol,
    )
    .map_err(|e| e.to_string())?;
    let mut max_band_parity_ha = 0.0_f64;
    if pl_gamma.truncation.dropped_shells == 0 {
        for &kt in &[0.0, 0.13, 0.25, 0.37, 0.50] {
            let err =
                folded_band_parity_error(&parsed.hamiltonian, &pl_gamma, kt, args.hermiticity_tol)
                    .map_err(|e| e.to_string())?;
            max_band_parity_ha = max_band_parity_ha.max(err);
        }
    }

    fs::create_dir_all(&args.output_dir).map_err(|e| {
        format!(
            "failed to create output directory {}: {e}",
            args.output_dir.display()
        )
    })?;

    let mut htb_filename: Option<String> = None;
    if let Some(seed) = &args.write_htb {
        if seed.is_empty() || seed.contains('/') || seed.contains('\\') {
            return Err(format!("invalid --write-htb seedname {seed:?}"));
        }
        let htb_text = format_htb_dat(&pl_gamma, 1e-10)?;
        let fname = format!("{seed}_htB.dat");
        fs::write(args.output_dir.join(&fname), htb_text)
            .map_err(|e| format!("failed to write {fname}: {e}"))?;
        htb_filename = Some(fname);
    }

    // Write CSV.
    let mut csv = String::from(
        "# baandi negf-bulk (P2a, ADR 0072); energies in Ha and eV; dimensionless transmission T(E)\nenergy_ha,energy_ev,transmission,transmission_reverse,max_reverse_diff,max_transmission_imag,max_ward_relative_error,min_eig_gamma,max_im_trace_surface,mean_open_channels,unresolved_k_count\n",
    );
    let mut points_json = Vec::with_capacity(result.points.len());
    for p in &result.points {
        let e_ev = from_hartree(p.energy, EnergyUnit::ElectronVolt);
        let ch_str = p
            .mean_open_channels
            .map(|c| format!("{c:.8}"))
            .unwrap_or_else(|| "unresolved".to_string());
        writeln!(
            csv,
            "{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{},{}",
            p.energy,
            e_ev,
            p.transmission,
            p.transmission_reverse,
            p.max_reverse_diff,
            p.max_transmission_imag,
            p.max_ward_relative_error,
            p.min_eig_gamma,
            p.max_im_trace_surface,
            ch_str,
            p.unresolved_k_count
        )
        .unwrap();
        points_json.push(json!({
            "energy_ha": p.energy,
            "energy_ev": e_ev,
            "transmission": p.transmission,
            "transmission_reverse": p.transmission_reverse,
            "max_reverse_diff": p.max_reverse_diff,
            "max_transmission_imag": p.max_transmission_imag,
            "max_ward_relative_error": p.max_ward_relative_error,
            "min_eig_gamma": p.min_eig_gamma,
            "max_im_trace_surface": p.max_im_trace_surface,
            "mean_open_channels": p.mean_open_channels,
            "unresolved_k_count": p.unresolved_k_count,
        }));
    }
    fs::write(args.output_dir.join("negf_bulk_transmission.csv"), csv)
        .map_err(|e| format!("failed to write negf_bulk_transmission.csv: {e}"))?;

    let report = json!({
        "kind": "baandi_negf_bulk_p2a",
        "source_hr_file": args.hr_file.display().to_string(),
        "source_header": parsed.header,
        "energy_unit": result.energy_unit,
        "axis": result.axis.index(),
        "num_wann": result.num_wann,
        "n_pl": result.n_pl,
        "layer_dim": result.n_pl * result.num_wann,
        "max_r_transport": result.max_r_transport,
        "k_perp_dims": k_dims,
        "k_perp_count": result.k_mesh.len(),
        "eta_ha": args.eta,
        "hermiticity_tol": args.hermiticity_tol,
        "truncation": {
            "exact": pl_gamma.truncation.dropped_shells == 0,
            "max_dropped_frobenius_ha": result.max_dropped_frobenius,
            "max_dropped_spectral_sum_ha": result.max_dropped_spectral_sum,
            "note": "Dropped hopping norms bound Bloch band error (Weyl), NOT transmission error."
        },
        "max_folded_band_parity_ha": max_band_parity_ha,
        "htb_file": htb_filename,
        "points": points_json,
    });
    let json_text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize negf_bulk.json: {e}"))?
        + "\n";
    fs::write(args.output_dir.join("negf_bulk.json"), json_text)
        .map_err(|e| format!("failed to write negf_bulk.json: {e}"))?;

    println!(
        "negf-bulk complete: num_wann={}, n_pl={}, axis=a{}, k_perp={}x{}, {} energies, max_folded_band_parity={:.3e} Ha -> {}",
        result.num_wann,
        result.n_pl,
        result.axis.index(),
        k_dims[0],
        k_dims[1],
        result.points.len(),
        max_band_parity_ha,
        args.output_dir.display()
    );
    Ok(())
}

/// CLI selector for P2b supercell inter-cell wrap-around policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum WrapPolicyArg {
    /// Reject all non-zero `R_t^{sc} != 0` hoppings above `tol_wrap` (open/isolated supercell).
    ZeroAll,
    /// Permit only the single nearest-image periodic boundary seam between outer PLs.
    CutPeriodic,
}

/// CLI selector for P2b interface tolerance preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum TolerancePresetArg {
    /// Strict `1e-10` tight-binding preset (`InterfaceTolerances::exact()`).
    Exact,
    /// Physical `1e-3` / `1e-4` projected-subspace preset (`InterfaceTolerances::dft_default()`).
    Dft,
}

/// CLI selector for P2b input energy reference frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum EnergyFrameArg {
    /// Energies are in the device supercell's own frame.
    Device,
    /// Energies are in the unshifted bulk left-lead frame (shifted internally by `+Delta E_L`).
    LeftLead,
}

/// CLI arguments for `baandi negf-device` (P2b two-terminal supercell junction transmission).
#[derive(Args, Clone, Debug)]
pub struct NegfDeviceArgs {
    /// Left bulk lead Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    pub left_hr: PathBuf,
    /// Right bulk lead Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    pub right_hr: PathBuf,
    /// Device supercell Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    pub device_hr: PathBuf,
    /// Output directory for `negf_device.json` and `negf_device_transmission.csv`.
    #[arg(long)]
    pub output_dir: PathBuf,
    /// Primitive lattice transport axis index: 0 (a_0), 1 (a_1), or 2 (a_2).
    #[arg(long, default_value_t = 2)]
    pub axis: usize,
    /// Uniform Gamma-centered transverse k_perp mesh formatted as `N0xN1` (e.g. `1x1`, `4x4`).
    #[arg(long, default_value = "1x1")]
    pub k_perp: String,
    /// Comma-separated energy list in Hartree (mutually exclusive with `--e-min`/`--e-max`).
    #[arg(long, allow_hyphen_values = true)]
    pub energies: Option<String>,
    /// Minimum energy in Hartree for a uniform energy grid (default `-0.1`).
    #[arg(long, allow_hyphen_values = true, default_value_t = -0.1)]
    pub e_min: f64,
    /// Maximum energy in Hartree for a uniform energy grid (default `+0.1`).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.1)]
    pub e_max: f64,
    /// Number of uniform grid points when `--energies` is not supplied (default `5`).
    #[arg(long, default_value_t = 5)]
    pub e_points: usize,
    /// Retarded energy broadening eta in Hartree (default `1e-9`).
    #[arg(long, default_value_t = 1e-9)]
    pub eta: f64,
    /// Inter-supercell wrap-around policy (`zero-all` or `cut-periodic`).
    #[arg(long, value_enum, default_value_t = WrapPolicyArg::ZeroAll)]
    pub wrap_policy: WrapPolicyArg,
    /// Energy reference frame for the energy grid (`device` or `left-lead`).
    #[arg(long, value_enum, default_value_t = EnergyFrameArg::Device)]
    pub energy_frame: EnergyFrameArg,
    /// Interface tolerance preset (`dft` or `exact`; individual `--tol-*` flags override).
    #[arg(long, value_enum, default_value_t = TolerancePresetArg::Dft)]
    pub preset: TolerancePresetArg,
    /// Override `tol_h00` relative outer-buffer on-site mismatch tolerance.
    #[arg(long)]
    pub tol_h00: Option<f64>,
    /// Override `tol_h01` relative outer-buffer interlayer hopping mismatch tolerance.
    #[arg(long)]
    pub tol_h01: Option<f64>,
    /// Override `tol_range` relative outer-buffer locality tolerance.
    #[arg(long)]
    pub tol_range: Option<f64>,
    /// Override `tol_wrap` relative inter-supercell wrap-around tolerance.
    #[arg(long)]
    pub tol_wrap: Option<f64>,
    /// Override relative Hermiticity validation tolerance for H(R) == H(-R)^H.
    #[arg(long)]
    pub hermiticity_tol: Option<f64>,
    /// Optional fail-closed guard requiring `|Delta E_L - Delta E_R| <= tol` in Ha (AutoScalar mode).
    #[arg(long, conflicts_with_all = ["delta_e_left", "delta_e_right"])]
    pub require_symmetric_shift: Option<f64>,
    /// Optional fixed left-lead scalar alignment shift in Ha (must be paired with `--delta-e-right`).
    #[arg(long, allow_hyphen_values = true, requires = "delta_e_right")]
    pub delta_e_left: Option<f64>,
    /// Optional fixed right-lead scalar alignment shift in Ha (must be paired with `--delta-e-left`).
    #[arg(long, allow_hyphen_values = true, requires = "delta_e_left")]
    pub delta_e_right: Option<f64>,
    /// Optional explicit 0-based orbital index list for `left_outer_pl` (comma-separated).
    #[arg(long, requires_all = ["left_inner", "right_inner", "right_outer"])]
    pub left_outer: Option<String>,
    /// Optional explicit 0-based orbital index list for `left_inner_pl` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "right_inner", "right_outer"])]
    pub left_inner: Option<String>,
    /// Optional explicit 0-based orbital index list for `central_region` (comma-separated; empty allowed).
    #[arg(long, requires_all = ["left_outer", "left_inner", "right_inner", "right_outer"])]
    pub central: Option<String>,
    /// Optional explicit 0-based orbital index list for `right_inner_pl` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "left_inner", "right_outer"])]
    pub right_inner: Option<String>,
    /// Optional explicit 0-based orbital index list for `right_outer_pl` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "left_inner", "right_inner"])]
    pub right_outer: Option<String>,
    /// Opt-in principal-layer truncation cell cap (must be paired with `--max-dropped-norm`).
    #[arg(long, requires = "max_dropped_norm")]
    pub max_layer_cells: Option<usize>,
    /// Opt-in maximum allowed dropped hopping norm in Ha (must be paired with `--max-layer-cells`).
    #[arg(long, requires = "max_layer_cells")]
    pub max_dropped_norm: Option<f64>,
}

fn parse_energy_grid_values(
    energies_opt: Option<&str>,
    e_min: f64,
    e_max: f64,
    e_points: usize,
) -> Result<Vec<f64>, String> {
    if let Some(list) = energies_opt {
        let mut out = Vec::new();
        for tok in list.split(',') {
            let trimmed = tok.trim();
            if trimmed.is_empty() {
                continue;
            }
            let e: f64 = trimmed
                .parse()
                .map_err(|err| format!("invalid energy {trimmed:?} in --energies: {err}"))?;
            if !e.is_finite() {
                return Err(format!("non-finite energy {trimmed:?}"));
            }
            out.push(e);
        }
        if out.is_empty() {
            return Err("--energies must contain at least one value".to_string());
        }
        return Ok(out);
    }
    if !e_min.is_finite() || !e_max.is_finite() || e_points == 0 {
        return Err("invalid uniform energy grid parameters".to_string());
    }
    if e_points == 1 {
        return Ok(vec![e_min]);
    }
    if e_max < e_min {
        return Err(format!("--e-max ({e_max}) must be >= --e-min ({e_min})"));
    }
    let step = (e_max - e_min) / ((e_points - 1) as f64);
    Ok((0..e_points).map(|i| e_min + (i as f64) * step).collect())
}

fn parse_index_list(label: &str, raw: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let idx: usize = trimmed
            .parse()
            .map_err(|e| format!("invalid orbital index {trimmed:?} in --{label}: {e}"))?;
        out.push(idx);
    }
    Ok(out)
}

/// Execute `baandi negf-device`, writing `negf_device.json` and `negf_device_transmission.csv`.
pub fn execute_device(args: &NegfDeviceArgs) -> Result<(), String> {
    let axis = TransportAxis::from_index(args.axis).map_err(|e| e.to_string())?;
    let (k_dims, k_mesh) = parse_k_perp_mesh(&args.k_perp)?;
    let energies = parse_energy_grid_values(
        args.energies.as_deref(),
        args.e_min,
        args.e_max,
        args.e_points,
    )?;
    let packing = match (args.max_layer_cells, args.max_dropped_norm) {
        (Some(max_layer_cells), Some(max_dropped_norm)) => PackingPolicy::Truncated {
            max_layer_cells,
            max_dropped_norm,
        },
        (None, None) => PackingPolicy::default(),
        _ => {
            return Err(
                "--max-layer-cells and --max-dropped-norm must be supplied together".to_string(),
            );
        }
    };

    let mut tolerances = match args.preset {
        TolerancePresetArg::Exact => InterfaceTolerances::exact(),
        TolerancePresetArg::Dft => InterfaceTolerances::dft_default(),
    };
    if let Some(v) = args.tol_h00 {
        tolerances.tol_h00 = v;
    }
    if let Some(v) = args.tol_h01 {
        tolerances.tol_h01 = v;
    }
    if let Some(v) = args.tol_range {
        tolerances.tol_range = v;
    }
    if let Some(v) = args.tol_wrap {
        tolerances.tol_wrap = v;
    }
    if let Some(v) = args.hermiticity_tol {
        tolerances.hermiticity_tol = v;
    }
    tolerances.validate().map_err(|e| e.to_string())?;

    let left_parsed = read_hr_dat_file(&args.left_hr, tolerances.hermiticity_tol)
        .map_err(|e| format!("left lead {}: {e}", args.left_hr.display()))?;
    let right_parsed = read_hr_dat_file(&args.right_hr, tolerances.hermiticity_tol)
        .map_err(|e| format!("right lead {}: {e}", args.right_hr.display()))?;
    let device_parsed = read_hr_dat_file(&args.device_hr, tolerances.hermiticity_tol)
        .map_err(|e| format!("device supercell {}: {e}", args.device_hr.display()))?;

    let mapping = match (
        &args.left_outer,
        &args.left_inner,
        &args.right_inner,
        &args.right_outer,
    ) {
        (Some(lo), Some(li), Some(ri), Some(ro)) => DeviceMapping {
            left_outer_pl: parse_index_list("left-outer", lo)?,
            left_inner_pl: parse_index_list("left-inner", li)?,
            central_region: match &args.central {
                Some(c) => parse_index_list("central", c)?,
                None => Vec::new(),
            },
            right_inner_pl: parse_index_list("right-inner", ri)?,
            right_outer_pl: parse_index_list("right-outer", ro)?,
        },
        (None, None, None, None) => {
            let pl_l = build_principal_layer(
                &left_parsed.hamiltonian,
                axis,
                [0.0, 0.0],
                packing,
                tolerances.hermiticity_tol,
            )
            .map_err(|e| format!("left lead principal-layer build failed: {e}"))?;
            let pl_r = build_principal_layer(
                &right_parsed.hamiltonian,
                axis,
                [0.0, 0.0],
                packing,
                tolerances.hermiticity_tol,
            )
            .map_err(|e| format!("right lead principal-layer build failed: {e}"))?;
            DeviceMapping::contiguous(
                pl_l.layer_dim(),
                pl_r.layer_dim(),
                device_parsed.hamiltonian.num_wann,
            )
            .map_err(|e| format!("default contiguous DeviceMapping failed: {e}"))?
        }
        _ => {
            return Err(
                "explicit mapping requires all four of --left-outer, --left-inner, --right-inner, --right-outer"
                    .to_string(),
            );
        }
    };

    let alignment = match (args.delta_e_left, args.delta_e_right) {
        (Some(delta_e_left), Some(delta_e_right)) => AlignmentMode::FixedScalar {
            delta_e_left,
            delta_e_right,
        },
        (None, None) => AlignmentMode::AutoScalar {
            require_symmetric_shift: args.require_symmetric_shift,
        },
        _ => {
            return Err("--delta-e-left and --delta-e-right must be supplied together".to_string());
        }
    };

    let wrap_policy = match args.wrap_policy {
        WrapPolicyArg::ZeroAll => WrapAroundPolicy::ZeroAllInterSupercell,
        WrapPolicyArg::CutPeriodic => WrapAroundPolicy::CutPeriodicBoundary,
    };
    let energy_frame = match args.energy_frame {
        EnergyFrameArg::Device => EnergyFrame::DeviceSupercell,
        EnergyFrameArg::LeftLead => EnergyFrame::LeftLead,
    };

    let spec = DeviceJunctionSpec {
        left_lead: &left_parsed.hamiltonian,
        right_lead: &right_parsed.hamiltonian,
        device_supercell: &device_parsed.hamiltonian,
        axis,
        mapping,
        wrap_policy,
        left_packing: packing,
        right_packing: packing,
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment,
        tolerances,
        energy_frame,
    };
    let solver_settings = SolverSettings {
        eta: args.eta,
        hermiticity_tol: tolerances.hermiticity_tol,
        ..SolverSettings::default()
    };

    let result = device_transmission(&spec, &k_mesh, &energies, &solver_settings)
        .map_err(|e| format!("negf-device solve failed: {e}"))?;

    fs::create_dir_all(&args.output_dir).map_err(|e| {
        format!(
            "failed to create output directory {}: {e}",
            args.output_dir.display()
        )
    })?;

    let mut csv = String::from(
        "# baandi negf-device (P2b, ADR 0072); energies in Ha and eV; dimensionless transmission T(E)\nenergy_ha,energy_ev,transmission,transmission_reverse,max_reverse_diff,max_transmission_imag,max_ward_relative_error,min_eig_gamma,max_im_trace_surface\n",
    );
    let mut points_json = Vec::with_capacity(result.points.len());
    for p in &result.points {
        let e_ev = from_hartree(p.energy, EnergyUnit::ElectronVolt);
        writeln!(
            csv,
            "{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            p.energy,
            e_ev,
            p.transmission,
            p.transmission_reverse,
            p.max_reverse_diff,
            p.max_transmission_imag,
            p.max_ward_relative_error,
            p.min_eig_gamma,
            p.max_im_trace_surface,
        )
        .unwrap();
        points_json.push(json!({
            "energy_ha": p.energy,
            "energy_ev": e_ev,
            "transmission": p.transmission,
            "transmission_reverse": p.transmission_reverse,
            "max_reverse_diff": p.max_reverse_diff,
            "max_transmission_imag": p.max_transmission_imag,
            "max_ward_relative_error": p.max_ward_relative_error,
            "min_eig_gamma": p.min_eig_gamma,
            "max_im_trace_surface": p.max_im_trace_surface,
        }));
    }
    fs::write(args.output_dir.join("negf_device_transmission.csv"), csv)
        .map_err(|e| format!("failed to write negf_device_transmission.csv: {e}"))?;

    let rpt = result.alignment_report;
    let wrap_str = match wrap_policy {
        WrapAroundPolicy::ZeroAllInterSupercell => "zero-all",
        WrapAroundPolicy::CutPeriodicBoundary => "cut-periodic",
    };
    let frame_str = match energy_frame {
        EnergyFrame::DeviceSupercell => "device",
        EnergyFrame::LeftLead => "left-lead",
    };
    let report = json!({
        "kind": "baandi_negf_device_p2b",
        "left_hr_file": args.left_hr.display().to_string(),
        "right_hr_file": args.right_hr.display().to_string(),
        "device_hr_file": args.device_hr.display().to_string(),
        "energy_unit": result.energy_unit,
        "energy_frame": frame_str,
        "wrap_policy": wrap_str,
        "axis": result.axis.index(),
        "k_perp_dims": k_dims,
        "k_perp_count": result.k_mesh.len(),
        "eta_ha": args.eta,
        "delta_e_left": rpt.delta_e_left,
        "delta_e_right": rpt.delta_e_right,
        "delta_e_left_ev": from_hartree(rpt.delta_e_left, EnergyUnit::ElectronVolt),
        "delta_e_right_ev": from_hartree(rpt.delta_e_right, EnergyUnit::ElectronVolt),
        "n_pl_left": rpt.n_pl_left,
        "n_pl_right": rpt.n_pl_right,
        "layer_dim_left": rpt.layer_dim_left,
        "layer_dim_right": rpt.layer_dim_right,
        "device_dim": rpt.device_dim,
        "max_delta_h00_left": rpt.max_delta_h00_left,
        "max_delta_h01_left": rpt.max_delta_h01_left,
        "max_delta_h00_right": rpt.max_delta_h00_right,
        "max_delta_h01_right": rpt.max_delta_h01_right,
        "max_delta_range_left": rpt.max_delta_range_left,
        "max_delta_range_right": rpt.max_delta_range_right,
        "max_delta_h00": rpt.max_delta_h00_left.max(rpt.max_delta_h00_right),
        "max_delta_h01": rpt.max_delta_h01_left.max(rpt.max_delta_h01_right),
        "max_delta_range": rpt.max_delta_range_left.max(rpt.max_delta_range_right),
        "max_delta_wrap": rpt.max_delta_wrap,
        "tolerances": {
            "tol_h00": tolerances.tol_h00,
            "tol_h01": tolerances.tol_h01,
            "tol_range": tolerances.tol_range,
            "tol_wrap": tolerances.tol_wrap,
            "hermiticity_tol": tolerances.hermiticity_tol,
            "unitary_tol": tolerances.unitary_tol,
        },
        "truncation": {
            "exact": rpt.exact_packing_left && rpt.exact_packing_right,
            "exact_left": rpt.exact_packing_left,
            "exact_right": rpt.exact_packing_right,
            "max_dropped_frobenius_left_ha": rpt.max_dropped_frobenius_left,
            "max_dropped_spectral_sum_left_ha": rpt.max_dropped_spectral_sum_left,
            "max_dropped_frobenius_right_ha": rpt.max_dropped_frobenius_right,
            "max_dropped_spectral_sum_right_ha": rpt.max_dropped_spectral_sum_right,
            "note": "Dropped hopping norms bound Bloch band error (Weyl), NOT transmission error."
        },
        "points": points_json,
    });
    let json_text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize negf_device.json: {e}"))?
        + "\n";
    fs::write(args.output_dir.join("negf_device.json"), json_text)
        .map_err(|e| format!("failed to write negf_device.json: {e}"))?;

    println!(
        "negf-device complete: N_L={} (n_pl={}), N_R={} (n_pl={}), N_dev={}, delta_e_L={:.6e} Ha, delta_e_R={:.6e} Ha, max_d00={:.3e}, max_d01={:.3e}, max_drange={:.3e}, max_dwrap={:.3e}, {} energies -> {}",
        rpt.layer_dim_left,
        rpt.n_pl_left,
        rpt.layer_dim_right,
        rpt.n_pl_right,
        rpt.device_dim,
        rpt.delta_e_left,
        rpt.delta_e_right,
        rpt.max_delta_h00_left.max(rpt.max_delta_h00_right),
        rpt.max_delta_h01_left.max(rpt.max_delta_h01_right),
        rpt.max_delta_range_left.max(rpt.max_delta_range_right),
        rpt.max_delta_wrap,
        result.points.len(),
        args.output_dir.display()
    );
    Ok(())
}

/// CLI arguments for `baandi negf-iv` (P3 fixed-H finite-bias Landauer–Büttiker I–V).
#[derive(Args, Clone, Debug)]
pub struct NegfIvArgs {
    /// Left bulk lead Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    #[arg(long)]
    pub left_hr: PathBuf,
    /// Right bulk lead Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    #[arg(long)]
    pub right_hr: PathBuf,
    /// Device supercell Wannier90 `*_hr.dat` file (energies in eV; converted to Ha internally).
    #[arg(long)]
    pub device_hr: PathBuf,
    /// Output directory for `negf_iv.json` and `negf_iv.csv`.
    #[arg(long)]
    pub output_dir: PathBuf,
    /// Equilibrium Fermi energy `E_F` in eV (in the selected `--energy-frame`).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
    pub ef_ev: f64,
    /// Comma-separated applied biases `dmu = e V` in eV (mutually exclusive with `--v-min-ev`/`--v-max-ev`).
    #[arg(long, allow_hyphen_values = true)]
    pub bias_ev: Option<String>,
    /// Minimum bias in eV for a uniform bias sweep (default `-0.5`).
    #[arg(long, allow_hyphen_values = true, default_value_t = -0.5)]
    pub v_min_ev: f64,
    /// Maximum bias in eV for a uniform bias sweep (default `+0.5`).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.5)]
    pub v_max_ev: f64,
    /// Number of uniform bias points when `--bias-ev` is not supplied (default `5`).
    #[arg(long, default_value_t = 5)]
    pub v_points: usize,
    /// Symmetric lead temperature in Kelvin (default `300.0`; `0.0` uses exact zero-T step window).
    #[arg(long, allow_hyphen_values = true, default_value_t = 300.0)]
    pub temp_k: f64,
    /// Optional left-lead temperature override in Kelvin (for thermoelectric `T_L != T_R`).
    #[arg(long, allow_hyphen_values = true)]
    pub temp_left_k: Option<f64>,
    /// Optional right-lead temperature override in Kelvin (for thermoelectric `T_L != T_R`).
    #[arg(long, allow_hyphen_values = true)]
    pub temp_right_k: Option<f64>,
    /// Dimensionless bias split `alpha_V in [0, 1]` (default `0.5` symmetric).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.5)]
    pub bias_split: f64,
    /// Spin degeneracy `g_s in {1, 2}` (default `2` for spin-unpolarized).
    #[arg(long, default_value_t = 2)]
    pub spin_degeneracy: u8,
    /// Primitive lattice transport axis index: 0 (a_0), 1 (a_1), or 2 (a_2).
    #[arg(long, default_value_t = 2)]
    pub axis: usize,
    /// Uniform Gamma-centered transverse k_perp mesh formatted as `N0xN1` (e.g. `1x1`, `4x4`).
    #[arg(long, default_value = "1x1")]
    pub k_perp: String,
    /// Retarded energy broadening eta in Hartree (default `1e-9`).
    #[arg(long, default_value_t = 1e-9)]
    pub eta: f64,
    /// Inter-supercell wrap-around policy (`zero-all` or `cut-periodic`).
    #[arg(long, value_enum, default_value_t = WrapPolicyArg::ZeroAll)]
    pub wrap_policy: WrapPolicyArg,
    /// Energy reference frame for `--ef-ev` (`device` or `left-lead`).
    #[arg(long, value_enum, default_value_t = EnergyFrameArg::Device)]
    pub energy_frame: EnergyFrameArg,
    /// Interface tolerance preset (`dft` or `exact`; individual `--tol-*` flags override).
    #[arg(long, value_enum, default_value_t = TolerancePresetArg::Dft)]
    pub preset: TolerancePresetArg,
    /// Override `tol_h00` relative outer-buffer on-site mismatch tolerance.
    #[arg(long)]
    pub tol_h00: Option<f64>,
    /// Override `tol_h01` relative outer-buffer interlayer hopping mismatch tolerance.
    #[arg(long)]
    pub tol_h01: Option<f64>,
    /// Override `tol_range` relative outer-buffer locality tolerance.
    #[arg(long)]
    pub tol_range: Option<f64>,
    /// Override `tol_wrap` relative inter-supercell wrap-around tolerance.
    #[arg(long)]
    pub tol_wrap: Option<f64>,
    /// Override relative Hermiticity validation tolerance for H(R) == H(-R)^H.
    #[arg(long)]
    pub hermiticity_tol: Option<f64>,
    /// Optional fail-closed guard requiring `|Delta E_L - Delta E_R| <= tol` in Ha.
    #[arg(long)]
    pub require_symmetric_shift: Option<f64>,
    /// Optional explicit 0-based orbital index list for `left_outer_pl` (comma-separated).
    #[arg(long, requires_all = ["left_inner", "right_inner", "right_outer"])]
    pub left_outer: Option<String>,
    /// Optional explicit 0-based orbital index list for `left_inner_pl` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "right_inner", "right_outer"])]
    pub left_inner: Option<String>,
    /// Optional explicit 0-based orbital index list for `central_region` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "left_inner", "right_inner", "right_outer"])]
    pub central: Option<String>,
    /// Optional explicit 0-based orbital index list for `right_inner_pl` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "left_inner", "right_outer"])]
    pub right_inner: Option<String>,
    /// Optional explicit 0-based orbital index list for `right_outer_pl` (comma-separated).
    #[arg(long, requires_all = ["left_outer", "left_inner", "right_inner"])]
    pub right_outer: Option<String>,
    /// Adaptive quadrature absolute tolerance in Hartree (default `1e-12`).
    #[arg(long, default_value_t = DEFAULT_ABS_TOL)]
    pub abs_tol: f64,
    /// Adaptive quadrature relative tolerance (default `1e-10`).
    #[arg(long, default_value_t = DEFAULT_REL_TOL)]
    pub rel_tol: f64,
    /// Thermal tail multiplier `W >= 10.0` (default `40.0`).
    #[arg(long, default_value_t = DEFAULT_TAIL_MULTIPLIER)]
    pub tail_multiplier: f64,
    /// Maximum quadrature evaluations per integral before failing closed (default `8192`).
    #[arg(long, default_value_t = DEFAULT_MAX_EVALUATIONS)]
    pub max_evaluations: usize,
    /// Opt-in principal-layer truncation cell cap (must be paired with `--max-dropped-norm`).
    #[arg(long, requires = "max_dropped_norm")]
    pub max_layer_cells: Option<usize>,
    /// Opt-in maximum allowed dropped hopping norm in Ha (must be paired with `--max-layer-cells`).
    #[arg(long, requires = "max_layer_cells")]
    pub max_dropped_norm: Option<f64>,
}

/// Execute `baandi negf-iv`, writing `negf_iv.json` and `negf_iv.csv` with
/// explicit `model = "fixed_h_landauer_non_self_consistent"` provenance.
pub fn execute_iv(args: &NegfIvArgs) -> Result<(), String> {
    let axis = TransportAxis::from_index(args.axis).map_err(|e| e.to_string())?;
    let (k_dims, k_mesh) = parse_k_perp_mesh(&args.k_perp)?;
    let biases_ev = parse_energy_grid_values(
        args.bias_ev.as_deref(),
        args.v_min_ev,
        args.v_max_ev,
        args.v_points,
    )?;
    if !args.ef_ev.is_finite() {
        return Err(format!("invalid --ef-ev: {}", args.ef_ev));
    }
    let temp_left_k = args.temp_left_k.unwrap_or(args.temp_k);
    let temp_right_k = args.temp_right_k.unwrap_or(args.temp_k);
    if !temp_left_k.is_finite() || temp_left_k < 0.0 {
        return Err(format!("invalid left temperature (K): {temp_left_k}"));
    }
    if !temp_right_k.is_finite() || temp_right_k < 0.0 {
        return Err(format!("invalid right temperature (K): {temp_right_k}"));
    }
    let packing = match (args.max_layer_cells, args.max_dropped_norm) {
        (Some(max_layer_cells), Some(max_dropped_norm)) => PackingPolicy::Truncated {
            max_layer_cells,
            max_dropped_norm,
        },
        (None, None) => PackingPolicy::default(),
        _ => {
            return Err(
                "--max-layer-cells and --max-dropped-norm must be supplied together".to_string(),
            );
        }
    };

    let mut tolerances = match args.preset {
        TolerancePresetArg::Exact => InterfaceTolerances::exact(),
        TolerancePresetArg::Dft => InterfaceTolerances::dft_default(),
    };
    if let Some(v) = args.tol_h00 {
        tolerances.tol_h00 = v;
    }
    if let Some(v) = args.tol_h01 {
        tolerances.tol_h01 = v;
    }
    if let Some(v) = args.tol_range {
        tolerances.tol_range = v;
    }
    if let Some(v) = args.tol_wrap {
        tolerances.tol_wrap = v;
    }
    if let Some(v) = args.hermiticity_tol {
        tolerances.hermiticity_tol = v;
    }
    tolerances.validate().map_err(|e| e.to_string())?;

    let left_parsed = read_hr_dat_file(&args.left_hr, tolerances.hermiticity_tol)
        .map_err(|e| format!("left lead {}: {e}", args.left_hr.display()))?;
    let right_parsed = read_hr_dat_file(&args.right_hr, tolerances.hermiticity_tol)
        .map_err(|e| format!("right lead {}: {e}", args.right_hr.display()))?;
    let device_parsed = read_hr_dat_file(&args.device_hr, tolerances.hermiticity_tol)
        .map_err(|e| format!("device supercell {}: {e}", args.device_hr.display()))?;

    let mapping = match (
        &args.left_outer,
        &args.left_inner,
        &args.right_inner,
        &args.right_outer,
    ) {
        (Some(lo), Some(li), Some(ri), Some(ro)) => DeviceMapping {
            left_outer_pl: parse_index_list("left-outer", lo)?,
            left_inner_pl: parse_index_list("left-inner", li)?,
            central_region: match &args.central {
                Some(c) => parse_index_list("central", c)?,
                None => Vec::new(),
            },
            right_inner_pl: parse_index_list("right-inner", ri)?,
            right_outer_pl: parse_index_list("right-outer", ro)?,
        },
        (None, None, None, None) => {
            let pl_l = build_principal_layer(
                &left_parsed.hamiltonian,
                axis,
                [0.0, 0.0],
                packing,
                tolerances.hermiticity_tol,
            )
            .map_err(|e| format!("left lead principal-layer build failed: {e}"))?;
            let pl_r = build_principal_layer(
                &right_parsed.hamiltonian,
                axis,
                [0.0, 0.0],
                packing,
                tolerances.hermiticity_tol,
            )
            .map_err(|e| format!("right lead principal-layer build failed: {e}"))?;
            DeviceMapping::contiguous(
                pl_l.layer_dim(),
                pl_r.layer_dim(),
                device_parsed.hamiltonian.num_wann,
            )
            .map_err(|e| format!("default contiguous DeviceMapping failed: {e}"))?
        }
        _ => {
            return Err(
                "explicit mapping requires all four of --left-outer, --left-inner, --right-inner, --right-outer"
                    .to_string(),
            );
        }
    };

    let wrap_policy = match args.wrap_policy {
        WrapPolicyArg::ZeroAll => WrapAroundPolicy::ZeroAllInterSupercell,
        WrapPolicyArg::CutPeriodic => WrapAroundPolicy::CutPeriodicBoundary,
    };
    let energy_frame = match args.energy_frame {
        EnergyFrameArg::Device => EnergyFrame::DeviceSupercell,
        EnergyFrameArg::LeftLead => EnergyFrame::LeftLead,
    };

    let spec = DeviceJunctionSpec {
        left_lead: &left_parsed.hamiltonian,
        right_lead: &right_parsed.hamiltonian,
        device_supercell: &device_parsed.hamiltonian,
        axis,
        mapping,
        wrap_policy,
        left_packing: packing,
        right_packing: packing,
        left_gauge: LeadGauge::Identity,
        right_gauge: LeadGauge::Identity,
        alignment: AlignmentMode::AutoScalar {
            require_symmetric_shift: args.require_symmetric_shift,
        },
        tolerances,
        energy_frame,
    };

    let ef_ha = to_hartree(args.ef_ev, EnergyUnit::ElectronVolt);
    let kt_left_ha = kelvin_to_ha(temp_left_k);
    let kt_right_ha = kelvin_to_ha(temp_right_k);
    let biases_ha: Vec<f64> = biases_ev
        .iter()
        .map(|&v| to_hartree(v, EnergyUnit::ElectronVolt))
        .collect();
    let iv_config = LandauerIvConfig {
        fermi_energy: ef_ha,
        kt_left: kt_left_ha,
        kt_right: kt_right_ha,
        bias_split: args.bias_split,
        spin_degeneracy: args.spin_degeneracy,
        tail_multiplier: args.tail_multiplier,
        abs_tol: args.abs_tol,
        rel_tol: args.rel_tol,
        max_evaluations: args.max_evaluations,
        breakpoints: Vec::new(),
    };
    let solver_settings = SolverSettings {
        eta: args.eta,
        hermiticity_tol: tolerances.hermiticity_tol,
        ..SolverSettings::default()
    };

    let result = device_landauer_iv(&spec, &k_mesh, &biases_ha, &iv_config, &solver_settings)
        .map_err(|e| format!("negf-iv solve failed: {e}"))?;

    fs::create_dir_all(&args.output_dir).map_err(|e| {
        format!(
            "failed to create output directory {}: {e}",
            args.output_dir.display()
        )
    })?;

    // Exact 2019 SI single-spin conductance quantum e^2 / h (S) from dft_units::dynamics.
    let g0_single_s = (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C) / PLANCK_H_J_S;

    let mut csv = format!(
        "# baandi negf-iv (P3, ADR 0072); model={}; SI current (A) and conductance (S) via exact 2019 SI e^2/h\nbias_ev,bias_ha,energy_integral_ha,current_au,current_si_a,conductance_e2_over_h,conductance_au,conductance_si_s,current_error_estimate,conductance_error_estimate\n",
        result.model
    );
    let mut points_json = Vec::with_capacity(result.points.len());
    for (idx, p) in result.points.iter().enumerate() {
        let bias_ev = biases_ev[idx];
        let current_si_a = p.current_e_over_h * g0_single_s * HARTREE_IN_EV;
        let conductance_si_s = p.conductance_e2_over_h * g0_single_s;
        writeln!(
            csv,
            "{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e}",
            bias_ev,
            p.bias,
            p.energy_integral,
            p.current_au,
            current_si_a,
            p.conductance_e2_over_h,
            p.conductance_au,
            conductance_si_s,
            p.current_error_estimate,
            p.conductance_error_estimate,
        )
        .unwrap();
        points_json.push(json!({
            "bias_ev": bias_ev,
            "bias_ha": p.bias,
            "mu_left_ev": from_hartree(p.mu_left, EnergyUnit::ElectronVolt),
            "mu_right_ev": from_hartree(p.mu_right, EnergyUnit::ElectronVolt),
            "energy_integral_ha": p.energy_integral,
            "current_e_over_h_ha": p.current_e_over_h,
            "current_au": p.current_au,
            "current_si_a": current_si_a,
            "dj_ddmu": p.dj_ddmu,
            "conductance_e2_over_h": p.conductance_e2_over_h,
            "conductance_au": p.conductance_au,
            "conductance_si_s": conductance_si_s,
            "current_error_estimate": p.current_error_estimate,
            "conductance_error_estimate": p.conductance_error_estimate,
            "current_evaluations": p.current_evaluations,
            "conductance_evaluations": p.conductance_evaluations,
            "window_ha": p.window,
        }));
    }
    fs::write(args.output_dir.join("negf_iv.csv"), csv)
        .map_err(|e| format!("failed to write negf_iv.csv: {e}"))?;

    let rpt = result.alignment_report;
    let wrap_str = match wrap_policy {
        WrapAroundPolicy::ZeroAllInterSupercell => "zero-all",
        WrapAroundPolicy::CutPeriodicBoundary => "cut-periodic",
    };
    let frame_str = match energy_frame {
        EnergyFrame::DeviceSupercell => "device",
        EnergyFrame::LeftLead => "left-lead",
    };
    let linear_json = result.linear_conductance.as_ref().map(|lc| {
        json!({
            "fermi_energy_ha": lc.fermi_energy,
            "kt_ha": lc.kt,
            "dj_ddmu": lc.dj_ddmu,
            "conductance_e2_over_h": lc.conductance_e2_over_h,
            "conductance_au": lc.conductance_au,
            "conductance_si_s": lc.conductance_e2_over_h * g0_single_s,
            "error_estimate": lc.error_estimate,
            "evaluations": lc.evaluations,
        })
    });
    let report = json!({
        "kind": "baandi_negf_iv_p3",
        "model": result.model,
        "left_hr_file": args.left_hr.display().to_string(),
        "right_hr_file": args.right_hr.display().to_string(),
        "device_hr_file": args.device_hr.display().to_string(),
        "energy_unit": result.energy_unit,
        "energy_frame": frame_str,
        "wrap_policy": wrap_str,
        "axis": result.axis.index(),
        "k_perp_dims": k_dims,
        "k_perp_count": result.k_mesh.len(),
        "eta_ha": args.eta,
        "fermi_energy_ev": args.ef_ev,
        "fermi_energy_ha": ef_ha,
        "temp_left_k": temp_left_k,
        "temp_right_k": temp_right_k,
        "kt_left_ha": kt_left_ha,
        "kt_right_ha": kt_right_ha,
        "bias_split": args.bias_split,
        "spin_degeneracy": args.spin_degeneracy,
        "conductance_quantum_single_spin_s": g0_single_s,
        "alignment": {
            "delta_e_left": rpt.delta_e_left,
            "delta_e_right": rpt.delta_e_right,
            "max_delta_h00": rpt.max_delta_h00_left.max(rpt.max_delta_h00_right),
            "max_delta_h01": rpt.max_delta_h01_left.max(rpt.max_delta_h01_right),
            "max_delta_range": rpt.max_delta_range_left.max(rpt.max_delta_range_right),
            "max_delta_wrap": rpt.max_delta_wrap,
        },
        "truncation": {
            "exact": rpt.exact_packing_left && rpt.exact_packing_right,
            "exact_left": rpt.exact_packing_left,
            "exact_right": rpt.exact_packing_right,
            "max_dropped_frobenius_left_ha": rpt.max_dropped_frobenius_left,
            "max_dropped_spectral_sum_left_ha": rpt.max_dropped_spectral_sum_left,
            "max_dropped_frobenius_right_ha": rpt.max_dropped_frobenius_right,
            "max_dropped_spectral_sum_right_ha": rpt.max_dropped_spectral_sum_right,
            "note": "Dropped hopping norms bound Bloch band error (Weyl), NOT transmission error."
        },
        "linear_conductance": linear_json,
        "points": points_json,
    });
    let json_text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize negf_iv.json: {e}"))?
        + "\n";
    fs::write(args.output_dir.join("negf_iv.json"), json_text)
        .map_err(|e| format!("failed to write negf_iv.json: {e}"))?;

    println!(
        "negf-iv complete [{}]: {} biases, T_L={} K, T_R={} K, g_s={} -> {}",
        result.model,
        result.points.len(),
        temp_left_k,
        temp_right_k,
        args.spin_degeneracy,
        args.output_dir.display()
    );
    Ok(())
}
