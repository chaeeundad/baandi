//! Phase 2a NEGF bulk transport CLI adapter and Wannier90 `*_hr.dat` / `*_htB.dat`
//! file I/O (issue #222, ADR 0017 & ADR 0072).
//!
//! All file parsing, formatting, and energy unit conversions (`eV <-> Ha` via
//! `dft_units`) live here; `crates/dft-negf` stays pure numerical core with zero
//! file I/O, serde, or logging.

use clap::Args;
use dft_engine::response::subspace::RealSpaceHamiltonian as SubspaceRealSpaceHamiltonian;
use dft_negf::principal_layer::{
    DEFAULT_HERMITICITY_TOL, HoppingBlock, PackingPolicy, PrincipalLayerLead, RealSpaceHamiltonian,
    TransportAxis, TransverseMesh, build_principal_layer, bulk_transmission,
    folded_band_parity_error,
};
use dft_negf::two_terminal::SolverSettings;
use dft_units::{EnergyUnit, from_hartree, to_hartree};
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
