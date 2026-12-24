//! Clean-room MuST ASA/MT ASCII potential adapter to native BAANDI CSV + receipt (Issue #221).
//!
//! Independently derived from observed MuST ASCII potential headers and published KKR-ASA
//! conventions (Hartree atomic units internally; `1 Ry = 0.5 Ha`; lengths in Bohr).
//!
//! ## Strict Fail-Closed Guarantees
//! - Preserves exact native radial mesh points and ordering (ZERO interpolation, rescaling,
//!   extrapolation, or silent gauge shifting).
//! - Rejects empty, malformed, truncated, non-finite, HDF5, XDR/binary, or non-UTF-8 inputs
//!   with ZERO output files written.
//! - Rejects `nspin != 1` (magnetic / spin-polarized potentials) by default — NEVER silently
//!   averages spin channels. Optional `allow_identical_nspin2` permits `nspin = 2` ONLY when
//!   both channels are strictly identical (`<= 1e-12` Ha / Ha*Bohr / density) and `|vdif| <= 1e-12`.
//! - Rejects unknown source units/gauges, nuclear cusp mismatches (`|(rV)(0+) + Z| > 1e-3`),
//!   trailing full-potential (`l > 0`) data, duplicate component identities, and deck mismatches.
//! - Validates every emitted CSV in memory via [`CommonMuffinTinPotential::from_csv_str`] before
//!   writing any output file atomically via [`write_file_atomic`].

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use dft_physics::kkr::conventions::{KkrError, ry_to_ha};
use dft_physics::kkr::scattering::CommonMuffinTinPotential;
use serde::Serialize;
use thiserror::Error;

use crate::kkr::output::sha256_hex;
use crate::kkr_checkpoint::write_file_atomic;
use crate::kkr_deck_adapter::{
    DeckAdapterError, DeckCompatibilityPreflight, parse_kkr_deck_preflight_files,
};

/// Frozen clean-room MuST ASCII potential format identifier.
pub const MUST_ASCII_FORMAT_VERSION: &str = "must_asa_ascii_v1";
/// Provenance receipt schema version.
pub const MUST_RECEIPT_SCHEMA_VERSION: u32 = 1;
/// Honest verification scope tag (NEVER claims physical KKR validation).
pub const MUST_IMPORT_VERIFICATION_STATUS: &str = "input_conversion_only_no_physical_validation";
/// Canonical receipt file name written alongside converted native CSV(s).
pub const MUST_RECEIPT_FILENAME: &str = "kkr_must_import_receipt.json";

const ZERO_TOL: f64 = 1e-12;
const CUSP_TOL_HA_BOHR: f64 = 1e-3;
const RADIUS_MATCH_TOL_BOHR: f64 = 1e-4;
const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Canonical IUPAC element symbols indexed by atomic number `Z = 1..=118`.
const ELEMENT_SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Typed fail-closed error hierarchy for the clean-room MuST ASCII potential adapter.
#[derive(Debug, Error)]
pub enum MustPotentialError {
    #[error("MuST ASCII potential invalid format: {0}")]
    InvalidFormat(String),
    #[error("MuST ASCII potential unsupported binary or non-UTF-8 input: {0}")]
    BinaryOrNonUtf8(String),
    #[error("MuST ASCII potential unsupported spin configuration (nspin={nspin}): {detail}")]
    UnsupportedSpin { nspin: usize, detail: String },
    #[error("MuST ASCII potential unsupported full-potential or trailing block: {0}")]
    UnsupportedFullPotential(String),
    #[error("MuST ASCII potential unsupported unit or gauge: {0}")]
    UnsupportedUnitOrGauge(String),
    #[error("MuST ASCII potential inconsistent radial mesh or sphere radii: {0}")]
    InconsistentRadii(String),
    #[error("MuST ASCII potential duplicate component identity: {0}")]
    DuplicateComponentIdentity(String),
    #[error("MuST ASCII potential deck binding mismatch: {0}")]
    DeckMismatch(String),
    #[error("MuST ASCII potential native physics validation failed: {0}")]
    Physics(#[from] KkrError),
    #[error("MuST deck adapter error: {0}")]
    DeckAdapter(#[from] DeckAdapterError),
    #[error("MuST ASCII potential I/O error: {0}")]
    Io(String),
}

impl MustPotentialError {
    /// Deterministic CLI exit code (`5` for I/O errors, `2` for all input/format/policy errors).
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Io(_) => 5,
            _ => 2,
        }
    }
}

/// Explicit clean-room parse options (all defaults strictly fail-closed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MustParseOptions {
    /// Source energy unit declaration (ONLY `"rydberg"` is accepted).
    pub source_unit: String,
    /// Source potential quantity/gauge declaration (ONLY `"r_times_v_total_ry"` is accepted).
    pub source_quantity: String,
    /// Opt-in flag allowing `nspin == 2` files ONLY when both spin channels are strictly identical
    /// (`max|V_up - V_dn| <= 1e-12 Ha`, `|vdif| <= 1e-12`). Default `false` rejects ALL `nspin != 1`.
    pub allow_identical_nspin2: bool,
}

impl Default for MustParseOptions {
    fn default() -> Self {
        Self {
            source_unit: "rydberg".to_string(),
            source_quantity: "r_times_v_total_ry".to_string(),
            allow_identical_nspin2: false,
        }
    }
}

impl MustParseOptions {
    /// Validate declared unit and gauge fail-closed.
    pub fn validate(&self) -> Result<(), MustPotentialError> {
        if self.source_unit != "rydberg" {
            return Err(MustPotentialError::UnsupportedUnitOrGauge(format!(
                "unsupported source_unit '{}'; only 'rydberg' is supported for {MUST_ASCII_FORMAT_VERSION}",
                self.source_unit
            )));
        }
        if self.source_quantity != "r_times_v_total_ry" {
            return Err(MustPotentialError::UnsupportedUnitOrGauge(format!(
                "unsupported source_quantity '{}'; only 'r_times_v_total_ry' (total r*V(r) including -2Z in Ry*Bohr) is supported",
                self.source_quantity
            )));
        }
        Ok(())
    }
}

/// Core-state descriptor parsed from a MuST ASCII potential channel.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MustCoreState {
    pub n: usize,
    pub l: usize,
    pub kappa: isize,
    pub eigenvalue_ha: f64,
    pub label: String,
}

/// Parsed single channel of a MuST ASA/MT ASCII potential in Hartree atomic units.
#[derive(Clone, Debug, PartialEq)]
pub struct MustParsedChannel {
    pub title: String,
    pub z_atom: f64,
    pub element_symbol: String,
    pub header_length_hint_bohr: f64,
    pub z_deep_core: Option<f64>,
    pub e_fermi_ha: f64,
    pub x_start: f64,
    pub x_end: f64,
    pub h_log: f64,
    pub jmt: usize,
    pub jws: Option<usize>,
    pub r_min_bohr: f64,
    pub r_mt_bohr: f64,
    pub r_ws_bohr: f64,
    pub r_bohr: Vec<f64>,
    pub r_times_v_ha: Vec<f64>,
    pub v_total_ha: Vec<f64>,
    pub v_mtz_ha: f64,
    pub measured_cusp_ha_bohr: f64,
    pub n_rho1: usize,
    pub rho1_total_4pir2: Vec<f64>,
    pub n_core_states: usize,
    pub n_rho2: usize,
    pub rho2_core_4pir2: Vec<f64>,
    pub core_states: Vec<MustCoreState>,
}

/// Parsed and validated nonmagnetic MuST ASA/MT ASCII potential ready for native BAANDI export.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedMustPotential {
    pub input_sha256: String,
    pub banner: String,
    pub nspin: usize,
    pub vdif_ha: f64,
    pub identical_nspin2_collapsed: bool,
    pub sanitized_label_nul_bytes: usize,
    pub channel: MustParsedChannel,
}

/// Single input specification for `import_must_potentials`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MustPotentialInputSpec {
    pub path: PathBuf,
    pub label_override: Option<String>,
    pub output_filename: Option<String>,
}

impl MustPotentialInputSpec {
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            label_override: None,
            output_filename: None,
        }
    }
}

/// Batch import request for one or more MuST ASA ASCII potential files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MustImportRequest {
    pub inputs: Vec<MustPotentialInputSpec>,
    pub output_dir: PathBuf,
    pub deck_dir: Option<PathBuf>,
    pub parse_options: MustParseOptions,
}

/// Optional validated MuST deck metadata bound into the provenance receipt.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BoundDeckReceipt {
    pub deck_dir: String,
    pub deck_sha256: String,
    pub position_sha256: String,
    pub system_id: String,
    pub lattice_a_bohr: f64,
    pub r_ws_bohr: f64,
    pub potential_type: String,
    pub spin_mode: String,
    pub method_name: String,
}

/// Per-component provenance record embedded in `kkr_must_import_receipt.json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MustImportedComponentReceipt {
    pub component_label: String,
    pub element_symbol: String,
    pub z_atom: f64,
    pub source_path: String,
    pub input_sha256: String,
    pub output_csv_filename: String,
    pub output_csv_sha256: String,
    pub banner: String,
    pub channel_title: String,
    pub source_nspin: usize,
    pub identical_nspin2_collapsed: bool,
    pub source_unit: String,
    pub target_unit: &'static str,
    pub source_quantity: String,
    pub target_quantity: &'static str,
    pub v_mtz_ha: f64,
    pub v_zero_ha: f64,
    pub e_fermi_ha: f64,
    pub vdif_ha: f64,
    pub header_length_hint_bohr: f64,
    pub z_deep_core: Option<f64>,
    pub n_radial_points: usize,
    pub jws: Option<usize>,
    pub x_start: f64,
    pub x_end: f64,
    pub h_log: f64,
    pub r_min_bohr: f64,
    pub r_mt_bohr: f64,
    pub r_ws_bohr: f64,
    pub resampling_applied: bool,
    pub measured_cusp_ha_bohr: f64,
    pub sanitized_label_nul_bytes: usize,
    pub n_core_states: usize,
    pub core_states_electron_count: usize,
    pub n_rho1: usize,
    pub n_rho2: usize,
    pub rho2_present: bool,
    pub rho2_integral_jmt: Option<f64>,
    pub core_density_csv_emitted: bool,
}

/// Tamper-evident provenance receipt written atomically as `kkr_must_import_receipt.json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MustImportReceipt {
    pub schema_version: u32,
    pub format_version: &'static str,
    pub verification_status: &'static str,
    pub components: Vec<MustImportedComponentReceipt>,
    pub bound_deck: Option<BoundDeckReceipt>,
    pub unresolved_upstream_conventions: Vec<&'static str>,
}

/// Result returned by [`import_must_potentials`] after atomic writes succeed.
#[derive(Clone, Debug, PartialEq)]
pub struct MustImportSummary {
    pub output_dir: PathBuf,
    pub receipt_path: PathBuf,
    pub written_csv_paths: Vec<PathBuf>,
    pub receipt: MustImportReceipt,
}

/// Map an integer atomic number `Z` in `1..=118` to its canonical IUPAC element symbol.
pub fn element_symbol_for_z(z_atom: f64) -> Result<&'static str, MustPotentialError> {
    if !z_atom.is_finite() || z_atom < 1.0 || z_atom > 118.0 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "atomic number Z must be an integer in 1..=118, got {z_atom}"
        )));
    }
    let rounded = z_atom.round();
    if (z_atom - rounded).abs() > 1e-6 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "atomic number Z must be an integer in 1..=118, got non-integer {z_atom}"
        )));
    }
    let idx = (rounded as usize) - 1;
    Ok(ELEMENT_SYMBOLS[idx])
}

/// Parse a clean-room MuST ASA/MT ASCII potential byte buffer strictly per `must_asa_ascii_v1`.
pub fn parse_must_asa_ascii_potential(
    bytes: &[u8],
    opts: &MustParseOptions,
) -> Result<ParsedMustPotential, MustPotentialError> {
    opts.validate()?;
    if bytes.is_empty() {
        return Err(MustPotentialError::InvalidFormat(
            "potential file is empty".into(),
        ));
    }
    if bytes.len() >= HDF5_MAGIC.len() && &bytes[..HDF5_MAGIC.len()] == HDF5_MAGIC {
        return Err(MustPotentialError::BinaryOrNonUtf8(
            "HDF5 binary potential detected; only MuST ASA ASCII potentials are supported".into(),
        ));
    }

    let input_sha256 = sha256_hex(bytes);
    let raw_lines: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
    if raw_lines.len() < 8 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "truncated potential file ({} lines < minimum 8)",
            raw_lines.len()
        )));
    }

    // Line 1: Banner check (strict ASCII/UTF-8, zero control/NUL bytes, must carry nspin/vdif/::::::).
    let banner = decode_strict_ascii_line(raw_lines[0], 1, "banner")?;
    let banner_lower = banner.to_ascii_lowercase();
    if !banner.contains("::::::")
        || !banner_lower.contains("nspin")
        || !banner_lower.contains("vdif")
    {
        return Err(MustPotentialError::BinaryOrNonUtf8(format!(
            "line 1 does not match {MUST_ASCII_FORMAT_VERSION} ASCII banner (expected 'nspin', 'vdif', and '::::::'; possible XDR/binary/non-MuST input)"
        )));
    }

    // Line 2: <nspin: usize> <vdif_ry: Fortran float>
    let line2 = decode_strict_ascii_line(raw_lines[1], 2, "global nspin/vdif header")?;
    let l2_tokens: Vec<&str> = line2.split_whitespace().collect();
    if l2_tokens.len() != 2 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line 2 expected exactly 2 tokens (<nspin> <vdif_ry>), got {}",
            l2_tokens.len()
        )));
    }
    let nspin: usize = l2_tokens[0].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!("line 2 invalid nspin '{}'", l2_tokens[0]))
    })?;
    let vdif_ry = parse_fortran_f64(l2_tokens[1], 2, "vdif_ry")?;
    let vdif_ha = ry_to_ha(vdif_ry);

    if nspin == 0 || nspin > 2 {
        return Err(MustPotentialError::UnsupportedSpin {
            nspin,
            detail: "only nonmagnetic nspin=1 potentials are supported".into(),
        });
    }
    if nspin == 2 && !opts.allow_identical_nspin2 {
        return Err(MustPotentialError::UnsupportedSpin {
            nspin,
            detail: "magnetic/spin-polarized nspin=2 potentials are rejected by default (refusing silent spin averaging)".into(),
        });
    }
    if nspin == 1 && vdif_ry.abs() > ZERO_TOL {
        return Err(MustPotentialError::UnsupportedUnitOrGauge(format!(
            "nonmagnetic nspin=1 potential has unexpected nonzero vdif={vdif_ry:.6e} Ry"
        )));
    }

    let mut cursor = 2usize;
    let mut sanitized_label_nul_bytes = 0usize;
    let mut channels = Vec::with_capacity(nspin);
    for ch_idx in 0..nspin {
        let (channel, nuls) = parse_channel(&raw_lines, &mut cursor, ch_idx)?;
        sanitized_label_nul_bytes += nuls;
        channels.push(channel);
    }

    // Strict EOF check: reject any non-blank trailing data (catches full-potential l>0 blocks or corruption).
    for (offset, raw) in raw_lines[cursor..].iter().enumerate() {
        let line_no = cursor + offset + 1;
        let text = decode_strict_ascii_line(raw, line_no, "trailing data")?;
        if !text.trim().is_empty() {
            return Err(MustPotentialError::UnsupportedFullPotential(format!(
                "unexpected non-blank trailing data at line {line_no} after {nspin} spherical ASA/MT channel(s)"
            )));
        }
    }

    let (channel, identical_nspin2_collapsed) = if nspin == 1 {
        (channels.remove(0), false)
    } else {
        // Only reachable when opts.allow_identical_nspin2 == true; verify strict zero-split identity.
        if vdif_ha.abs() > ZERO_TOL {
            return Err(MustPotentialError::UnsupportedSpin {
                nspin: 2,
                detail: format!(
                    "nspin=2 potential has nonzero vdif={vdif_ha:.6e} Ha (split magnetic potential rejected)"
                ),
            });
        }
        let up = &channels[0];
        let dn = &channels[1];
        if up.jmt != dn.jmt
            || up.jws != dn.jws
            || up.n_rho1 != dn.n_rho1
            || up.n_rho2 != dn.n_rho2
            || up.n_core_states != dn.n_core_states
            || (up.x_start - dn.x_start).abs() > ZERO_TOL
            || (up.x_end - dn.x_end).abs() > ZERO_TOL
            || (up.z_atom - dn.z_atom).abs() > ZERO_TOL
        {
            return Err(MustPotentialError::UnsupportedSpin {
                nspin: 2,
                detail: "nspin=2 spin-up and spin-down channels have mismatched grids, core counts, or Z".into(),
            });
        }
        if (up.v_mtz_ha - dn.v_mtz_ha).abs() > ZERO_TOL {
            return Err(MustPotentialError::UnsupportedSpin {
                nspin: 2,
                detail: format!(
                    "nspin=2 spin channels differ in v_mtz_ha (up={:.12e} Ha, dn={:.12e} Ha, diff={:.3e} > {ZERO_TOL:.1e})",
                    up.v_mtz_ha,
                    dn.v_mtz_ha,
                    (up.v_mtz_ha - dn.v_mtz_ha).abs()
                ),
            });
        }
        if (up.e_fermi_ha - dn.e_fermi_ha).abs() > ZERO_TOL {
            return Err(MustPotentialError::UnsupportedSpin {
                nspin: 2,
                detail: format!(
                    "nspin=2 spin channels differ in e_fermi_ha (up={:.12e} Ha, dn={:.12e} Ha, diff={:.3e} > {ZERO_TOL:.1e})",
                    up.e_fermi_ha,
                    dn.e_fermi_ha,
                    (up.e_fermi_ha - dn.e_fermi_ha).abs()
                ),
            });
        }
        for (idx, (cu, cd)) in up.core_states.iter().zip(dn.core_states.iter()).enumerate() {
            if cu.n != cd.n
                || cu.l != cd.l
                || cu.kappa != cd.kappa
                || (cu.eigenvalue_ha - cd.eigenvalue_ha).abs() > ZERO_TOL
            {
                return Err(MustPotentialError::UnsupportedSpin {
                    nspin: 2,
                    detail: format!(
                        "nspin=2 spin channels differ at core state {idx} (up=(n={},l={},k={},eps={:.12e} Ha) vs dn=(n={},l={},k={},eps={:.12e} Ha))",
                        cu.n,
                        cu.l,
                        cu.kappa,
                        cu.eigenvalue_ha,
                        cd.n,
                        cd.l,
                        cd.kappa,
                        cd.eigenvalue_ha
                    ),
                });
            }
        }
        let mut max_v_diff = 0.0_f64;
        let mut max_rv_diff = 0.0_f64;
        for j in 0..up.jmt {
            max_v_diff = max_v_diff.max((up.v_total_ha[j] - dn.v_total_ha[j]).abs());
            max_rv_diff = max_rv_diff.max((up.r_times_v_ha[j] - dn.r_times_v_ha[j]).abs());
        }
        let mut max_rho_diff = 0.0_f64;
        for j in 0..up.n_rho1 {
            max_rho_diff =
                max_rho_diff.max((up.rho1_total_4pir2[j] - dn.rho1_total_4pir2[j]).abs());
        }
        let mut max_rho2_diff = 0.0_f64;
        for j in 0..up.n_rho2 {
            max_rho2_diff =
                max_rho2_diff.max((up.rho2_core_4pir2[j] - dn.rho2_core_4pir2[j]).abs());
        }
        if max_v_diff > ZERO_TOL
            || max_rv_diff > ZERO_TOL
            || max_rho_diff > ZERO_TOL
            || max_rho2_diff > ZERO_TOL
        {
            return Err(MustPotentialError::UnsupportedSpin {
                nspin: 2,
                detail: format!(
                    "split magnetic nspin=2 channels rejected even with allow_identical_nspin2 (max|V_up-V_dn|={max_v_diff:.6e} Ha, max|r*(V_up-V_dn)|={max_rv_diff:.6e} Ha*Bohr, max|rho1_up-rho1_dn|={max_rho_diff:.6e}, max|rho2_up-rho2_dn|={max_rho2_diff:.6e})"
                ),
            });
        }
        (channels.remove(0), true)
    };

    // Nonzero v_mtz gauge convention (shifted vs unshifted r*V) remains unconfirmed in pinned
    // MuST fb8e6be public docs: fail closed whenever |v_mtz_ha| > ZERO_TOL (checked AFTER nspin=2
    // spin-channel v_mtz parity so spin-channel v_mtz divergence reports UnsupportedSpin directly).
    if channel.v_mtz_ha.abs() > ZERO_TOL {
        return Err(MustPotentialError::UnsupportedUnitOrGauge(format!(
            "nonzero v_mtz={:.6e} Ha ({:.6e} Ry) is rejected fail-closed (MuST fb8e6be shifted vs unshifted v_mtz gauge convention is unconfirmed; only |v_mtz| <= {ZERO_TOL:.1e} is supported)",
            channel.v_mtz_ha,
            channel.v_mtz_ha * 2.0
        )));
    }

    Ok(ParsedMustPotential {
        input_sha256,
        banner: banner.trim().to_string(),
        nspin,
        vdif_ha,
        identical_nspin2_collapsed,
        sanitized_label_nul_bytes,
        channel,
    })
}

/// Format a parsed MuST potential into BAANDI's canonical native Hartree CSV and verify it
/// in-memory with [`CommonMuffinTinPotential::from_csv_str`].
///
/// Preserves the exact `jmt` native radial grid points and ordering with ZERO interpolation,
/// rescaling, or energy shifting.
pub fn format_and_validate_native_csv(
    parsed: &ParsedMustPotential,
) -> Result<String, MustPotentialError> {
    let ch = &parsed.channel;
    let mut csv = String::with_capacity(ch.jmt * 64 + 256);
    let _ = writeln!(csv, "# unit=hartree");
    let _ = writeln!(csv, "# z_atom={:.17e}", ch.z_atom);
    let _ = writeln!(csv, "# r_mt_bohr={:.17e}", ch.r_mt_bohr);
    let _ = writeln!(csv, "# v_mtz_ha={:.17e}", ch.v_mtz_ha);
    let _ = writeln!(csv, "# e_fermi_pot_ha={:.17e}", ch.e_fermi_ha);
    let _ = writeln!(csv, "r_bohr,v_total_ha,r_times_v_ha");
    for ((&r, &v), &rv) in ch
        .r_bohr
        .iter()
        .zip(ch.v_total_ha.iter())
        .zip(ch.r_times_v_ha.iter())
    {
        let _ = writeln!(csv, "{r:.17e},{v:.17e},{rv:.17e}");
    }
    // Fail closed in memory before touching disk: guarantees BAANDI native loader accepts the CSV.
    let _validated = CommonMuffinTinPotential::from_csv_str(&csv, 0)?;
    Ok(csv)
}

/// Import one or more MuST ASA ASCII potential files, optionally cross-checking against a
/// validated MuST deck directory (`i_new` + `position.dat`), and write native BAANDI CSV(s)
/// plus `kkr_must_import_receipt.json` atomically ONLY after ALL validations succeed.
pub fn import_must_potentials(
    request: &MustImportRequest,
) -> Result<MustImportSummary, MustPotentialError> {
    request.parse_options.validate()?;
    if request.inputs.is_empty() {
        return Err(MustPotentialError::InvalidFormat(
            "at least one MuST potential input file is required".into(),
        ));
    }

    // 1. Parse, validate, and build CSVs in memory for ALL inputs before touching output_dir.
    struct StagedComponent {
        label: String,
        source_path: PathBuf,
        output_filename: String,
        csv_content: String,
        csv_sha256: String,
        parsed: ParsedMustPotential,
    }

    let mut staged = Vec::with_capacity(request.inputs.len());
    let mut seen_labels = BTreeSet::new();
    let mut seen_elements = BTreeSet::new();
    let mut seen_filenames = BTreeSet::new();

    for spec in &request.inputs {
        let bytes = fs::read(&spec.path).map_err(|e| {
            MustPotentialError::Io(format!(
                "failed to read MuST potential '{}': {e}",
                spec.path.display()
            ))
        })?;
        let parsed = parse_must_asa_ascii_potential(&bytes, &request.parse_options)?;
        let csv_content = format_and_validate_native_csv(&parsed)?;
        let csv_sha256 = sha256_hex(csv_content.as_bytes());

        let element = parsed.channel.element_symbol.clone();
        let label = spec
            .label_override
            .clone()
            .unwrap_or_else(|| element.clone());
        let output_filename = spec
            .output_filename
            .clone()
            .unwrap_or_else(|| format!("{}_native_potential.csv", label.to_ascii_lowercase()));

        if !seen_labels.insert(label.clone()) {
            return Err(MustPotentialError::DuplicateComponentIdentity(format!(
                "duplicate component label '{label}' across imported potentials"
            )));
        }
        if !seen_elements.insert(element.clone()) {
            return Err(MustPotentialError::DuplicateComponentIdentity(format!(
                "duplicate element identity '{element}' (Z={}) across imported potentials",
                parsed.channel.z_atom
            )));
        }
        if !seen_filenames.insert(output_filename.clone()) {
            return Err(MustPotentialError::DuplicateComponentIdentity(format!(
                "duplicate output CSV filename '{output_filename}'"
            )));
        }

        staged.push(StagedComponent {
            label,
            source_path: spec.path.clone(),
            output_filename,
            csv_content,
            csv_sha256,
            parsed,
        });
    }

    // 2. Optional validated deck binding & cross-checks (`i_new` + `position.dat`).
    let bound_deck = if let Some(deck_dir) = &request.deck_dir {
        let i_new_path = deck_dir.join("i_new");
        let pos_path = deck_dir.join("position.dat");
        let i_new_raw = fs::read_to_string(&i_new_path).map_err(|e| {
            MustPotentialError::Io(format!(
                "failed to read deck file '{}': {e}",
                i_new_path.display()
            ))
        })?;
        check_i_new_potential_input_form(&i_new_raw)?;

        let preflight = parse_kkr_deck_preflight_files(&i_new_path, &pos_path)?;
        let entries: Vec<StagedEntry<'_>> = staged
            .iter()
            .map(|s| StagedEntry {
                label: s.label.as_str(),
                element: s.parsed.channel.element_symbol.as_str(),
                r_mt_bohr: s.parsed.channel.r_mt_bohr,
            })
            .collect();
        validate_deck_binding(&preflight, &entries)?;
        Some(BoundDeckReceipt {
            deck_dir: deck_dir.display().to_string(),
            deck_sha256: preflight.deck_sha256,
            position_sha256: preflight.position_sha256,
            system_id: preflight.system_id,
            lattice_a_bohr: preflight.lattice_a_bohr,
            r_ws_bohr: preflight.r_ws_bohr,
            potential_type: preflight.electrostatics.potential_type_name,
            spin_mode: preflight.spin_mode,
            method_name: preflight.method_name,
        })
    } else {
        None
    };

    // 3. Build receipt in memory BEFORE any filesystem writes.
    let component_receipts: Vec<MustImportedComponentReceipt> = staged
        .iter()
        .map(|s| {
            let ch = &s.parsed.channel;
            MustImportedComponentReceipt {
                component_label: s.label.clone(),
                element_symbol: ch.element_symbol.clone(),
                z_atom: ch.z_atom,
                source_path: s.source_path.display().to_string(),
                input_sha256: s.parsed.input_sha256.clone(),
                output_csv_filename: s.output_filename.clone(),
                output_csv_sha256: s.csv_sha256.clone(),
                banner: s.parsed.banner.clone(),
                channel_title: ch.title.clone(),
                source_nspin: s.parsed.nspin,
                identical_nspin2_collapsed: s.parsed.identical_nspin2_collapsed,
                source_unit: request.parse_options.source_unit.clone(),
                target_unit: "hartree",
                source_quantity: request.parse_options.source_quantity.clone(),
                target_quantity: "v_total_ha_and_r_times_v_ha",
                v_mtz_ha: ch.v_mtz_ha,
                v_zero_ha: ch.v_mtz_ha,
                e_fermi_ha: ch.e_fermi_ha,
                vdif_ha: s.parsed.vdif_ha,
                header_length_hint_bohr: ch.header_length_hint_bohr,
                z_deep_core: ch.z_deep_core,
                n_radial_points: ch.jmt,
                jws: ch.jws,
                x_start: ch.x_start,
                x_end: ch.x_end,
                h_log: ch.h_log,
                r_min_bohr: ch.r_min_bohr,
                r_mt_bohr: ch.r_mt_bohr,
                r_ws_bohr: ch.r_ws_bohr,
                resampling_applied: false,
                measured_cusp_ha_bohr: ch.measured_cusp_ha_bohr,
                sanitized_label_nul_bytes: s.parsed.sanitized_label_nul_bytes,
                n_core_states: ch.n_core_states,
                core_states_electron_count: ch
                    .core_states
                    .iter()
                    .map(|c| 2usize.saturating_mul(c.kappa.unsigned_abs()))
                    .sum(),
                n_rho1: ch.n_rho1,
                n_rho2: ch.n_rho2,
                rho2_present: ch.n_rho2 > 0,
                rho2_integral_jmt: if ch.n_rho2 >= ch.jmt {
                    Some(trapezoid_integral(
                        &ch.r_bohr,
                        &ch.rho2_core_4pir2[..ch.jmt],
                    ))
                } else {
                    None
                },
                core_density_csv_emitted: false,
            }
        })
        .collect();

    let receipt = MustImportReceipt {
        schema_version: MUST_RECEIPT_SCHEMA_VERSION,
        format_version: MUST_ASCII_FORMAT_VERSION,
        verification_status: MUST_IMPORT_VERIFICATION_STATUS,
        components: component_receipts,
        bound_deck,
        unresolved_upstream_conventions: vec![
            "REMAINS_AMBIGUOUS_KEEP_FAIL_CLOSED: nonzero v_mtz shifted-vs-unshifted gauge convention in pinned MuST fb8e6be is unconfirmed; only |v_mtz| <= 1e-12 is accepted and nonzero v_mtz fails closed",
            "REMAINS_AMBIGUOUS_KEEP_FAIL_CLOSED: startup extension when stock r_mt_bohr < deck R_WS (for both jws == jmt and jws > jmt) is unconfirmed; ASA radius deficits/mismatches fail closed with zero extrapolation",
            "REMAINS_AMBIGUOUS_KEEP_FAIL_CLOSED: rho2 deep-vs-semicore partition varies across NEWSS/MCPA/LSMS generators (including n_rho2 == 0 omission); adapter records observable core/rho2 accounting without fabricating core_density_csv",
            "header col2 length hint is non-uniform across upstream stock files (a_lat vs r_mt) and is recorded as informational metadata only",
            "upstream i_new parity gaps (e.g. Broyden II, finite-T contour, k-mesh shift) remain governed by baandi kkr-preflight",
        ],
    };

    let receipt_json = serde_json::to_string_pretty(&receipt)
        .map_err(|e| MustPotentialError::Io(format!("failed to serialize receipt JSON: {e}")))?
        + "\n";

    // 4. Atomic write of all native CSVs + receipt (zero partial files on validation failure).
    let mut written_csv_paths = Vec::with_capacity(staged.len());
    for s in &staged {
        let out_path = request.output_dir.join(&s.output_filename);
        write_file_atomic(&out_path, s.csv_content.as_bytes()).map_err(|e| {
            MustPotentialError::Io(format!(
                "failed to write native potential CSV '{}': {e}",
                out_path.display()
            ))
        })?;
        written_csv_paths.push(out_path);
    }
    let receipt_path = request.output_dir.join(MUST_RECEIPT_FILENAME);
    write_file_atomic(&receipt_path, receipt_json.as_bytes()).map_err(|e| {
        MustPotentialError::Io(format!(
            "failed to write provenance receipt '{}': {e}",
            receipt_path.display()
        ))
    })?;

    Ok(MustImportSummary {
        output_dir: request.output_dir.clone(),
        receipt_path,
        written_csv_paths,
        receipt,
    })
}

fn trapezoid_integral(r: &[f64], y: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..r.len().saturating_sub(1) {
        sum += 0.5 * (y[i] + y[i + 1]) * (r[i + 1] - r[i]);
    }
    sum
}

fn check_i_new_potential_input_form(i_new_raw: &str) -> Result<(), MustPotentialError> {
    for (idx, line) in i_new_raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((lhs, rhs)) = trimmed.split_once("::").or_else(|| trimmed.split_once(':'))
            && lhs
                .trim()
                .eq_ignore_ascii_case("Default Potential Input File Form")
        {
            let form_val: isize = rhs
                .split_whitespace()
                .next()
                .ok_or_else(|| {
                    MustPotentialError::DeckMismatch(format!(
                        "i_new line {}: missing value for 'Default Potential Input File Form'",
                        idx + 1
                    ))
                })?
                .parse()
                .map_err(|_| {
                    MustPotentialError::DeckMismatch(format!(
                        "i_new line {}: invalid integer for 'Default Potential Input File Form'",
                        idx + 1
                    ))
                })?;
            if form_val != 0 {
                return Err(MustPotentialError::DeckMismatch(format!(
                    "deck specifies 'Default Potential Input File Form = {form_val}' (expected 0 = formatted ASCII; XDR/HDF/binary deck setting rejected)"
                )));
            }
        }
    }
    Ok(())
}

fn validate_deck_binding<T>(
    deck: &DeckCompatibilityPreflight,
    staged: &[T],
) -> Result<(), MustPotentialError>
where
    T: DeckBindableComponent,
{
    if deck.spin_index != 1 {
        return Err(MustPotentialError::DeckMismatch(format!(
            "deck requires spin_index={} ({}), but MuST ASCII adapter only supports nonmagnetic spin_index=1",
            deck.spin_index, deck.spin_mode
        )));
    }
    let pot_code = deck.electrostatics.potential_type_code;
    if pot_code != 0 && pot_code != 1 {
        return Err(MustPotentialError::UnsupportedFullPotential(format!(
            "deck potential_type_code={pot_code} ({}) is not spherical MT(0) or ASA(1)",
            deck.electrostatics.potential_type_name
        )));
    }
    if deck.method_code != 2 && deck.method_code != 3 {
        return Err(MustPotentialError::DeckMismatch(format!(
            "deck method_code={} ({}) is not supported KKR(2)/KKR-CPA(3)",
            deck.method_code, deck.method_name
        )));
    }
    if staged.len() != deck.components.len() {
        return Err(MustPotentialError::DeckMismatch(format!(
            "imported {} potential(s), but bound deck '{}' declares {} component(s)",
            staged.len(),
            deck.system_id,
            deck.components.len()
        )));
    }

    let deck_labels: BTreeSet<&str> = deck.components.iter().map(|c| c.label.as_str()).collect();
    for comp in staged {
        let label = comp.component_label();
        let sym = comp.element_symbol();
        if !deck_labels.contains(label) && !deck_labels.contains(sym) {
            return Err(MustPotentialError::DeckMismatch(format!(
                "imported potential label='{label}' (element='{sym}') is not declared in bound deck components {:?}",
                deck_labels
            )));
        }
        let r_mt = comp.r_mt_bohr();
        if pot_code == 1 {
            // ASA: require exact match with deck R_WS within 1e-4 Bohr (no silent extrapolation or truncation).
            if (r_mt - deck.r_ws_bohr).abs() > RADIUS_MATCH_TOL_BOHR {
                return Err(MustPotentialError::InconsistentRadii(format!(
                    "ASA deck '{}' requires r_mt_bohr == R_WS={:.6} Bohr (+/- {RADIUS_MATCH_TOL_BOHR:.1e}), got r_mt_bohr={r_mt:.6} Bohr for '{label}'",
                    deck.system_id, deck.r_ws_bohr
                )));
            }
        } else if r_mt > deck.r_ws_bohr + RADIUS_MATCH_TOL_BOHR {
            return Err(MustPotentialError::InconsistentRadii(format!(
                "MT deck '{}' requires r_mt_bohr <= R_WS={:.6} Bohr, got r_mt_bohr={r_mt:.6} Bohr for '{label}'",
                deck.system_id, deck.r_ws_bohr
            )));
        }
    }
    Ok(())
}

trait DeckBindableComponent {
    fn component_label(&self) -> &str;
    fn element_symbol(&self) -> &str;
    fn r_mt_bohr(&self) -> f64;
}

impl DeckBindableComponent for (&str, &str, f64) {
    fn component_label(&self) -> &str {
        self.0
    }
    fn element_symbol(&self) -> &str {
        self.1
    }
    fn r_mt_bohr(&self) -> f64 {
        self.2
    }
}

// Re-bind StagedComponent cleanly via a small helper struct inside `import_must_potentials`?
// Instead, implement `DeckBindableComponent` on a module-private `StagedEntry` below.
struct StagedEntry<'a> {
    label: &'a str,
    element: &'a str,
    r_mt_bohr: f64,
}

impl DeckBindableComponent for StagedEntry<'_> {
    fn component_label(&self) -> &str {
        self.label
    }
    fn element_symbol(&self) -> &str {
        self.element
    }
    fn r_mt_bohr(&self) -> f64 {
        self.r_mt_bohr
    }
}

fn parse_channel(
    raw_lines: &[&[u8]],
    cursor: &mut usize,
    ch_idx: usize,
) -> Result<(MustParsedChannel, usize), MustPotentialError> {
    // 1. Title line
    let title = next_non_empty_ascii_line(raw_lines, cursor, &format!("channel {ch_idx} title"))?;

    // 2. Metadata line: z_atom col2_length_bohr [z_deep_core] e_fermi_ry
    let meta_line_no = *cursor + 1;
    let meta_line =
        next_non_empty_ascii_line(raw_lines, cursor, &format!("channel {ch_idx} metadata"))?;
    let meta_vals = parse_fortran_floats_from_line(&meta_line, meta_line_no, "channel metadata")?;
    let (z_atom, header_length_hint_bohr, z_deep_core, e_fermi_ry) = match meta_vals.as_slice() {
        [z, col2, ef] => (*z, *col2, None, *ef),
        [z, col2, z_core, ef] => (*z, *col2, Some(*z_core), *ef),
        other => {
            return Err(MustPotentialError::InvalidFormat(format!(
                "line {meta_line_no}: expected 3 or 4 metadata floats (z_atom col2 [z_deep_core] e_fermi_ry), got {}",
                other.len()
            )));
        }
    };
    let element_symbol = element_symbol_for_z(z_atom)?.to_string();
    if !header_length_hint_bohr.is_finite() || header_length_hint_bohr <= 0.0 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line {meta_line_no}: invalid header length hint {header_length_hint_bohr}"
        )));
    }
    if let Some(zc) = z_deep_core
        && (!zc.is_finite() || zc < 0.0 || zc > z_atom)
    {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line {meta_line_no}: invalid z_deep_core={zc} for Z={z_atom}"
        )));
    }
    let e_fermi_ha = ry_to_ha(e_fermi_ry);

    // 3. Radial log-grid line: x_start x_end jmt [jws]
    let grid_line_no = *cursor + 1;
    let grid_line =
        next_non_empty_ascii_line(raw_lines, cursor, &format!("channel {ch_idx} radial grid"))?;
    let grid_tokens: Vec<&str> = grid_line.split_whitespace().collect();
    if grid_tokens.len() != 3 && grid_tokens.len() != 4 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line {grid_line_no}: expected 3 or 4 grid tokens (x_start x_end jmt [jws]), got {}",
            grid_tokens.len()
        )));
    }
    let x_start = parse_fortran_f64(grid_tokens[0], grid_line_no, "x_start")?;
    let x_end = parse_fortran_f64(grid_tokens[1], grid_line_no, "x_end")?;
    let jmt: usize = grid_tokens[2].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {grid_line_no}: invalid jmt '{}'",
            grid_tokens[2]
        ))
    })?;
    let jws: Option<usize> = if grid_tokens.len() == 4 {
        Some(grid_tokens[3].parse().map_err(|_| {
            MustPotentialError::InvalidFormat(format!(
                "line {grid_line_no}: invalid jws '{}'",
                grid_tokens[3]
            ))
        })?)
    } else {
        None
    };

    if jmt < 4 {
        return Err(MustPotentialError::InconsistentRadii(format!(
            "line {grid_line_no}: jmt must be >= 4, got {jmt}"
        )));
    }
    if !x_start.is_finite() || !x_end.is_finite() || x_end <= x_start {
        return Err(MustPotentialError::InconsistentRadii(format!(
            "line {grid_line_no}: radial log grid requires finite x_end > x_start, got [{x_start}, {x_end}]"
        )));
    }
    if let Some(w) = jws
        && w < jmt
    {
        return Err(MustPotentialError::InconsistentRadii(format!(
            "line {grid_line_no}: jws={w} < jmt={jmt}"
        )));
    }

    let h_log = (x_end - x_start) / ((jmt - 1) as f64);
    let r_mt_bohr = x_end.exp();
    let r_ws_bohr = match jws {
        Some(w) if w > jmt => (x_start + ((w - 1) as f64) * h_log).exp(),
        _ => r_mt_bohr,
    };
    if !r_mt_bohr.is_finite() || r_mt_bohr <= 0.0 || !r_ws_bohr.is_finite() || r_ws_bohr < r_mt_bohr
    {
        return Err(MustPotentialError::InconsistentRadii(format!(
            "line {grid_line_no}: non-finite or inconsistent r_mt={r_mt_bohr}, r_ws={r_ws_bohr}"
        )));
    }

    let mut r_bohr = Vec::with_capacity(jmt);
    for i in 0..jmt {
        let r = if i + 1 == jmt {
            r_mt_bohr
        } else {
            (x_start + (i as f64) * h_log).exp()
        };
        if !r.is_finite() || r <= 0.0 {
            return Err(MustPotentialError::InconsistentRadii(format!(
                "non-positive or non-finite r_bohr[{i}]={r}"
            )));
        }
        if let Some(&prev) = r_bohr.last()
            && r <= prev
        {
            return Err(MustPotentialError::InconsistentRadii(format!(
                "radial mesh is not strictly increasing at index {i}: {r} <= {prev}"
            )));
        }
        r_bohr.push(r);
    }
    let r_min_bohr = r_bohr[0];

    // 4. Potential block: jmt Fortran floats (r * V_total in Ry * Bohr)
    let r_times_v_ry = read_fortran_float_block(raw_lines, cursor, jmt, "r*V_total(r) Ry*Bohr")?;
    let mut r_times_v_ha = Vec::with_capacity(jmt);
    let mut v_total_ha = Vec::with_capacity(jmt);
    for (&r, &rv_ry) in r_bohr.iter().zip(r_times_v_ry.iter()) {
        let rv_ha = ry_to_ha(rv_ry);
        let v_ha = rv_ha / r;
        if !rv_ha.is_finite() || !v_ha.is_finite() {
            return Err(MustPotentialError::InvalidFormat(
                "non-finite converted potential value".into(),
            ));
        }
        r_times_v_ha.push(rv_ha);
        v_total_ha.push(v_ha);
    }

    let measured_cusp_ha_bohr =
        (r_bohr[1] * r_times_v_ha[0] - r_bohr[0] * r_times_v_ha[1]) / (r_bohr[1] - r_bohr[0]);
    if !measured_cusp_ha_bohr.is_finite()
        || (measured_cusp_ha_bohr + z_atom).abs() > CUSP_TOL_HA_BOHR
    {
        return Err(MustPotentialError::UnsupportedUnitOrGauge(format!(
            "nuclear cusp mismatch: lim_{{r->0+}} r*V_Ha(r) = {measured_cusp_ha_bohr:.6} Ha*Bohr != -Z = -{z_atom:.6} (tol {CUSP_TOL_HA_BOHR:.1e}; possible wrong unit, V-vs-rV quantity, or screened potential)"
        )));
    }

    // 5. MTZ line: <v_mtz_ry> [optional comment]
    let mtz_line_no = *cursor + 1;
    let mtz_line = next_non_empty_ascii_line(raw_lines, cursor, "v_mtz_ry")?;
    let mtz_tok = mtz_line.split_whitespace().next().ok_or_else(|| {
        MustPotentialError::InvalidFormat(format!("line {mtz_line_no}: missing v_mtz_ry"))
    })?;
    let v_mtz_ry = parse_fortran_f64(mtz_tok, mtz_line_no, "v_mtz_ry")?;
    let v_mtz_ha = ry_to_ha(v_mtz_ry);

    // 6. Total density header & block (`rho1`)
    let rho1_hdr_no = *cursor + 1;
    let rho1_hdr = next_non_empty_ascii_line(raw_lines, cursor, "rho1 header")?;
    let rho1_tok = rho1_hdr.split_whitespace().next().ok_or_else(|| {
        MustPotentialError::InvalidFormat(format!("line {rho1_hdr_no}: missing n_rho1"))
    })?;
    let n_rho1: usize = rho1_tok.parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {rho1_hdr_no}: invalid n_rho1 '{rho1_tok}'"
        ))
    })?;
    let min_rho1 = jws.unwrap_or(jmt);
    if n_rho1 < min_rho1 {
        return Err(MustPotentialError::InconsistentRadii(format!(
            "line {rho1_hdr_no}: n_rho1={n_rho1} < required radial count {min_rho1}"
        )));
    }
    let rho1_total_4pir2 =
        read_fortran_float_block(raw_lines, cursor, n_rho1, "rho1 total radial density")?;

    // 7. Core header: <n_core_states> <n_rho2> (n_rho2 == 0 is valid, e.g. Ag_mt_v)
    let core_hdr_no = *cursor + 1;
    let core_hdr = next_non_empty_ascii_line(raw_lines, cursor, "core header")?;
    let core_tokens: Vec<&str> = core_hdr.split_whitespace().collect();
    if core_tokens.len() < 2 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line {core_hdr_no}: expected '<n_core_states> <n_rho2>', got '{core_hdr}'"
        )));
    }
    let n_core_states: usize = core_tokens[0].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {core_hdr_no}: invalid n_core_states '{}'",
            core_tokens[0]
        ))
    })?;
    let n_rho2: usize = core_tokens[1].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {core_hdr_no}: invalid n_rho2 '{}'",
            core_tokens[1]
        ))
    })?;
    if n_rho2 != 0 && n_rho2 < jmt {
        return Err(MustPotentialError::InconsistentRadii(format!(
            "line {core_hdr_no}: n_rho2={n_rho2} must be 0 or >= jmt={jmt}"
        )));
    }

    let mut sanitized_nuls = 0usize;
    let mut core_states = Vec::with_capacity(n_core_states);
    for _ in 0..n_core_states {
        let (st, nuls) = read_core_state_line(raw_lines, cursor)?;
        sanitized_nuls += nuls;
        core_states.push(st);
    }

    let rho2_core_4pir2 = if n_rho2 > 0 {
        read_fortran_float_block(raw_lines, cursor, n_rho2, "rho2 core radial density")?
    } else {
        Vec::new()
    };

    Ok((
        MustParsedChannel {
            title: title.trim().to_string(),
            z_atom,
            element_symbol,
            header_length_hint_bohr,
            z_deep_core,
            e_fermi_ha,
            x_start,
            x_end,
            h_log,
            jmt,
            jws,
            r_min_bohr,
            r_mt_bohr,
            r_ws_bohr,
            r_bohr,
            r_times_v_ha,
            v_total_ha,
            v_mtz_ha,
            measured_cusp_ha_bohr,
            n_rho1,
            rho1_total_4pir2,
            n_core_states,
            n_rho2,
            rho2_core_4pir2,
            core_states,
        },
        sanitized_nuls,
    ))
}

fn decode_strict_ascii_line(
    raw: &[u8],
    line_no: usize,
    context: &str,
) -> Result<String, MustPotentialError> {
    let trimmed_cr = raw.strip_suffix(b"\r").unwrap_or(raw);
    for &b in trimmed_cr {
        if b == 0x00 || (b < 0x20 && b != b'\t') || b >= 0x7f {
            return Err(MustPotentialError::BinaryOrNonUtf8(format!(
                "line {line_no} ({context}) contains non-ASCII/binary byte 0x{b:02x}"
            )));
        }
    }
    let s = std::str::from_utf8(trimmed_cr).map_err(|_| {
        MustPotentialError::BinaryOrNonUtf8(format!(
            "line {line_no} ({context}) is not valid UTF-8"
        ))
    })?;
    Ok(s.to_string())
}

fn next_non_empty_ascii_line(
    raw_lines: &[&[u8]],
    cursor: &mut usize,
    context: &str,
) -> Result<String, MustPotentialError> {
    while *cursor < raw_lines.len() {
        let line_no = *cursor + 1;
        let line = decode_strict_ascii_line(raw_lines[*cursor], line_no, context)?;
        *cursor += 1;
        if !line.trim().is_empty() {
            return Ok(line);
        }
    }
    Err(MustPotentialError::InvalidFormat(format!(
        "unexpected EOF while reading {context}"
    )))
}

fn read_core_state_line(
    raw_lines: &[&[u8]],
    cursor: &mut usize,
) -> Result<(MustCoreState, usize), MustPotentialError> {
    if *cursor >= raw_lines.len() {
        return Err(MustPotentialError::InvalidFormat(
            "unexpected EOF while reading core state descriptor".into(),
        ));
    }
    let line_no = *cursor + 1;
    let raw = raw_lines[*cursor]
        .strip_suffix(b"\r")
        .unwrap_or(raw_lines[*cursor]);
    *cursor += 1;

    // Sanitize trailing 0x00 bytes ONLY after the 4 numeric tokens; reject NUL inside numeric fields.
    let mut nul_count = 0usize;
    let mut clean_bytes = Vec::with_capacity(raw.len());
    let mut seen_non_nul_after_nul = false;
    let first_nul_pos = raw.iter().position(|&b| b == 0x00);
    for &b in raw {
        if b == 0x00 {
            nul_count += 1;
        } else {
            if nul_count > 0 {
                seen_non_nul_after_nul = true;
            }
            if (b < 0x20 && b != b'\t') || b >= 0x7f {
                return Err(MustPotentialError::BinaryOrNonUtf8(format!(
                    "line {line_no} (core state) contains binary byte 0x{b:02x}"
                )));
            }
            clean_bytes.push(b);
        }
    }
    if seen_non_nul_after_nul {
        return Err(MustPotentialError::BinaryOrNonUtf8(format!(
            "line {line_no} (core state) has embedded NUL byte before end of line"
        )));
    }
    if let Some(nul_pos) = first_nul_pos {
        let prefix = std::str::from_utf8(&raw[..nul_pos]).map_err(|_| {
            MustPotentialError::BinaryOrNonUtf8(format!(
                "line {line_no} (core state) is not valid UTF-8"
            ))
        })?;
        if prefix.split_whitespace().count() < 4 {
            return Err(MustPotentialError::BinaryOrNonUtf8(format!(
                "line {line_no} (core state) contains NUL byte inside numeric fields"
            )));
        }
    }

    let text = String::from_utf8(clean_bytes).map_err(|_| {
        MustPotentialError::BinaryOrNonUtf8(format!(
            "line {line_no} (core state) is not valid UTF-8"
        ))
    })?;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() < 4 {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line {line_no}: core state requires at least 4 tokens (n l kappa eig_ry [label]), got '{text}'"
        )));
    }
    let n: usize = tokens[0].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {line_no}: invalid core principal quantum number '{}'",
            tokens[0]
        ))
    })?;
    let l: usize = tokens[1].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {line_no}: invalid core angular quantum number '{}'",
            tokens[1]
        ))
    })?;
    let kappa: isize = tokens[2].parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {line_no}: invalid core kappa '{}'",
            tokens[2]
        ))
    })?;
    let eig_ry = parse_fortran_f64(tokens[3], line_no, "core eigenvalue")?;
    let label = if tokens.len() > 4 {
        tokens[4..].join(" ")
    } else {
        String::new()
    };

    Ok((
        MustCoreState {
            n,
            l,
            kappa,
            eigenvalue_ha: ry_to_ha(eig_ry),
            label,
        },
        nul_count,
    ))
}

fn read_fortran_float_block(
    raw_lines: &[&[u8]],
    cursor: &mut usize,
    expected_count: usize,
    context: &str,
) -> Result<Vec<f64>, MustPotentialError> {
    let mut values = Vec::with_capacity(expected_count);
    while values.len() < expected_count {
        if *cursor >= raw_lines.len() {
            return Err(MustPotentialError::InvalidFormat(format!(
                "truncated {context}: expected {expected_count} floats, got {}",
                values.len()
            )));
        }
        let line_no = *cursor + 1;
        let line = decode_strict_ascii_line(raw_lines[*cursor], line_no, context)?;
        *cursor += 1;
        if line.trim().is_empty() {
            continue;
        }
        let parsed = parse_fortran_floats_from_line(&line, line_no, context)?;
        if parsed.is_empty() {
            return Err(MustPotentialError::InvalidFormat(format!(
                "line {line_no}: expected numeric data for {context}"
            )));
        }
        values.extend(parsed);
    }
    if values.len() != expected_count {
        return Err(MustPotentialError::InvalidFormat(format!(
            "{context} count mismatch: expected {expected_count} floats, got {}",
            values.len()
        )));
    }
    Ok(values)
}

/// Split a Fortran formatted numeric line into finite `f64` values, handling `D`/`d` exponents
/// and glued negative signs (e.g. `-1.23E+01-4.56E+01`).
fn parse_fortran_floats_from_line(
    line: &str,
    line_no: usize,
    context: &str,
) -> Result<Vec<f64>, MustPotentialError> {
    let mut out = Vec::new();
    for raw_tok in line.split_whitespace() {
        let bytes = raw_tok.as_bytes();
        let mut start = 0usize;
        for i in 1..bytes.len() {
            let b = bytes[i];
            let prev = bytes[i - 1];
            if (b == b'-' || b == b'+')
                && prev != b'E'
                && prev != b'e'
                && prev != b'D'
                && prev != b'd'
            {
                let piece = &raw_tok[start..i];
                out.push(parse_fortran_f64(piece, line_no, context)?);
                start = i;
            }
        }
        out.push(parse_fortran_f64(&raw_tok[start..], line_no, context)?);
    }
    Ok(out)
}

fn parse_fortran_f64(
    token: &str,
    line_no: usize,
    context: &str,
) -> Result<f64, MustPotentialError> {
    let normalized = token.replace(['D', 'd'], "E");
    let val: f64 = normalized.parse().map_err(|_| {
        MustPotentialError::InvalidFormat(format!(
            "line {line_no}: invalid float '{token}' in {context}"
        ))
    })?;
    if !val.is_finite() {
        return Err(MustPotentialError::InvalidFormat(format!(
            "line {line_no}: non-finite float '{token}' in {context}"
        )));
    }
    Ok(val)
}
