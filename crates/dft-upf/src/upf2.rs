//! Native UPF v2 reader for ultrasoft (USPP) and PAW datasets (USPP-S1,
//! ADR 0067 decisions 1-3, design `docs/roadmap/uspp-paw-design.md` section 2).
//!
//! Written from the published UPF v2.0.1 format description and the USPP/PAW
//! literature (Vanderbilt 1990; Laasonen et al. 1993; Bloechl 1994;
//! Kresse and Joubert 1999).
//!
//! The norm-conserving reader (`parse_upf`) is untouched: NC files given to
//! [`parse_upf_any_class`] are delegated to it bit for bit. `parse_upf` itself
//! still rejects every USPP/PAW file, so no engine entry point that calls it can
//! silently run an augmented dataset as if it were norm-conserving.
//!
//! Units: energies are converted Ry -> Ha once here (`PP_LOCAL`, `PP_DIJ`,
//! `PP_AE_VLOC`, `core_energy`); lengths stay Bohr; `PP_Q` and `PP_QFCOEF` are
//! stored as given; the augmentation functions `Q_ij^L(r)` are stored with the
//! UPF r^2 weight (Bohr^-1), so `q_ij = int Q_ij^{L=0}(r) dr`.
use crate::parser::{
    AtomicWavefunction, Parts, Projector, Pseudopotential, UnsupportedFeature, UpfError,
    decode_attribute, flag, invalid,
};
use crate::radial::RadialMesh;
use dft_units::{Hartree, Rydberg};
use std::collections::BTreeMap;
use upf::model as um;

/// Monopole identity `|q_ij - int Q_ij^0 dr|` above this is recorded as
/// `monopole_defect_warning` (owner decision 2026-12-01, option A; it was a
/// rejection before). From S2 on the engine uses `int Q_ij^0 dr` computed from
/// the file's Q(r), never the stored `PP_Q`, so the defect does not enter results.
pub const Q_INTEGRAL_TOLERANCE: f64 = 1e-5;
/// Corrupt-file guard: a monopole defect above this is
/// `UpfError::CorruptAugmentation` (grossly inconsistent PP_Q and Q(r)).
pub const Q_INTEGRAL_CORRUPT_LIMIT: f64 = 1e-3;
/// PAW partial-wave tail tolerance beyond r_aug, Bohr^-1/2 (design 2.5).
pub const PAW_TAIL_TOLERANCE: f64 = 1e-5;
/// PAW partial-wave charge identity tolerance (design 2.5).
pub const PAW_CHARGE_TOLERANCE: f64 = 1e-4;
/// Symmetry tolerance for `PP_DIJ` (Ha) and `PP_Q` (dimensionless).
pub const SYMMETRY_TOLERANCE: f64 = 1e-12;
/// Largest projector angular momentum read (f channels).
pub const MAX_PROJECTOR_L: usize = 3;
/// Largest augmentation angular momentum, `2 * MAX_PROJECTOR_L`.
pub const MAX_AUGMENTATION_L: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PseudopotentialClass {
    NormConserving,
    Ultrasoft,
    Paw,
}
impl PseudopotentialClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::NormConserving => "NC",
            Self::Ultrasoft => "USPP",
            Self::Paw => "PAW",
        }
    }
}

/// `PP_AUGMENTATION/@shape` (PAW compensation shape; `None` when absent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AugmentationShape {
    None,
    Psq,
    Gauss,
    Sinc,
    Bessel,
}
impl AugmentationShape {
    fn parse(s: Option<&str>) -> Result<Self, UpfError> {
        let Some(s) = s else { return Ok(Self::None) };
        match s.trim().to_ascii_uppercase().as_str() {
            "PSQ" => Ok(Self::Psq),
            "GAUSS" => Ok(Self::Gauss),
            "SINC" => Ok(Self::Sinc),
            "BESSEL" => Ok(Self::Bessel),
            _ => Err(UpfError::UnsupportedFeature(
                UnsupportedFeature::AugmentationShape(s.into()),
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Psq => "PSQ",
            Self::Gauss => "GAUSS",
            Self::Sinc => "SINC",
            Self::Bessel => "BESSEL",
        }
    }
}

/// One L-resolved augmentation function `Q_ij^L(r)` (r^2-weighted, Bohr^-1)
/// on the full radial mesh (zero-padded), for `i <= j` (zero-based).
#[derive(Clone, Debug)]
pub struct AugmentationChannel {
    pub i: usize,
    pub j: usize,
    pub l: usize,
    pub values: Vec<f64>,
    /// One-based index of the last nonzero sample (0 when all zero).
    pub effective_support_index: usize,
}

/// `PP_FULL_WFC`: all-electron and pseudo partial waves r*phi(r), Bohr^-1/2,
/// one per projector, full mesh length (zero-padded).
#[derive(Clone, Debug)]
pub struct FullWavefunctions {
    pub l: Vec<usize>,
    pub labels: Vec<Option<String>>,
    pub ae: Vec<Vec<f64>>,
    pub ps: Vec<Vec<f64>>,
}

/// Validated `PP_AUGMENTATION`, uniform L-resolved representation for both
/// `q_with_l = "T"` and `q_with_l = "F"` files (design 2.2, 2.3).
#[derive(Clone, Debug)]
pub struct AugmentationData {
    pub q_with_l: bool,
    pub nqf: usize,
    pub nqlc: usize,
    pub shape: AugmentationShape,
    /// `PP_Q`, np x np row-major, dimensionless.
    pub q_integrals: Vec<f64>,
    /// `PP_RINNER` (Bohr), length `nqlc` when `nqf > 0`, else empty.
    pub r_inner: Vec<f64>,
    /// `PP_QFCOEF`, flat in file order: index `k + nqf*(L + nqlc*(i + np*j))`
    /// (zero-based k, L, i, j), empty when `nqf == 0`.
    pub qfcoef: Vec<f64>,
    /// Every unique pair `i <= j` and allowed `L` (|l_i-l_j|..=l_i+l_j step 2),
    /// ordered by (i, j, L), after the inner polynomial replacement.
    pub qfuncl: Vec<AugmentationChannel>,
    /// `PP_MULTIPOLES` as given (PAW), flat in file order `i + np*(j + np*L)`.
    pub multipoles: Option<Vec<f64>>,
    pub augmentation_epsilon: Option<f64>,
    /// max over `l_i == l_j` pairs of `|q_ij - int Q_ij^0 dr|`.
    pub max_q_integral_defect: f64,
    /// Largest jump `|poly(r_k) - Q(r_k)|` at the first mesh point `r_k >=
    /// r_inner[L]`, over replaced channels; 0 when nothing is replaced. A
    /// diagnostic of the coefficient layout, not a validation threshold.
    pub max_inner_join_defect: f64,
    /// `PP_FULL_WFC` of an ultrasoft file with `has_wfc` (PAW keeps it in `PawData`).
    pub full_wavefunctions: Option<FullWavefunctions>,
    /// The file carried GIPAW reconstruction data (`has_gipaw`, `paw_as_gipaw`
    /// or `PP_GIPAW*` sections); it was not read (BAANDI has no GIPAW).
    pub gipaw_data_ignored: bool,
    /// `Some(max_q_integral_defect)` when it exceeds `Q_INTEGRAL_TOLERANCE`
    /// (1e-5): the file's PP_Q and Q(r) disagree; recorded, not rejected.
    pub monopole_defect_warning: Option<f64>,
}
impl AugmentationData {
    /// `Q_ij^L` for either order of (i, j).
    pub fn channel(&self, i: usize, j: usize, l: usize) -> Option<&AugmentationChannel> {
        let (a, b) = if i <= j { (i, j) } else { (j, i) };
        self.qfuncl
            .iter()
            .find(|c| c.i == a && c.j == b && c.l == l)
    }
    /// Largest augmentation angular momentum present.
    pub fn max_l(&self) -> usize {
        self.qfuncl.iter().map(|c| c.l).max().unwrap_or(0)
    }
}

/// Validated PAW data (design 2.4).
#[derive(Clone, Debug)]
pub struct PawData {
    /// `PP_PAW/@paw_data_format` as given.
    pub data_format: Option<String>,
    /// `PP_PAW/@core_energy`, Ry -> Ha.
    pub core_energy_ha: Option<f64>,
    /// r_aug: `cutoff_r`, or `r[cutoff_r_index]` (one-based) when the file
    /// writes the sentinel `cutoff_r < 0` (ld1 output, e.g. `cutoff_r="-1.0"`).
    pub raug_bohr: f64,
    /// One-based mesh index `cutoff_r_index`.
    pub iraug: usize,
    /// True when `raug_bohr` was taken from `cutoff_r_index` (sentinel).
    pub raug_from_index: bool,
    /// Radius beyond which AE and PS partial waves must agree:
    /// max(r_aug, largest `PP_BETA/@ultrasoft_cutoff_radius`). ld1 may place the
    /// compensation shape radius inside the partial-wave matching radius.
    pub tail_check_radius_bohr: f64,
    /// Diagnostic (one-based): last mesh point where any Q_ij^L is nonzero.
    pub q_support_index: usize,
    /// Diagnostic (one-based): last mesh point where some |AE_i - PS_i| exceeds
    /// `PAW_TAIL_TOLERANCE` (0 if none).
    pub ae_ps_support_index: usize,
    pub lmax_aug: usize,
    pub wavefunctions: FullWavefunctions,
    /// `PP_AE_NLCC`: all-electron core density n_c(r), Bohr^-3 (not 4 pi r^2 n).
    pub ae_core_density: Vec<f64>,
    /// `PP_NLCC` (or `PP_PS_RHO_ATC`): pseudized core density, Bohr^-3.
    pub ps_core_density: Option<Vec<f64>>,
    /// Diagnostic `4 pi int r^2 n_c^AE dr` (electrons).
    pub ae_core_charge: f64,
    /// `PP_AE_VLOC`, Ry -> Ha.
    pub ae_vloc_ha: Option<Vec<f64>>,
    /// `PP_OCCUPATIONS`, one per projector.
    pub occupations: Vec<f64>,
    /// `int_0^{r_t} r^L (AE_i AE_j - PS_i PS_j) dr` with r_t the last mesh point
    /// at or beyond `tail_check_radius_bohr`,, flat `i + np*(j + np*L)`
    /// for `L <= lmax_aug` (zero where the selection rules forbid L).
    pub aug_multipoles: Vec<f64>,
    /// max over projectors and `r > raug` of `|AE_i - PS_i|`, Bohr^-1/2.
    pub max_tail_defect: f64,
    /// max over `l_i == l_j` of `|int_0^{r_t} (AE AE - PS PS) dr - q_ij|`.
    pub max_charge_defect: f64,
    /// max over allowed (i, j, L) of `|aug_multipoles - int r^L Q_ij^L dr|`
    /// (diagnostic only).
    pub max_multipole_defect: f64,
}

// ---------------------------------------------------------------- XML tree

#[derive(Debug)]
struct Node {
    name: String,
    attrs: BTreeMap<String, String>,
    text: String,
    children: Vec<Node>,
}
impl Node {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs.get(key).map(String::as_str)
    }
    fn attr_any(&self, keys: &[&str]) -> Option<&str> {
        keys.iter().find_map(|k| self.attr(k))
    }
    fn child(&self, name: &str) -> Result<Option<&Node>, UpfError> {
        let mut it = self.children.iter().filter(|c| c.name == name);
        let first = it.next();
        if it.next().is_some() {
            return Err(invalid(name, "duplicate section"));
        }
        Ok(first)
    }
    fn child_any(&self, names: &[&str]) -> Result<Option<&Node>, UpfError> {
        let mut found = None;
        for n in names {
            if let Some(c) = self.child(n)? {
                if found.is_some() {
                    return Err(invalid(n, "duplicate section (alias present twice)"));
                }
                found = Some(c);
            }
        }
        Ok(found)
    }
    fn require(&self, name: &str) -> Result<&Node, UpfError> {
        self.child(name)?
            .ok_or_else(|| UpfError::Missing(format!("{}/{name}", self.name)))
    }
    /// Whitespace-separated numbers; Fortran `D` exponents are accepted.
    fn numbers(&self) -> Result<Vec<f64>, UpfError> {
        let mut out = Vec::new();
        for token in self.text.split_ascii_whitespace() {
            let v: f64 = if token.contains(['d', 'D']) {
                token.replace(['d', 'D'], "e").parse()
            } else {
                token.parse()
            }
            .map_err(|_| invalid(&self.name, &format!("invalid number {token:?}")))?;
            if !v.is_finite() {
                return Err(invalid(&self.name, "non-finite sample"));
            }
            out.push(v);
        }
        if let Some(size) = self.attr("size") {
            let declared: usize = size
                .trim()
                .parse()
                .map_err(|_| invalid(&self.name, "invalid size attribute"))?;
            if declared != out.len() {
                return Err(invalid(&self.name, "size attribute mismatch"));
            }
        }
        Ok(out)
    }
}

fn tree(text: &str) -> Result<Node, UpfError> {
    let mut stack: Vec<Node> = Vec::new();
    let mut root: Option<Node> = None;
    let mut rest = text;
    while let Some(pos) = rest.find('<') {
        let before = &rest[..pos];
        match stack.last_mut() {
            Some(top) => top.text.push_str(before),
            None if !before.trim().is_empty() => {
                return Err(UpfError::Parse("text outside root".into()));
            }
            None => (),
        }
        rest = &rest[pos..];
        if let Some(r) = rest.strip_prefix("<!--") {
            let i = r
                .find("-->")
                .ok_or_else(|| UpfError::Parse("unterminated XML comment".into()))?;
            rest = &r[i + 3..];
            continue;
        }
        if let Some(r) = rest.strip_prefix("<?") {
            let i = r
                .find("?>")
                .ok_or_else(|| UpfError::Parse("unterminated XML declaration".into()))?;
            rest = &r[i + 2..];
            continue;
        }
        if let Some(r) = rest.strip_prefix("<![CDATA[") {
            let i = r
                .find("]]>")
                .ok_or_else(|| UpfError::Parse("unterminated CDATA".into()))?;
            let top = stack
                .last_mut()
                .ok_or_else(|| UpfError::Parse("CDATA outside root".into()))?;
            top.text.push_str(&r[..i]);
            rest = &r[i + 3..];
            continue;
        }
        let mut quote = None;
        let end = rest
            .char_indices()
            .skip(1)
            .find_map(|(i, c)| {
                if let Some(q) = quote {
                    if c == q {
                        quote = None;
                    }
                } else if c == '\'' || c == '"' {
                    quote = Some(c);
                } else if c == '>' {
                    return Some(i);
                }
                None
            })
            .ok_or_else(|| UpfError::Parse("unterminated tag".into()))?;
        let body = rest[1..end].trim();
        rest = &rest[end + 1..];
        if let Some(name) = body.strip_prefix('/') {
            let node = stack
                .pop()
                .ok_or_else(|| UpfError::Parse("unbalanced tags".into()))?;
            if node.name != name.trim() {
                return Err(UpfError::Parse("unbalanced tags".into()));
            }
            match stack.last_mut() {
                Some(parent) => parent.children.push(node),
                None => {
                    if root.is_some() {
                        return Err(UpfError::Parse("multiple roots".into()));
                    }
                    root = Some(node);
                }
            }
            continue;
        }
        let empty = body.ends_with('/');
        let body = body.trim_end_matches('/').trim();
        let n = body.find(char::is_whitespace).unwrap_or(body.len());
        let name = &body[..n];
        if name.is_empty() || name.starts_with('!') {
            return Err(UpfError::Parse("unsupported XML declaration".into()));
        }
        if stack.is_empty() && (root.is_some() || name != "UPF") {
            return Err(UpfError::Parse("expected one UPF root".into()));
        }
        let mut attrs = BTreeMap::new();
        let mut a = body[n..].trim();
        while !a.is_empty() {
            let eq = a
                .find('=')
                .ok_or_else(|| UpfError::Parse("attribute without value".into()))?;
            let key = a[..eq].trim();
            a = a[eq + 1..].trim_start();
            let q = a
                .chars()
                .next()
                .filter(|c| *c == '\'' || *c == '"')
                .ok_or_else(|| UpfError::Parse("unquoted attribute".into()))?;
            a = &a[1..];
            let i = a
                .find(q)
                .ok_or_else(|| UpfError::Parse("unclosed attribute".into()))?;
            if attrs
                .insert(key.to_string(), decode_attribute(&a[..i])?)
                .is_some()
            {
                return Err(invalid(key, "duplicate attribute"));
            }
            a = a[i + 1..].trim_start();
        }
        let mut node = Node {
            name: name.into(),
            attrs,
            text: String::new(),
            children: Vec::new(),
        };
        // PP_INFO is free text (generator input, namelists with bare '&' or
        // '<'); it is skipped verbatim and never interpreted as data.
        if name == "PP_INFO" && !empty {
            let i = rest
                .find("</PP_INFO>")
                .ok_or_else(|| UpfError::Parse("unterminated PP_INFO".into()))?;
            rest = &rest[i + "</PP_INFO>".len()..];
            node.text.clear();
            stack
                .last_mut()
                .ok_or_else(|| UpfError::Parse("PP_INFO outside root".into()))?
                .children
                .push(node);
            continue;
        }
        if empty {
            match stack.last_mut() {
                Some(parent) => parent.children.push(node),
                None => root = Some(node),
            }
        } else {
            stack.push(node);
        }
    }
    if !stack.is_empty() || !rest.trim().is_empty() {
        return Err(UpfError::Parse(
            "truncated document or trailing text".into(),
        ));
    }
    root.ok_or_else(|| UpfError::Parse("missing UPF root".into()))
}

fn unsupported(f: UnsupportedFeature) -> UpfError {
    UpfError::UnsupportedFeature(f)
}

/// UPF v1 files have no `<UPF ...>` root; they start with `<PP_INFO>` or
/// `<PP_HEADER>` after an optional XML declaration or comments.
pub(crate) fn looks_like_upf_v1(text: &str) -> bool {
    let mut t = text.trim_start();
    loop {
        if let Some(r) = t.strip_prefix("<?") {
            match r.find("?>") {
                Some(i) => t = r[i + 2..].trim_start(),
                None => return false,
            }
        } else if let Some(r) = t.strip_prefix("<!--") {
            match r.find("-->") {
                Some(i) => t = r[i + 3..].trim_start(),
                None => return false,
            }
        } else {
            break;
        }
    }
    t.starts_with("<PP_INFO>") || t.starts_with("<PP_HEADER>")
}

struct Header<'a> {
    node: &'a Node,
}
impl Header<'_> {
    fn flag(&self, key: &str) -> Result<bool, UpfError> {
        match self.node.attr(key) {
            None => Ok(false),
            Some(s) => flag(s).ok_or_else(|| invalid(key, "invalid boolean")),
        }
    }
    fn text(&self, key: &str) -> Option<&str> {
        self.node.attr(key)
    }
    fn usize(&self, key: &str) -> Result<usize, UpfError> {
        self.node
            .attr(key)
            .ok_or_else(|| UpfError::Missing(format!("PP_HEADER/{key}")))?
            .trim()
            .parse()
            .map_err(|_| invalid(key, "not a nonnegative integer"))
    }
    fn f64_or(&self, key: &str, default: f64) -> Result<f64, UpfError> {
        match self.node.attr(key) {
            None => Ok(default),
            Some(s) => s
                .trim()
                .replace(['d', 'D'], "e")
                .parse()
                .map_err(|_| invalid(key, "not a number")),
        }
    }
}

fn has_gipaw_sections(root: &Node) -> bool {
    root.children.iter().any(|c| c.name.starts_with("PP_GIPAW"))
}

/// Header-level classification plus every named header rejection. Used by
/// `parse_upf_any_class` and by callers (CLI preflight) that need the class of
/// a file without validating its arrays.
pub fn pseudopotential_class(text: &str) -> Result<PseudopotentialClass, UpfError> {
    if looks_like_upf_v1(text) {
        return pseudopotential_class(&upf_v1_to_v2(text)?);
    }
    let root = tree(text)?;
    classify(&root)
}

fn classify(root: &Node) -> Result<PseudopotentialClass, UpfError> {
    let version = root
        .attr("version")
        .ok_or_else(|| UpfError::Missing("UPF/version".into()))?
        .trim();
    if !matches!(version, "2.0" | "2.0.0" | "2.0.1") {
        return Err(unsupported(UnsupportedFeature::UpfVersion(version.into())));
    }
    let h = Header {
        node: root.require("PP_HEADER")?,
    };
    if h.flag("has_so")? || root.child("PP_SPIN_ORB")?.is_some() {
        return Err(unsupported(UnsupportedFeature::SpinOrbit));
    }
    let relativistic = h.text("relativistic").unwrap_or("scalar").trim();
    if relativistic.eq_ignore_ascii_case("full") {
        return Err(unsupported(UnsupportedFeature::FullyRelativistic));
    }
    // GIPAW reconstruction data is ignored for USPP/PAW (recorded as
    // `gipaw_data_ignored`, change of 2026-12-01 for standard ld1 PAW output);
    // NC files keep the NC reader's rejection.
    let has_gipaw = h.flag("has_gipaw")? || has_gipaw_sections(root);
    let paw_as_gipaw = h.flag("paw_as_gipaw")?;
    if h.flag("is_coulomb")? {
        return Err(unsupported(UnsupportedFeature::BareCoulomb));
    }
    let pseudo_type = h
        .text("pseudo_type")
        .ok_or_else(|| UpfError::Missing("PP_HEADER/pseudo_type".into()))?
        .trim()
        .to_ascii_uppercase();
    let us = h.flag("is_ultrasoft")?;
    let paw = h.flag("is_paw")?;
    let nonlocal = root.child("PP_NONLOCAL")?;
    let has_aug = match nonlocal {
        Some(n) => n.child("PP_AUGMENTATION")?.is_some(),
        None => false,
    };
    let has_paw = root.child("PP_PAW")?.is_some();
    let has_full = root.child("PP_FULL_WFC")?.is_some();
    let inconsistent = |reason: &str| {
        Err(invalid(
            "PP_HEADER",
            &format!(
                "inconsistent class flags (pseudo_type={pseudo_type}, is_ultrasoft={us}, is_paw={paw}): {reason}"
            ),
        ))
    };
    match pseudo_type.as_str() {
        "PAW" => {
            if !paw {
                return inconsistent("pseudo_type PAW requires is_paw = true");
            }
            if !has_aug || !has_paw || !has_full {
                return inconsistent("PAW requires PP_AUGMENTATION, PP_PAW and PP_FULL_WFC");
            }
            Ok(PseudopotentialClass::Paw)
        }
        "US" | "USPP" => {
            if paw || !us {
                return inconsistent("ultrasoft requires is_ultrasoft = true and is_paw = false");
            }
            if !has_aug {
                return inconsistent("ultrasoft requires PP_AUGMENTATION");
            }
            if has_paw {
                return inconsistent("ultrasoft must not contain PP_PAW");
            }
            Ok(PseudopotentialClass::Ultrasoft)
        }
        _ => {
            if paw || us || has_aug || has_paw {
                return inconsistent(
                    "augmentation flags or sections in a non-USPP/PAW pseudo_type",
                );
            }
            if has_gipaw {
                return Err(unsupported(UnsupportedFeature::Gipaw));
            }
            if paw_as_gipaw {
                return Err(unsupported(UnsupportedFeature::PawAsGipaw));
            }
            Ok(PseudopotentialClass::NormConserving)
        }
    }
}

/// Read any supported UPF v2 class (USPP-S1). Norm-conserving files are
/// delegated to `parse_upf` (bit-identical result, `class() ==
/// NormConserving`); ultrasoft and PAW files are read natively. Unsupported
/// capabilities fail with `UpfError::UnsupportedFeature`.
///
/// Engine entry points keep calling `parse_upf`, which rejects USPP/PAW, so an
/// augmented dataset can never reach an NC calculation through them.
pub fn parse_upf_any_class(text: &str) -> Result<Pseudopotential, UpfError> {
    if looks_like_upf_v1(text) {
        // UPF v1 (NC or USPP): read into the equivalent v2 document.
        return parse_upf_any_class(&upf_v1_to_v2(text)?);
    }
    let root = tree(text)?;
    match classify(&root)? {
        PseudopotentialClass::NormConserving => crate::parser::parse_upf(text),
        class => parse_augmented(&root, class),
    }
}

/// `parse_upf_any_class` on a file's contents.
pub fn from_file_any_class(path: impl AsRef<std::path::Path>) -> Result<Pseudopotential, UpfError> {
    parse_upf_any_class(&std::fs::read_to_string(path)?)
}

fn ha(v: f64) -> f64 {
    Hartree::from(Rydberg(v)).0
}

/// Nominal `units` of each section; any other explicit value is rejected.
fn check_units(node: &Node) -> Result<(), UpfError> {
    if let Some(unit) = node.attr("units") {
        let base = node.name.split('.').next().unwrap_or("");
        let expected = match base {
            "PP_LOCAL" | "PP_DIJ" | "PP_AE_VLOC" | "PP_AEVLOC" => "Ry",
            "PP_R" | "PP_RAB" => "Bohr",
            "PP_NLCC" | "PP_AE_NLCC" | "PP_AE_RHO_ATC" | "PP_PS_RHO_ATC" => "Bohr^-3",
            "PP_BETA" => "Bohr^-1/2",
            _ => "",
        };
        if unit.trim() != expected {
            return Err(unsupported(UnsupportedFeature::Units {
                section: node.name.clone(),
                units: unit.into(),
            }));
        }
    }
    node.children.iter().try_for_each(check_units)
}

fn numbered(name: &str, prefix: &str) -> Option<Vec<usize>> {
    let rest = name.strip_prefix(prefix)?;
    rest.split('.')
        .map(|p| p.parse::<usize>().ok())
        .collect::<Option<Vec<_>>>()
}

/// Exact-length mesh array.
fn mesh_array(node: &Node, n: usize) -> Result<Vec<f64>, UpfError> {
    let v = node.numbers()?;
    if v.len() != n {
        return Err(invalid(&node.name, "length differs from mesh_size"));
    }
    Ok(v)
}

/// A prefix of at most `n` samples, zero-padded to `n`.
fn padded_array(node: &Node, n: usize) -> Result<Vec<f64>, UpfError> {
    let mut v = node.numbers()?;
    if v.is_empty() || v.len() > n {
        return Err(invalid(&node.name, "empty or longer than mesh_size"));
    }
    v.resize(n, 0.0);
    Ok(v)
}

fn support(values: &[f64]) -> usize {
    values.iter().rposition(|&x| x != 0.0).map_or(0, |i| i + 1)
}

fn allowed_l(li: usize, lj: usize) -> impl Iterator<Item = usize> {
    (li.abs_diff(lj)..=li + lj).step_by(2)
}

/// `r^(L+2) * sum_k c_k r^(2k)`, evaluated as Horner in r^2 (highest k first)
/// times r^(L+2) formed by repeated multiplication. The Python oracle uses the
/// same operation order, so both give the same IEEE result.
fn inner_polynomial(c: &[f64], l: usize, r: f64) -> f64 {
    let r2 = r * r;
    let mut p = 0.0;
    for &ck in c.iter().rev() {
        p = p * r2 + ck;
    }
    let mut rl = 1.0;
    for _ in 0..l + 2 {
        rl *= r;
    }
    p * rl
}

fn integrate_prefix(mesh: &RadialMesh, values: &[f64], n: usize) -> Result<f64, UpfError> {
    mesh.integrate_prefix(&values[..n])
        .map_err(|e| invalid("radial integral", &e.to_string()))
}

fn parse_augmented(root: &Node, class: PseudopotentialClass) -> Result<Pseudopotential, UpfError> {
    // Fail closed on every section the reader does not interpret.
    for c in &root.children {
        match c.name.as_str() {
            "PP_INFO" | "PP_HEADER" | "PP_MESH" | "PP_NLCC" | "PP_LOCAL" | "PP_NONLOCAL"
            | "PP_PSWFC" | "PP_FULL_WFC" | "PP_RHOATOM" | "PP_PAW" => (),
            // GIPAW reconstruction data: not used by BAANDI, recorded as ignored.
            name if name.starts_with("PP_GIPAW") => (),
            other => return Err(unsupported(UnsupportedFeature::Section(other.into()))),
        }
    }
    check_units(root)?;
    let hn = root.require("PP_HEADER")?;
    let h = Header { node: hn };
    let relativistic = h
        .text("relativistic")
        .unwrap_or("scalar")
        .trim()
        .to_string();
    if !matches!(relativistic.as_str(), "scalar" | "nonrelativistic" | "no") {
        return Err(invalid(
            "relativistic",
            "expected scalar, nonrelativistic or no",
        ));
    }
    let element = h
        .text("element")
        .ok_or_else(|| UpfError::Missing("PP_HEADER/element".into()))?
        .trim()
        .to_string();
    if element.is_empty() || element.len() > 2 || !element.bytes().all(|b| b.is_ascii_alphabetic())
    {
        return Err(invalid("element", "expected one element symbol"));
    }
    let z_valence = h.f64_or("z_valence", f64::NAN)?;
    if !z_valence.is_finite() || z_valence <= 0.0 {
        return Err(invalid("z_valence", "must be finite and positive"));
    }
    let functional = h
        .text("functional")
        .ok_or_else(|| UpfError::Missing("PP_HEADER/functional".into()))?
        .to_string();
    if functional.trim().is_empty() {
        return Err(invalid("functional", "empty label"));
    }
    let n = h.usize("mesh_size")?;
    let np = h.usize("number_of_proj")?;
    let nwfc = h.usize("number_of_wfc")?;
    let l_max = h.usize("l_max")?;
    if n < 2 || n > root_text_bound(root) {
        return Err(invalid("mesh_size", "out of range"));
    }

    // Mesh.
    let mesh_node = root.require("PP_MESH")?;
    for c in &mesh_node.children {
        if !matches!(c.name.as_str(), "PP_R" | "PP_RAB") {
            return Err(unsupported(UnsupportedFeature::Section(c.name.clone())));
        }
    }
    if let Some(m) = mesh_node.attr("mesh")
        && m.trim().parse::<usize>().ok() != Some(n)
    {
        return Err(invalid("PP_MESH/mesh", "count mismatch"));
    }
    let r = mesh_array(mesh_node.require("PP_R")?, n)?;
    let rab = mesh_array(mesh_node.require("PP_RAB")?, n)?;
    let mesh =
        RadialMesh::new(r.clone(), rab.clone()).map_err(|e| invalid("mesh", &e.to_string()))?;

    let local_ry = mesh_array(root.require("PP_LOCAL")?, n)?;
    let rhoatom = match root.child("PP_RHOATOM")? {
        Some(node) => mesh_array(node, n)?,
        None => vec![0.0; n],
    };

    // Nonlocal part.
    let nl = root.require("PP_NONLOCAL")?;
    let mut beta_nodes = Vec::new();
    for c in &nl.children {
        if numbered(&c.name, "PP_BETA.").is_some_and(|v| v.len() == 1) {
            beta_nodes.push(c);
        } else if !matches!(c.name.as_str(), "PP_DIJ" | "PP_AUGMENTATION") {
            return Err(unsupported(UnsupportedFeature::Section(c.name.clone())));
        }
    }
    if beta_nodes.len() != np {
        return Err(invalid("number_of_proj", "count mismatch"));
    }
    // (l, samples, declared one-based cutoff index); the projectors are built
    // once the augmentation sphere is known (see "Projector support" below).
    let mut beta_inputs: Vec<(usize, Vec<f64>, usize)> = Vec::with_capacity(np);
    let mut raw_betas = Vec::with_capacity(np);
    for (i, b) in beta_nodes.iter().enumerate() {
        let index = numbered(&b.name, "PP_BETA.").unwrap()[0];
        if index != i + 1
            || b.attr("index")
                .is_some_and(|v| v.trim().parse::<usize>().ok() != Some(index))
        {
            return Err(invalid(
                "PP_BETA/index",
                "expected consecutive one-based indices",
            ));
        }
        let l: usize = b
            .attr("angular_momentum")
            .ok_or_else(|| UpfError::Missing(format!("{}/angular_momentum", b.name)))?
            .trim()
            .parse()
            .map_err(|_| invalid("PP_BETA/angular_momentum", "not an integer"))?;
        if l > MAX_PROJECTOR_L {
            return Err(unsupported(UnsupportedFeature::ProjectorAngularMomentum(l)));
        }
        if l > l_max {
            return Err(invalid("l_max", "smaller than projector l"));
        }
        let values = b.numbers()?;
        let radius = match b.attr("cutoff_radius") {
            Some(s) => {
                let x: f64 = s
                    .trim()
                    .parse()
                    .map_err(|_| invalid("PP_BETA/cutoff_radius", "not a number"))?;
                if !x.is_finite() || x < 0.0 {
                    return Err(invalid(
                        "PP_BETA/cutoff_radius",
                        "must be finite and nonnegative",
                    ));
                }
                Some(x)
            }
            None => None,
        };
        let cutoff: usize = match b.attr("cutoff_radius_index") {
            Some(s) => s
                .trim()
                .parse()
                .map_err(|_| invalid("cutoff_radius_index", "not an integer"))?,
            None => {
                let x =
                    radius.ok_or_else(|| UpfError::Missing(format!("{}/cutoff_radius", b.name)))?;
                mesh.r().partition_point(|&r| r <= x)
            }
        };
        if cutoff == 0 || cutoff > n || (values.len() != cutoff && values.len() != n) {
            return Err(invalid(
                "cutoff_radius_index",
                "inconsistent projector length",
            ));
        }
        let ultrasoft_cutoff_radius = match b.attr("ultrasoft_cutoff_radius") {
            Some(s) => Some(
                s.trim()
                    .parse::<f64>()
                    .map_err(|_| invalid("ultrasoft_cutoff_radius", "not a number"))?,
            ),
            None => None,
        };
        raw_betas.push(um::PpBeta {
            index,
            angular_momentum: l,
            cutoff_radius: radius.unwrap_or(0.0),
            ultrasoft_cutoff_radius,
            values: values.clone(),
        });
        beta_inputs.push((l, values, cutoff));
    }
    let ls: Vec<usize> = beta_inputs.iter().map(|b| b.0).collect();
    let dij_ry = match nl.child("PP_DIJ")? {
        Some(d) => d.numbers()?,
        None if np == 0 => Vec::new(),
        None => return Err(UpfError::Missing("PP_DIJ".into())),
    };
    if dij_ry.len() != np * np {
        return Err(invalid("PP_DIJ", "dimension mismatch"));
    }
    let dij: Vec<f64> = dij_ry.iter().map(|&v| ha(v)).collect();
    for i in 0..np {
        for j in 0..np {
            if (dij[i * np + j] - dij[j * np + i]).abs() > SYMMETRY_TOLERANCE {
                return Err(UpfError::NonSymmetricD);
            }
            if ls[i] != ls[j] && dij[i * np + j] != 0.0 {
                return Err(invalid(
                    "PP_DIJ",
                    "coupling between different angular momenta",
                ));
            }
        }
    }

    // Core densities.
    let core_correction = h.flag("core_correction")?;
    let ps_core_alias = match root.child("PP_PAW")? {
        Some(p) => p.child("PP_PS_RHO_ATC")?,
        None => None,
    };
    let ps_core = match (root.child("PP_NLCC")?, ps_core_alias) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "PP_NLCC",
                "both PP_NLCC and PP_PAW/PP_PS_RHO_ATC present",
            ));
        }
        (Some(c), None) | (None, Some(c)) => Some(mesh_array(c, n)?),
        (None, None) => None,
    };
    if core_correction != ps_core.is_some() {
        return Err(invalid(
            "PP_NLCC",
            "core_correction and core section disagree",
        ));
    }

    // Atomic pseudo-wavefunctions.
    let mut atomic = None;
    let mut raw_chi = Vec::new();
    if let Some(ps) = root.child("PP_PSWFC")? {
        let mut list = Vec::new();
        for (i, c) in ps.children.iter().enumerate() {
            if numbered(&c.name, "PP_CHI.") != Some(vec![i + 1]) {
                return Err(unsupported(UnsupportedFeature::Section(c.name.clone())));
            }
            let l: usize = c
                .attr("l")
                .ok_or_else(|| UpfError::Missing(format!("{}/l", c.name)))?
                .trim()
                .parse()
                .map_err(|_| invalid("PP_CHI/l", "expected nonnegative integer"))?;
            let occupation = match c.attr("occupation") {
                Some(s) => {
                    let x: f64 = s
                        .trim()
                        .parse()
                        .map_err(|_| invalid("PP_CHI/occupation", "not a number"))?;
                    if !x.is_finite() || x < 0.0 {
                        return Err(invalid("PP_PSWFC", "invalid occupation"));
                    }
                    Some(x)
                }
                None => None,
            };
            let values = mesh_array(c, n)?;
            raw_chi.push((
                i,
                um::PpWavefunction {
                    label: c.attr("label").unwrap_or("").to_string(),
                    l,
                    occupation,
                    values: values.clone(),
                },
            ));
            list.push(AtomicWavefunction {
                l,
                occupation,
                label: c.attr("label").map(str::to_string),
                radial_times_r: values,
            });
        }
        atomic = Some(list);
    }
    if atomic.as_ref().map_or(0, Vec::len) != nwfc {
        return Err(invalid("number_of_wfc", "count mismatch"));
    }

    // Augmentation.
    let aug_node = nl.require("PP_AUGMENTATION")?;
    let mut augmentation = augmentation(aug_node, &mesh, &ls, class)?;
    augmentation.gipaw_data_ignored =
        h.flag("has_gipaw")? || h.flag("paw_as_gipaw")? || has_gipaw_sections(root);

    // Full wavefunctions (PAW: required; USPP: read when present).
    let full = match root.child("PP_FULL_WFC")? {
        Some(f) => Some(full_wavefunctions(f, &ls, n)?),
        None => None,
    };
    let paw = if class == PseudopotentialClass::Paw {
        let full = full.ok_or_else(|| UpfError::Missing("PP_FULL_WFC".into()))?;
        let match_radius = raw_betas
            .iter()
            .filter_map(|b| b.ultrasoft_cutoff_radius)
            .fold(0.0_f64, f64::max);
        Some(Box::new(paw_data(
            root.require("PP_PAW")?,
            aug_node,
            &augmentation,
            full,
            ps_core.clone(),
            &mesh,
            &ls,
            match_radius,
        )?))
    } else {
        augmentation.full_wavefunctions = full;
        None
    };

    // Projector support of augmented datasets (DEF-BAANDI-003, ADR 0067
    // amendment 2026-12-07). All projectors of a species share one radial
    // endpoint: the largest cutoff_radius_index over the species'
    // projectors, and for PAW also the augmentation index cutoff_r_index
    // when that is larger. Every projector keeps its stored samples up to
    // that common endpoint, including samples beyond its own declared
    // index, and trailing exact zeros are kept so that all projectors are
    // integrated over the same interval (a shorter interval would change the
    // quadrature weights near its end). Samples a generator writes beyond
    // the common endpoint (ld1 leaves nonzero values there) are excluded.
    // `largest_tail_magnitude` still reports the largest sample beyond each
    // projector's own declared index. The NC reader keeps its
    // full-stored-support rule (G7B-UPF-FULL-SUPPORT) unchanged.
    let common_endpoint = beta_inputs.iter().map(|b| b.2).max().unwrap_or(0);
    let common_endpoint = match &paw {
        Some(w) => common_endpoint.max(w.iraug),
        None => common_endpoint,
    }
    .min(n);
    let projectors: Vec<Projector> = beta_inputs
        .iter()
        .map(|(l, values, declared)| {
            Projector::from_samples_within(*l, values, *declared, common_endpoint)
        })
        .collect();

    // NC-shaped compatibility model in UPF units (see `Pseudopotential::raw`).
    let a = |k: &str| h.text(k).unwrap_or("").to_string();
    let raw = um::UpfData {
        version: root.attr("version").unwrap_or("").trim().to_string(),
        info: None,
        header: um::PpHeader {
            generated: a("generated"),
            author: a("author"),
            date: a("date"),
            comment: a("comment"),
            element: element.clone(),
            pseudo_type: a("pseudo_type").trim().to_string(),
            relativistic: relativistic.clone(),
            is_ultrasoft: a("is_ultrasoft").trim().to_string(),
            is_paw: a("is_paw").trim().to_string(),
            is_coulomb: a("is_coulomb").trim().to_string(),
            has_so: a("has_so").trim().to_string(),
            has_wfc: a("has_wfc").trim().to_string(),
            has_gipaw: a("has_gipaw").trim().to_string(),
            core_correction: a("core_correction").trim().to_string(),
            z_valence,
            total_psenergy: h.f64_or("total_psenergy", 0.0)?,
            wfc_cutoff: h.f64_or("wfc_cutoff", 0.0)?,
            rho_cutoff: h.f64_or("rho_cutoff", 0.0)?,
            l_max,
            l_max_rho: h.f64_or("l_max_rho", 0.0)? as usize,
            l_local: h.f64_or("l_local", -1.0)? as isize,
            mesh_size: n,
            number_of_wfc: nwfc,
            number_of_proj: np,
        },
        mesh: um::PpMesh {
            dx: mesh_node
                .attr("dx")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0.0),
            mesh: n,
            xmin: mesh_node
                .attr("xmin")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0.0),
            rmax: mesh_node
                .attr("rmax")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0.0),
            zmesh: mesh_node
                .attr("zmesh")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0.0),
            r: um::NumericArray { values: r },
            rab: um::NumericArray { values: rab },
        },
        nlcc: ps_core.map(|values| um::NumericArray { values }),
        local: um::NumericArray {
            values: local_ry.clone(),
        },
        semilocal: None,
        nonlocal: um::PpNonlocal {
            betas: raw_betas
                .into_iter()
                .map(|b| match b.index {
                    1 => um::PpBetaNode::Beta1(b),
                    2 => um::PpBetaNode::Beta2(b),
                    _ => um::PpBetaNode::Beta3(b),
                })
                .collect(),
            dij: um::PpDij { values: dij_ry },
        },
        pswfc: atomic.as_ref().map(|_| um::PpPseudoWavefunctions {
            orbitals: raw_chi
                .into_iter()
                .map(|(i, w)| match i {
                    0 => um::PpChiNode::Chi1(w),
                    1 => um::PpChiNode::Chi2(w),
                    _ => um::PpChiNode::Chi3(w),
                })
                .collect(),
        }),
        full_wfc: None,
        rhoatom: um::NumericArray { values: rhoatom },
        paw: None,
        gipaw: None,
    };
    Ok(Pseudopotential::from_parts(Parts {
        element,
        z_valence,
        functional,
        mesh,
        local: local_ry.iter().map(|&v| ha(v)).collect(),
        projectors,
        atomic_wavefunctions: atomic,
        dij,
        raw,
        class,
        augmentation: Some(Box::new(augmentation)),
        paw,
    }))
}

/// Upper bound on any declared count: the number of characters in the
/// document's numeric text, so a forged mesh_size cannot force a huge allocation.
fn root_text_bound(root: &Node) -> usize {
    fn walk(n: &Node) -> usize {
        n.text.len() + n.children.iter().map(walk).sum::<usize>()
    }
    walk(root)
}

fn augmentation(
    node: &Node,
    mesh: &RadialMesh,
    ls: &[usize],
    class: PseudopotentialClass,
) -> Result<AugmentationData, UpfError> {
    let np = ls.len();
    let n = mesh.r().len();
    let q_with_l = flag(
        node.attr("q_with_l")
            .ok_or_else(|| UpfError::Missing("PP_AUGMENTATION/q_with_l".into()))?,
    )
    .ok_or_else(|| invalid("q_with_l", "invalid boolean"))?;
    let int_attr = |key: &str| -> Result<Option<usize>, UpfError> {
        node.attr(key)
            .map(|s| {
                s.trim()
                    .parse::<usize>()
                    .map_err(|_| invalid(key, "not a nonnegative integer"))
            })
            .transpose()
    };
    let nqf = int_attr("nqf")?.unwrap_or(0);
    let lmax = ls.iter().copied().max().unwrap_or(0);
    let needed = 2 * lmax + 1;
    let nqlc = int_attr("nqlc")?.unwrap_or(needed);
    if nqlc < needed || nqlc > MAX_AUGMENTATION_L + 1 {
        return Err(invalid(
            "nqlc",
            &format!("expected {needed} <= nqlc <= {}", MAX_AUGMENTATION_L + 1),
        ));
    }
    let shape = AugmentationShape::parse(node.attr("shape"))?;
    let augmentation_epsilon = node
        .attr("augmentation_epsilon")
        .map(|s| {
            s.trim()
                .replace(['d', 'D'], "e")
                .parse::<f64>()
                .map_err(|_| invalid("augmentation_epsilon", "not a number"))
        })
        .transpose()?;

    // Children: fail closed on anything not interpreted.
    for c in &node.children {
        let known = matches!(
            c.name.as_str(),
            "PP_Q" | "PP_MULTIPOLES" | "PP_QFCOEF" | "PP_RINNER"
        ) || (q_with_l && numbered(&c.name, "PP_QIJL.").is_some_and(|v| v.len() == 3))
            || (!q_with_l && numbered(&c.name, "PP_QIJ.").is_some_and(|v| v.len() == 2));
        if !known {
            return Err(unsupported(UnsupportedFeature::Section(c.name.clone())));
        }
    }
    if class == PseudopotentialClass::Ultrasoft && node.child("PP_MULTIPOLES")?.is_some() {
        return Err(invalid("PP_MULTIPOLES", "present in an ultrasoft file"));
    }

    let q = node.require("PP_Q")?.numbers()?;
    if q.len() != np * np {
        return Err(invalid("PP_Q", "dimension mismatch"));
    }
    for i in 0..np {
        for j in 0..np {
            if (q[i * np + j] - q[j * np + i]).abs() > SYMMETRY_TOLERANCE {
                return Err(invalid("PP_Q", "not symmetric within 1e-12"));
            }
            if ls[i] != ls[j] && q[i * np + j] != 0.0 {
                return Err(invalid("PP_Q", "nonzero between different angular momenta"));
            }
        }
    }
    let (r_inner, qfcoef) = if nqf > 0 {
        let r_inner = node.require("PP_RINNER")?.numbers()?;
        if r_inner.len() != nqlc || r_inner.iter().any(|&x| x < 0.0) {
            return Err(invalid("PP_RINNER", "expected nqlc nonnegative radii"));
        }
        let qfcoef = node.require("PP_QFCOEF")?.numbers()?;
        if qfcoef.len() != nqf * nqlc * np * np {
            return Err(invalid("PP_QFCOEF", "expected nqf*nqlc*np*np coefficients"));
        }
        (r_inner, qfcoef)
    } else {
        if node.child("PP_RINNER")?.is_some() || node.child("PP_QFCOEF")?.is_some() {
            return Err(invalid("PP_QFCOEF", "present with nqf = 0"));
        }
        (Vec::new(), Vec::new())
    };
    let multipoles = node
        .child("PP_MULTIPOLES")?
        .map(Node::numbers)
        .transpose()?;

    // Raw radial functions keyed by (i, j, L) (q_with_l) or (i, j) (legacy).
    let mut raw: BTreeMap<(usize, usize, usize), Vec<f64>> = BTreeMap::new();
    for c in &node.children {
        let (key, want) = if q_with_l {
            let Some(v) = numbered(&c.name, "PP_QIJL.") else {
                continue;
            };
            ((v[0], v[1], v[2]), c.attr("angular_momentum"))
        } else {
            let Some(v) = numbered(&c.name, "PP_QIJ.") else {
                continue;
            };
            ((v[0], v[1], 0), None)
        };
        let (i, j, l) = key;
        if i == 0 || j == 0 || i > j || j > np {
            return Err(invalid(&c.name, "pair index out of range or not i <= j"));
        }
        for (attr, value) in [("first_index", i), ("second_index", j)] {
            if c.attr(attr)
                .is_some_and(|s| s.trim().parse::<usize>().ok() != Some(value))
            {
                return Err(invalid(&c.name, &format!("{attr} disagrees with tag")));
            }
        }
        if want.is_some_and(|s| s.trim().parse::<usize>().ok() != Some(l)) {
            return Err(invalid(&c.name, "angular_momentum disagrees with tag"));
        }
        if q_with_l && !allowed_l(ls[i - 1], ls[j - 1]).any(|x| x == l) {
            return Err(invalid(
                &c.name,
                "angular momentum forbidden by selection rules",
            ));
        }
        if raw.insert((i - 1, j - 1, l), padded_array(c, n)?).is_some() {
            return Err(invalid(&c.name, "duplicate section"));
        }
    }

    let mut qfuncl = Vec::new();
    let mut join = 0.0_f64;
    for i in 0..np {
        for j in i..np {
            for l in allowed_l(ls[i], ls[j]) {
                let key = if q_with_l { (i, j, l) } else { (i, j, 0) };
                let source = raw.get(&key).ok_or_else(|| {
                    UpfError::Missing(if q_with_l {
                        format!("PP_QIJL.{}.{}.{l}", i + 1, j + 1)
                    } else {
                        format!("PP_QIJ.{}.{}", i + 1, j + 1)
                    })
                })?;
                let mut values = source.clone();
                if nqf > 0 && r_inner[l] > 0.0 {
                    let base = nqf * (l + nqlc * (i + np * j));
                    let c = &qfcoef[base..base + nqf];
                    for (k, &rk) in mesh.r().iter().enumerate() {
                        if rk < r_inner[l] {
                            values[k] = inner_polynomial(c, l, rk);
                        } else {
                            join = join.max((inner_polynomial(c, l, rk) - values[k]).abs());
                            break;
                        }
                    }
                }
                let effective_support_index = support(&values);
                qfuncl.push(AugmentationChannel {
                    i,
                    j,
                    l,
                    values,
                    effective_support_index,
                });
            }
        }
    }
    if raw.len()
        != if q_with_l {
            qfuncl.len()
        } else {
            np * (np + 1) / 2
        }
    {
        return Err(invalid("PP_AUGMENTATION", "unexpected Q function count"));
    }
    let mut defect = 0.0_f64;
    for c in qfuncl.iter().filter(|c| c.l == 0 && ls[c.i] == ls[c.j]) {
        let integral = mesh
            .integrate(&c.values)
            .map_err(|e| invalid("PP_QIJ", &e.to_string()))?;
        defect = defect.max((q[c.i * np + c.j] - integral).abs());
    }
    if !defect.is_finite() || defect > Q_INTEGRAL_CORRUPT_LIMIT {
        return Err(UpfError::CorruptAugmentation { defect });
    }
    let monopole_defect_warning = (defect > Q_INTEGRAL_TOLERANCE).then_some(defect);
    Ok(AugmentationData {
        q_with_l,
        nqf,
        nqlc,
        shape,
        q_integrals: q,
        r_inner,
        qfcoef,
        qfuncl,
        multipoles,
        augmentation_epsilon,
        max_q_integral_defect: defect,
        max_inner_join_defect: join,
        full_wavefunctions: None,
        gipaw_data_ignored: false,
        monopole_defect_warning,
    })
}

fn full_wavefunctions(node: &Node, ls: &[usize], n: usize) -> Result<FullWavefunctions, UpfError> {
    let np = ls.len();
    let mut ae = vec![None; np];
    let mut ps = vec![None; np];
    let mut labels = vec![None; np];
    for c in &node.children {
        if numbered(&c.name, "PP_AEWFC_REL.").is_some() {
            return Err(unsupported(UnsupportedFeature::FullyRelativistic));
        }
        let (slot, index) = if let Some(v) = numbered(&c.name, "PP_AEWFC.") {
            (&mut ae, v)
        } else if let Some(v) = numbered(&c.name, "PP_PSWFC.") {
            (&mut ps, v)
        } else {
            return Err(unsupported(UnsupportedFeature::Section(c.name.clone())));
        };
        if index.len() != 1 || index[0] == 0 || index[0] > np {
            return Err(invalid(&c.name, "index out of range"));
        }
        let i = index[0] - 1;
        if c.attr("index")
            .is_some_and(|s| s.trim().parse::<usize>().ok() != Some(i + 1))
        {
            return Err(invalid(&c.name, "index disagrees with tag"));
        }
        if c.attr("l")
            .is_some_and(|s| s.trim().parse::<usize>().ok() != Some(ls[i]))
        {
            return Err(invalid(&c.name, "l differs from the projector"));
        }
        if slot[i].is_some() {
            return Err(invalid(&c.name, "duplicate section"));
        }
        slot[i] = Some(padded_array(c, n)?);
        if labels[i].is_none() {
            labels[i] = c.attr("label").map(|s| s.trim().to_string());
        }
    }
    let collect = |v: Vec<Option<Vec<f64>>>, what: &str| {
        v.into_iter()
            .enumerate()
            .map(|(i, x)| x.ok_or_else(|| UpfError::Missing(format!("{what}.{}", i + 1))))
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(FullWavefunctions {
        l: ls.to_vec(),
        labels,
        ae: collect(ae, "PP_AEWFC")?,
        ps: collect(ps, "PP_PSWFC")?,
    })
}

// Private assembly step; the inputs are the already validated parts.
#[allow(clippy::too_many_arguments)]
fn paw_data(
    node: &Node,
    aug_node: &Node,
    aug: &AugmentationData,
    wavefunctions: FullWavefunctions,
    ps_core_density: Option<Vec<f64>>,
    mesh: &RadialMesh,
    ls: &[usize],
    match_radius: f64,
) -> Result<PawData, UpfError> {
    let np = ls.len();
    let n = mesh.r().len();
    for c in &node.children {
        if !matches!(
            c.name.as_str(),
            "PP_OCCUPATIONS"
                | "PP_AE_NLCC"
                | "PP_AE_RHO_ATC"
                | "PP_AE_VLOC"
                | "PP_AEVLOC"
                | "PP_PS_RHO_ATC"
        ) {
            return Err(unsupported(UnsupportedFeature::Section(c.name.clone())));
        }
    }
    let core_energy_ha = node
        .attr("core_energy")
        .map(|s| {
            s.trim()
                .replace(['d', 'D'], "e")
                .parse::<f64>()
                .map(ha)
                .map_err(|_| invalid("PP_PAW/core_energy", "not a number"))
        })
        .transpose()?;
    if core_energy_ha.is_some_and(|x| !x.is_finite()) {
        return Err(invalid("PP_PAW/core_energy", "non-finite"));
    }
    let raug_bohr: f64 = aug_node
        .attr_any(&["cutoff_r", "raug"])
        .ok_or_else(|| UpfError::Missing("PP_AUGMENTATION/cutoff_r".into()))?
        .trim()
        .replace(['d', 'D'], "e")
        .parse()
        .map_err(|_| invalid("PP_AUGMENTATION/cutoff_r", "not a number"))?;
    let iraug: usize = aug_node
        .attr_any(&["cutoff_r_index", "iraug"])
        .ok_or_else(|| UpfError::Missing("PP_AUGMENTATION/cutoff_r_index".into()))?
        .trim()
        .parse()
        .map_err(|_| invalid("PP_AUGMENTATION/cutoff_r_index", "not an integer"))?;
    if iraug < 2 || iraug > n {
        return Err(invalid(
            "PP_AUGMENTATION/cutoff_r_index",
            "outside the mesh",
        ));
    }
    // ld1 writes cutoff_r = -1 ("not given"); the radius is then the mesh point
    // of the one-based cutoff_r_index (UPF indices are one-based throughout).
    let raug_from_index = raug_bohr < 0.0;
    let raug_bohr = if raug_from_index {
        mesh.r()[iraug - 1]
    } else {
        raug_bohr
    };
    if !raug_bohr.is_finite() || raug_bohr <= 0.0 {
        return Err(invalid(
            "PP_AUGMENTATION/cutoff_r",
            "must be positive (or negative = use cutoff_r_index)",
        ));
    }
    if !match_radius.is_finite() || match_radius < 0.0 {
        return Err(invalid(
            "PP_BETA/ultrasoft_cutoff_radius",
            "must be finite and nonnegative",
        ));
    }
    let lmax_aug = match aug_node.attr_any(&["l_max_aug", "lmax_aug"]) {
        Some(s) => s
            .trim()
            .parse::<usize>()
            .map_err(|_| invalid("PP_AUGMENTATION/l_max_aug", "not an integer"))?,
        None => aug.max_l(),
    };
    if lmax_aug > MAX_AUGMENTATION_L || lmax_aug < aug.max_l() {
        return Err(invalid("PP_AUGMENTATION/l_max_aug", "outside [max L, 6]"));
    }
    if let Some(m) = &aug.multipoles
        && m.len() != np * np * (lmax_aug + 1)
    {
        return Err(invalid(
            "PP_MULTIPOLES",
            "expected np*np*(l_max_aug+1) values",
        ));
    }
    let ae_core_density = mesh_array(
        node.child_any(&["PP_AE_NLCC", "PP_AE_RHO_ATC"])?
            .ok_or_else(|| UpfError::Missing("PP_PAW/PP_AE_NLCC".into()))?,
        n,
    )?;
    let ae_vloc_ha = node
        .child_any(&["PP_AE_VLOC", "PP_AEVLOC"])?
        .map(|c| mesh_array(c, n).map(|v| v.into_iter().map(ha).collect::<Vec<_>>()))
        .transpose()?;
    let occupations = node
        .child("PP_OCCUPATIONS")?
        .ok_or_else(|| UpfError::Missing("PP_PAW/PP_OCCUPATIONS".into()))?
        .numbers()?;
    if occupations.len() != np {
        return Err(invalid(
            "PP_OCCUPATIONS",
            "expected one value per projector",
        ));
    }
    let r = mesh.r();
    let four_pi = 4.0 * std::f64::consts::PI;
    let core_integrand: Vec<f64> = r
        .iter()
        .zip(&ae_core_density)
        .map(|(r, c)| four_pi * r * r * c)
        .collect();
    let ae_core_charge = mesh
        .integrate(&core_integrand)
        .map_err(|e| invalid("PP_AE_NLCC", &e.to_string()))?;

    let (ae, ps) = (&wavefunctions.ae, &wavefunctions.ps);
    let tail_check_radius_bohr = raug_bohr.max(match_radius);
    // Integration prefix: every point up to and including the first one at or
    // beyond the tail radius.
    let n_int = (r.partition_point(|&x| x < tail_check_radius_bohr) + 1).clamp(2, n);
    let mut max_tail_defect = 0.0_f64;
    let mut ae_ps_support_index = 0;
    for i in 0..np {
        for k in 0..n {
            let d = (ae[i][k] - ps[i][k]).abs();
            if d > PAW_TAIL_TOLERANCE {
                ae_ps_support_index = ae_ps_support_index.max(k + 1);
            }
            if r[k] > tail_check_radius_bohr {
                max_tail_defect = max_tail_defect.max(d);
            }
        }
    }
    let q_support_index = aug
        .qfuncl
        .iter()
        .map(|c| c.effective_support_index)
        .max()
        .unwrap_or(0);
    if max_tail_defect > PAW_TAIL_TOLERANCE {
        return Err(invalid(
            "PP_FULL_WFC",
            &format!(
                "AE and PS partial waves differ by {max_tail_defect:e} beyond r_aug / rcutus = {tail_check_radius_bohr} Bohr (> {PAW_TAIL_TOLERANCE:e})"
            ),
        ));
    }
    let mut aug_multipoles = vec![0.0; np * np * (lmax_aug + 1)];
    let mut max_charge_defect = 0.0_f64;
    let mut max_multipole_defect = 0.0_f64;
    let mut buf = vec![0.0; n];
    for i in 0..np {
        for j in i..np {
            for l in 0..=lmax_aug {
                let allowed = allowed_l(ls[i], ls[j]).any(|x| x == l);
                if !allowed {
                    continue;
                }
                for k in 0..n_int {
                    let mut rl = 1.0;
                    for _ in 0..l {
                        rl *= r[k];
                    }
                    buf[k] = rl * (ae[i][k] * ae[j][k] - ps[i][k] * ps[j][k]);
                }
                let m = integrate_prefix(mesh, &buf, n_int)?;
                aug_multipoles[i + np * (j + np * l)] = m;
                aug_multipoles[j + np * (i + np * l)] = m;
                let c = aug
                    .channel(i, j, l)
                    .ok_or_else(|| UpfError::Missing("augmentation channel".into()))?;
                let moment: Vec<f64> = r
                    .iter()
                    .zip(&c.values)
                    .map(|(&rk, &q)| {
                        let mut rl = 1.0;
                        for _ in 0..l {
                            rl *= rk;
                        }
                        rl * q
                    })
                    .collect();
                let qm = mesh
                    .integrate(&moment)
                    .map_err(|e| invalid("PP_QIJL", &e.to_string()))?;
                max_multipole_defect = max_multipole_defect.max((m - qm).abs());
                if l == 0 && ls[i] == ls[j] {
                    max_charge_defect =
                        max_charge_defect.max((m - aug.q_integrals[i * np + j]).abs());
                }
            }
        }
    }
    if max_charge_defect > PAW_CHARGE_TOLERANCE {
        return Err(invalid(
            "PP_FULL_WFC",
            &format!(
                "partial-wave charge identity defect {max_charge_defect:e} > {PAW_CHARGE_TOLERANCE:e}"
            ),
        ));
    }
    Ok(PawData {
        data_format: node.attr("paw_data_format").map(|s| s.trim().to_string()),
        core_energy_ha,
        raug_bohr,
        iraug,
        raug_from_index,
        tail_check_radius_bohr,
        q_support_index,
        ae_ps_support_index,
        lmax_aug,
        wavefunctions,
        ae_core_density,
        ps_core_density,
        ae_core_charge,
        ae_vloc_ha,
        occupations,
        aug_multipoles,
        max_tail_defect,
        max_charge_defect,
        max_multipole_defect,
    })
}

/// Support prefix rounded up to an odd point count (when the mesh allows), so
/// the Simpson panels of the prefix coincide with those of the full mesh and
/// the dropped zeros contribute exactly nothing.
fn transform_length(c: &AugmentationChannel, n: usize) -> usize {
    let len = c.effective_support_index.max(3).min(n);
    if len.is_multiple_of(2) && len < n {
        len + 1
    } else {
        len
    }
}

impl Pseudopotential {
    /// `Q_ij^L(q) = 4 pi int Q_ij^L(r) j_L(q r) dr` (no r^2 factor: the UPF
    /// function already carries it), for zero-based projector indices in
    /// either order. `Q^{L=0}(0) = 4 pi q_ij`. Errors for NC datasets.
    pub fn augmentation_transform(
        &self,
        i: usize,
        j: usize,
        l: usize,
        q: f64,
    ) -> Result<f64, crate::radial::RadialError> {
        let c = self
            .augmentation()
            .and_then(|a| a.channel(i, j, l))
            .ok_or(crate::radial::RadialError::Argument("augmentation channel"))?;
        crate::radial::augmentation_transform(
            self.mesh(),
            l,
            &c.values[..transform_length(c, self.mesh().r().len())],
            q,
        )
    }
    /// `dQ_ij^L/dq = 4 pi int r Q_ij^L(r) j_L'(q r) dr`.
    pub fn augmentation_transform_slope(
        &self,
        i: usize,
        j: usize,
        l: usize,
        q: f64,
    ) -> Result<f64, crate::radial::RadialError> {
        let c = self
            .augmentation()
            .and_then(|a| a.channel(i, j, l))
            .ok_or(crate::radial::RadialError::Argument("augmentation channel"))?;
        crate::radial::augmentation_transform_slope(
            self.mesh(),
            l,
            &c.values[..transform_length(c, self.mesh().r().len())],
            q,
        )
    }
}

// ---------------------------------------------------------------- PP_INFO

fn is_entity(rest: &str) -> bool {
    let Some(end) = rest.find(';') else {
        return false;
    };
    let e = &rest[1..end];
    matches!(e, "amp" | "lt" | "gt" | "quot" | "apos")
        || e.strip_prefix("#x")
            .is_some_and(|h| !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit()))
        || e.strip_prefix('#')
            .is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()))
}

/// Make the free text of `PP_INFO` well-formed XML text (2026-12-01): real
/// generators write their input (`&input` namelists, `r < rc`) unescaped.
/// Inside `PP_INPUTFILE` every `<` and every `&` that does not start an entity
/// is escaped; elsewhere in `PP_INFO` a `&` that does not start an entity and
/// a `<` that cannot start markup (not followed by a letter, `_`, `/`, `!` or
/// `?`) are escaped. Well-formed input is returned unchanged (borrowed), so
/// every file the NC reader accepted before reads identically.
pub(crate) fn opaque_info(text: &str) -> std::borrow::Cow<'_, str> {
    let Some(start) = text.find("<PP_INFO") else {
        return text.into();
    };
    let Some(open_end) = text[start..].find('>').map(|i| start + i + 1) else {
        return text.into();
    };
    if text[start..open_end].ends_with("/>") {
        return text.into();
    }
    let Some(close) = text[open_end..].find("</PP_INFO>").map(|i| open_end + i) else {
        return text.into();
    };
    let body = &text[open_end..close];
    let mut out = String::with_capacity(body.len() + 16);
    let mut input_file = false;
    let mut i = 0;
    while i < body.len() {
        let rest = &body[i..];
        let c = rest.chars().next().unwrap();
        if input_file {
            if rest.starts_with("</PP_INPUTFILE>") {
                input_file = false;
                out.push_str("</PP_INPUTFILE>");
                i += "</PP_INPUTFILE>".len();
                continue;
            }
            match c {
                '<' => out.push_str("&lt;"),
                '&' if !is_entity(rest) => out.push_str("&amp;"),
                _ => out.push(c),
            }
        } else {
            if rest.starts_with("<PP_INPUTFILE>") {
                input_file = true;
                out.push_str("<PP_INPUTFILE>");
                i += "<PP_INPUTFILE>".len();
                continue;
            }
            match c {
                '&' if !is_entity(rest) => out.push_str("&amp;"),
                '<' if !rest[1..].chars().next().is_some_and(|n| {
                    n.is_ascii_alphabetic() || matches!(n, '_' | '/' | '!' | '?')
                }) =>
                {
                    out.push_str("&lt;")
                }
                _ => out.push(c),
            }
        }
        i += c.len_utf8();
    }
    if out == body {
        return text.into();
    }
    let mut s = String::with_capacity(text.len() + out.len() - body.len());
    s.push_str(&text[..open_end]);
    s.push_str(&out);
    s.push_str(&text[close..]);
    s.into()
}

// ---------------------------------------------------------------- UPF v1

/// Line cursor over the content of one UPF v1 section. Header-like lines are
/// read by their first `k` tokens (the rest is the generator's comment);
/// arrays are read as a stream of numeric tokens across lines.
struct V1Lines<'a> {
    lines: Vec<&'a str>,
    at: usize,
    section: &'static str,
}
impl<'a> V1Lines<'a> {
    fn new(text: &'a str, section: &'static str) -> Self {
        Self {
            lines: text.lines().collect(),
            at: 0,
            section,
        }
    }
    fn bad(&self, what: &str) -> UpfError {
        invalid(&format!("UPF v1 {}", self.section), what)
    }
    fn next_line(&mut self) -> Result<&'a str, UpfError> {
        while self.at < self.lines.len() {
            let l = self.lines[self.at];
            self.at += 1;
            if !l.trim().is_empty() {
                return Ok(l);
            }
        }
        Err(self.bad("unexpected end of section"))
    }
    fn head(&mut self, k: usize) -> Result<Vec<&'a str>, UpfError> {
        let line = self.next_line()?;
        let t: Vec<_> = line.split_whitespace().take(k).collect();
        if t.len() < k {
            return Err(self.bad(&format!("expected {k} values on line {line:?}")));
        }
        Ok(t)
    }
    fn numbers(&mut self, n: usize) -> Result<Vec<String>, UpfError> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let line = self.next_line()?;
            for t in line.split_whitespace() {
                if out.len() == n {
                    return Err(self.bad("array line runs past the expected count"));
                }
                number(t).map_err(|_| self.bad(&format!("invalid number {t:?}")))?;
                out.push(t.to_string());
            }
        }
        Ok(out)
    }
    fn tag(&mut self, tag: &str) -> Result<(), UpfError> {
        let line = self.next_line()?;
        if line.trim() != tag {
            return Err(self.bad(&format!("expected {tag}, found {line:?}")));
        }
        Ok(())
    }
    fn rest_tokens(&mut self) -> Vec<&'a str> {
        let mut out = Vec::new();
        while self.at < self.lines.len() {
            out.extend(self.lines[self.at].split_whitespace());
            self.at += 1;
        }
        out
    }
}

fn number(t: &str) -> Result<f64, std::num::ParseFloatError> {
    if t.contains(['d', 'D']) {
        t.replace(['d', 'D'], "e").parse()
    } else {
        t.parse()
    }
}
fn usize_token(t: &str, what: &str) -> Result<usize, UpfError> {
    t.parse()
        .map_err(|_| invalid(&format!("UPF v1 {what}"), "not a nonnegative integer"))
}

/// Top-level `<PP_X>...</PP_X>` sections of a v1 file, in order.
fn v1_sections(text: &str) -> Result<Vec<(String, &str)>, UpfError> {
    let mut out = Vec::new();
    let mut rest = text;
    loop {
        let t = rest.trim_start();
        if t.is_empty() {
            break;
        }
        if let Some(r) = t.strip_prefix("<?") {
            let i = r
                .find("?>")
                .ok_or_else(|| UpfError::Parse("unterminated XML declaration".into()))?;
            rest = &r[i + 2..];
            continue;
        }
        if let Some(r) = t.strip_prefix("<!--") {
            let i = r
                .find("-->")
                .ok_or_else(|| UpfError::Parse("unterminated comment".into()))?;
            rest = &r[i + 3..];
            continue;
        }
        let r = t
            .strip_prefix('<')
            .ok_or_else(|| UpfError::Parse("UPF v1: text outside a section".into()))?;
        let end = r
            .find('>')
            .ok_or_else(|| UpfError::Parse("UPF v1: unterminated tag".into()))?;
        let name = r[..end].split_whitespace().next().unwrap_or("").to_string();
        if name.is_empty() || name.starts_with('/') {
            return Err(UpfError::Parse(format!(
                "UPF v1: unexpected closing tag <{name}> after section {:?}",
                out.last().map(|(n, _): &(String, &str)| n.as_str())
            )));
        }
        let body = &r[end + 1..];
        let close = format!("</{name}>");
        let i = body
            .find(&close)
            .ok_or_else(|| UpfError::Parse(format!("UPF v1: unterminated {name}")))?;
        out.push((name, &body[..i]));
        rest = &body[i + close.len()..];
    }
    Ok(out)
}

/// Content of `<tag>...</tag>` blocks inside a v1 section, in order, and the
/// text outside them.
fn v1_blocks<'a>(text: &'a str, tag: &str) -> Vec<&'a str> {
    let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(&open) {
        let after = &rest[i + open.len()..];
        match after.find(&close) {
            Some(j) => {
                out.push(&after[..j]);
                rest = &after[j + close.len()..];
            }
            None => break,
        }
    }
    out
}

/// Translate a UPF v1 file (NC or ultrasoft) into the equivalent UPF v2
/// document; numeric tokens are copied verbatim, so the v2 readers return the
/// same numbers. Layout read (published UPF v1 description): PP_HEADER as
/// free-format lines (version, element, type, NLCC flag, functional in the
/// first 20 columns, Z_val, total energy, suggested cutoffs, lmax, mesh,
/// nwfc nbeta, then one `label l occ` line per wavefunction), PP_MESH
/// (PP_R, PP_RAB), PP_NLCC, PP_LOCAL, PP_NONLOCAL (PP_BETA blocks `i l` /
/// `kkbeta` / values; PP_DIJ `nd` then `i j D` lines; for ultrasoft PP_QIJ:
/// `nqf`, PP_RINNER `i r` lines, then per pair i <= j `i j l` / Q_int /
/// Q_ij(r) on the mesh / PP_QFCOEF nqf*nqlc values), PP_PSWFC (`label l occ`
/// then values per wavefunction), PP_RHOATOM. Spin-orbit `PP_ADDINFO` is
/// rejected; GIPAW reconstruction data is ignored for ultrasoft files (and
/// rejected for NC files by the NC reader).
pub(crate) fn upf_v1_to_v2(text: &str) -> Result<String, UpfError> {
    // Spin-orbit (j-dependent) v1 files carry PP_ADDINFO; name them before
    // any structural check, whatever else their layout contains.
    if text.contains("<PP_ADDINFO>") {
        return Err(unsupported(UnsupportedFeature::SpinOrbit));
    }
    let sections = v1_sections(text)?;
    let mut map: BTreeMap<&str, &str> = BTreeMap::new();
    let mut gipaw = false;
    for (name, body) in &sections {
        match name.as_str() {
            "PP_INFO" | "PP_HEADER" | "PP_MESH" | "PP_NLCC" | "PP_LOCAL" | "PP_NONLOCAL"
            | "PP_PSWFC" | "PP_RHOATOM" => {
                if map.insert(name.as_str(), body).is_some() {
                    return Err(invalid(name, "duplicate section"));
                }
            }
            "PP_ADDINFO" => return Err(unsupported(UnsupportedFeature::SpinOrbit)),
            n if n.starts_with("PP_GIPAW") => gipaw = true,
            other => return Err(unsupported(UnsupportedFeature::Section(other.into()))),
        }
    }
    let section = |n: &str| {
        map.get(n)
            .copied()
            .ok_or_else(|| UpfError::Missing(format!("UPF v1 {n}")))
    };
    // Header.
    let mut h = V1Lines::new(section("PP_HEADER")?, "PP_HEADER");
    h.head(1)?; // format version number
    let element = h.head(1)?[0].to_string();
    let kind = h.head(1)?[0].to_ascii_uppercase();
    let ultrasoft = match kind.as_str() {
        "NC" => false,
        "US" | "USPP" => true,
        other => {
            return Err(unsupported(UnsupportedFeature::Section(format!(
                "UPF v1 pseudopotential type {other}"
            ))));
        }
    };
    let nlcc =
        flag(h.head(1)?[0]).ok_or_else(|| invalid("UPF v1 PP_HEADER", "invalid NLCC flag"))?;
    let functional_line = h.next_line()?;
    let functional: String = functional_line
        .chars()
        .take(20)
        .collect::<String>()
        .trim()
        .to_string();
    let z_valence = h.head(1)?[0].to_string();
    let etot = h.head(1)?[0].to_string();
    let cut = h.head(2)?;
    let (ecutwfc, ecutrho) = (cut[0].to_string(), cut[1].to_string());
    // lmax = -1 marks a local-only dataset (no projectors).
    let lmax_token = h.head(1)?[0];
    let lmax_signed: i64 = lmax_token
        .parse()
        .map_err(|_| invalid("UPF v1 lmax", &format!("not an integer: {lmax_token:?}")))?;
    let mesh = usize_token(h.head(1)?[0], "mesh")?;
    let counts = h.head(2)?;
    let (nwfc, nbeta) = (
        usize_token(counts[0], "nwfc")?,
        usize_token(counts[1], "nbeta")?,
    );
    let lmax = match usize::try_from(lmax_signed) {
        Ok(l) => l,
        Err(_) if lmax_signed == -1 && nbeta == 0 => 0,
        Err(_) => {
            return Err(invalid(
                "UPF v1 lmax",
                &format!("{lmax_signed} with {nbeta} projectors"),
            ));
        }
    };
    for (t, what) in [
        (&z_valence, "z_valence"),
        (&etot, "total energy"),
        (&ecutwfc, "cutoff"),
        (&ecutrho, "cutoff"),
    ] {
        number(t).map_err(|_| invalid(&format!("UPF v1 {what}"), "not a number"))?;
    }
    if mesh < 2 || mesh > text.len() || nbeta > text.len() || nwfc > text.len() {
        return Err(invalid("UPF v1 mesh", "out of range"));
    }
    // Mesh and mesh-sized arrays.
    let mesh_text = section("PP_MESH")?;
    let r_block = v1_blocks(mesh_text, "PP_R");
    let rab_block = v1_blocks(mesh_text, "PP_RAB");
    if r_block.len() != 1 || rab_block.len() != 1 {
        return Err(invalid(
            "UPF v1 PP_MESH",
            "expected one PP_R and one PP_RAB",
        ));
    }
    let mesh_array = |body: &str, name: &'static str| -> Result<String, UpfError> {
        let mut c = V1Lines::new(body, name);
        let v = c.numbers(mesh)?;
        if !c.rest_tokens().is_empty() {
            return Err(invalid(&format!("UPF v1 {name}"), "longer than mesh"));
        }
        Ok(v.join(" "))
    };
    let r = mesh_array(r_block[0], "PP_R")?;
    let rab = mesh_array(rab_block[0], "PP_RAB")?;
    let local = mesh_array(section("PP_LOCAL")?, "PP_LOCAL")?;
    let core = match map.get("PP_NLCC") {
        Some(b) => Some(mesh_array(b, "PP_NLCC")?),
        None => None,
    };
    if core.is_some() != nlcc {
        return Err(invalid("UPF v1 PP_NLCC", "NLCC flag and section disagree"));
    }
    let rho = match map.get("PP_RHOATOM") {
        Some(b) => Some(mesh_array(b, "PP_RHOATOM")?),
        None => None,
    };
    // Nonlocal part.
    let nl = map.get("PP_NONLOCAL").copied().unwrap_or("");
    let betas = v1_blocks(nl, "PP_BETA");
    if betas.len() != nbeta {
        return Err(invalid("UPF v1 PP_BETA", "count differs from the header"));
    }
    let mut ls = Vec::with_capacity(nbeta);
    let mut beta_xml = String::new();
    for (k, b) in betas.iter().enumerate() {
        let mut c = V1Lines::new(b, "PP_BETA");
        let head = c.head(2)?;
        let index = usize_token(head[0], "PP_BETA index")?;
        let l = usize_token(head[1], "PP_BETA l")?;
        if index != k + 1 {
            return Err(invalid("UPF v1 PP_BETA", "expected consecutive indices"));
        }
        let kk = usize_token(c.head(1)?[0], "PP_BETA kkbeta")?;
        if kk == 0 || kk > mesh {
            return Err(invalid("UPF v1 PP_BETA", "kkbeta outside the mesh"));
        }
        let values = c.numbers(kk)?;
        // Optional trailing cutoff radii (rcut, rcutus); anything else is an error.
        let extra = c.rest_tokens();
        let mut radii = String::new();
        match extra.len() {
            0 => (),
            1 | 2 => {
                for t in &extra {
                    number(t).map_err(|_| invalid("UPF v1 PP_BETA", "unexpected trailing text"))?;
                }
                radii = format!(" cutoff_radius=\"{}\"", extra[0]);
                if extra.len() == 2 {
                    radii.push_str(&format!(" ultrasoft_cutoff_radius=\"{}\"", extra[1]));
                }
            }
            k => {
                return Err(invalid(
                    "UPF v1 PP_BETA",
                    &format!(
                        "{k} unexpected trailing values after kkbeta samples, starting {:?}",
                        &extra[..k.min(4)]
                    ),
                ));
            }
        }
        ls.push(l);
        beta_xml.push_str(&format!(
            "<PP_BETA.{n} index=\"{n}\" angular_momentum=\"{l}\" cutoff_radius_index=\"{kk}\"{radii}>{}</PP_BETA.{n}>\n",
            values.join(" "),
            n = k + 1
        ));
    }
    let mut dij = vec!["0".to_string(); nbeta * nbeta];
    let dij_blocks = v1_blocks(nl, "PP_DIJ");
    if nbeta > 0 && dij_blocks.len() != 1 {
        return Err(invalid("UPF v1 PP_DIJ", "expected one block"));
    }
    if let Some(b) = dij_blocks.first() {
        let mut c = V1Lines::new(b, "PP_DIJ");
        let nd = usize_token(c.head(1)?[0], "PP_DIJ count")?;
        if nd > nbeta * nbeta {
            return Err(invalid("UPF v1 PP_DIJ", "too many entries"));
        }
        for _ in 0..nd {
            let t = c.head(3)?;
            let (i, j) = (
                usize_token(t[0], "PP_DIJ i")?,
                usize_token(t[1], "PP_DIJ j")?,
            );
            if i == 0 || j == 0 || i > nbeta || j > nbeta {
                return Err(invalid("UPF v1 PP_DIJ", "index out of range"));
            }
            number(t[2]).map_err(|_| invalid("UPF v1 PP_DIJ", "not a number"))?;
            dij[(i - 1) * nbeta + (j - 1)] = t[2].to_string();
            dij[(j - 1) * nbeta + (i - 1)] = t[2].to_string();
        }
    }
    let qij_blocks = v1_blocks(nl, "PP_QIJ");
    let augmentation = if ultrasoft {
        if qij_blocks.len() != 1 {
            return Err(invalid(
                "UPF v1 PP_QIJ",
                "ultrasoft file needs one PP_QIJ block",
            ));
        }
        Some(v1_augmentation(qij_blocks[0], nbeta, lmax, mesh)?)
    } else {
        if !qij_blocks.is_empty() {
            return Err(invalid("UPF v1 PP_QIJ", "present in an NC file"));
        }
        None
    };
    // Pseudo-wavefunctions.
    let mut chi_xml = String::new();
    if let Some(b) = map.get("PP_PSWFC") {
        let mut c = V1Lines::new(b, "PP_PSWFC");
        for k in 0..nwfc {
            let t = c.head(3)?;
            let l = usize_token(t[1], "PP_PSWFC l")?;
            number(t[2]).map_err(|_| invalid("UPF v1 PP_PSWFC", "invalid occupation"))?;
            let values = c.numbers(mesh)?;
            chi_xml.push_str(&format!(
                "<PP_CHI.{n} label=\"{}\" l=\"{l}\" occupation=\"{}\">{}</PP_CHI.{n}>\n",
                t[0].replace(['&', '<', '>', '"'], "_"),
                t[2],
                values.join(" "),
                n = k + 1
            ));
        }
        if !c.rest_tokens().is_empty() {
            return Err(invalid(
                "UPF v1 PP_PSWFC",
                "more data than nwfc wavefunctions",
            ));
        }
    } else if nwfc > 0 {
        return Err(UpfError::Missing("UPF v1 PP_PSWFC".into()));
    }
    let esc = |s: &str| {
        s.replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let mut doc = format!(
        "<UPF version=\"2.0.1\">\n<PP_HEADER generated=\"UPF v1 file read by BAANDI\" author=\"\" date=\"\" comment=\"\" element=\"{}\" pseudo_type=\"{}\" relativistic=\"scalar\" is_ultrasoft=\"{}\" is_paw=\"F\" is_coulomb=\"F\" has_so=\"F\" has_wfc=\"F\" has_gipaw=\"{}\" core_correction=\"{}\" functional=\"{}\" z_valence=\"{z_valence}\" total_psenergy=\"{etot}\" wfc_cutoff=\"{ecutwfc}\" rho_cutoff=\"{ecutrho}\" l_max=\"{lmax}\" l_max_rho=\"{}\" l_local=\"-1\" mesh_size=\"{mesh}\" number_of_wfc=\"{nwfc}\" number_of_proj=\"{nbeta}\"/>\n",
        esc(&element),
        if ultrasoft { "US" } else { "NC" },
        if ultrasoft { "T" } else { "F" },
        if gipaw { "T" } else { "F" },
        if nlcc { "T" } else { "F" },
        esc(&functional),
        2 * lmax,
    );
    doc.push_str(&format!(
        "<PP_MESH mesh=\"{mesh}\"><PP_R>{r}</PP_R><PP_RAB>{rab}</PP_RAB></PP_MESH>\n"
    ));
    if let Some(c) = &core {
        doc.push_str(&format!("<PP_NLCC>{c}</PP_NLCC>\n"));
    }
    doc.push_str(&format!(
        "<PP_LOCAL>{local}</PP_LOCAL>\n<PP_NONLOCAL>\n{beta_xml}"
    ));
    if nbeta > 0 {
        doc.push_str(&format!("<PP_DIJ>{}</PP_DIJ>\n", dij.join(" ")));
    }
    if let Some(a) = &augmentation {
        doc.push_str(a);
    }
    doc.push_str("</PP_NONLOCAL>\n");
    if map.contains_key("PP_PSWFC") {
        doc.push_str(&format!("<PP_PSWFC>{chi_xml}</PP_PSWFC>\n"));
    }
    if let Some(rho) = &rho {
        doc.push_str(&format!("<PP_RHOATOM>{rho}</PP_RHOATOM>\n"));
    }
    doc.push_str("</UPF>\n");
    Ok(doc)
}

fn v1_augmentation(body: &str, nbeta: usize, lmax: usize, mesh: usize) -> Result<String, UpfError> {
    let nqlc = 2 * lmax + 1;
    let mut c = V1Lines::new(body, "PP_QIJ");
    let nqf = usize_token(c.head(1)?[0], "PP_QIJ nqf")?;
    let mut rinner = vec!["0".to_string(); nqlc];
    if nqf > 0 {
        c.tag("<PP_RINNER>")?;
        for _ in 0..nqlc {
            let t = c.head(2)?;
            let i = usize_token(t[0], "PP_RINNER index")?;
            if i == 0 || i > nqlc {
                return Err(invalid("UPF v1 PP_RINNER", "index out of range"));
            }
            number(t[1]).map_err(|_| invalid("UPF v1 PP_RINNER", "not a number"))?;
            rinner[i - 1] = t[1].to_string();
        }
        c.tag("</PP_RINNER>")?;
    }
    let mut q = vec!["0".to_string(); nbeta * nbeta];
    let mut qfcoef = vec!["0".to_string(); nqf * nqlc * nbeta * nbeta];
    let mut qij = String::new();
    for i in 0..nbeta {
        for j in i..nbeta {
            let t = c.head(3)?;
            let (a, b) = (
                usize_token(t[0], "PP_QIJ i")?,
                usize_token(t[1], "PP_QIJ j")?,
            );
            if (a, b) != (i + 1, j + 1) {
                return Err(invalid("UPF v1 PP_QIJ", "pairs out of order"));
            }
            let qint = c.head(1)?[0].to_string();
            number(&qint).map_err(|_| invalid("UPF v1 PP_QIJ", "invalid Q_int"))?;
            q[i * nbeta + j] = qint.clone();
            q[j * nbeta + i] = qint;
            let values = c.numbers(mesh)?;
            qij.push_str(&format!(
                "<PP_QIJ.{a}.{b} first_index=\"{a}\" second_index=\"{b}\">{}</PP_QIJ.{a}.{b}>\n",
                values.join(" ")
            ));
            if nqf > 0 {
                c.tag("<PP_QFCOEF>")?;
                let coef = c.numbers(nqf * nqlc)?;
                c.tag("</PP_QFCOEF>")?;
                // Per pair qfcoef(1..nqf, 1..nqlc): k fastest, then L.
                for l in 0..nqlc {
                    for k in 0..nqf {
                        let v = &coef[k + nqf * l];
                        qfcoef[k + nqf * (l + nqlc * (i + nbeta * j))] = v.clone();
                        qfcoef[k + nqf * (l + nqlc * (j + nbeta * i))] = v.clone();
                    }
                }
            }
        }
    }
    if !c.rest_tokens().is_empty() {
        return Err(invalid("UPF v1 PP_QIJ", "unexpected trailing data"));
    }
    let mut out = format!(
        "<PP_AUGMENTATION q_with_l=\"F\" nqf=\"{nqf}\" nqlc=\"{nqlc}\">\n<PP_Q>{}</PP_Q>\n",
        q.join(" ")
    );
    if nqf > 0 {
        out.push_str(&format!(
            "<PP_QFCOEF>{}</PP_QFCOEF>\n<PP_RINNER>{}</PP_RINNER>\n",
            qfcoef.join(" "),
            rinner.join(" ")
        ));
    }
    out.push_str(&qij);
    out.push_str("</PP_AUGMENTATION>\n");
    Ok(out)
}
