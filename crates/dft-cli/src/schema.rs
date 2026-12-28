//! INTENT-I1: machine-readable description of every input key.
//!
//! The key tree is not typed by hand: [`trace`] walks the serde `Deserialize`
//! implementations of [`Config`] with a recording deserializer, so every
//! field, enum variant and table that the parser accepts appears with its
//! serde type and whether it may be omitted. What serde cannot express is
//! added here and checked by `tests/schema.rs`: the keys of the raw text that
//! are rewritten before deserialization (`[structure]`, `basis.cutoff`,
//! `system.lattice_vectors_with_units`, `system.atoms[].cartesian`,
//! `pseudopotentials.dir` and the per-species identity table), the
//! `[performance]`/`[profile]` switches (from the `dft_numerics::switches`
//! registry), units, effective defaults (code constants where they are
//! reachable from this crate), allowed values and cross-key rules.
//!
//! Output: [`json_schema`] (JSON Schema draft 2020-12 with one `x-baandi`
//! annotation object per key), [`text`] (terminal table) and [`markdown`]
//! (`docs/reference/input-keys.md`). No physics lives here.
use super::Config;
use serde::de::{self, DeserializeSeed, Deserializer, IntoDeserializer, Visitor};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Recording deserializer
// ---------------------------------------------------------------------------

/// Serde shape of one key path.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Bool,
    /// Unsigned integer (`usize`, `u64`).
    Unsigned,
    /// Signed integer (`i64`).
    Signed,
    Float,
    String,
    /// Free-form TOML value (`toml::Value`): the key's code checks the shape.
    Any,
    /// Array of any length; the element is at `path[]`.
    Seq,
    /// Array of fixed length; the elements are at `path[]`.
    Tuple(usize),
    /// Table with free keys; the value is at `path.*`.
    Map,
    /// Table with the listed keys (`deny_unknown_fields` everywhere).
    Struct(Vec<&'static str>),
    /// One of the listed strings.
    Enum(Vec<&'static str>),
}

/// One traced key path.
#[derive(Clone, Debug)]
pub struct Node {
    pub kind: Kind,
    /// `Option<_>` field: may be omitted.
    pub optional: bool,
    /// Omitting the field is a missing-field error (no `Option`, no serde default).
    pub required: bool,
}

#[derive(Default)]
struct Recorder {
    nodes: BTreeMap<String, Node>,
    omit: Option<String>,
}

#[derive(Debug)]
struct TraceError(String);
impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TraceError {}
impl de::Error for TraceError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct Tracer<'a> {
    rec: &'a RefCell<Recorder>,
    path: String,
}
impl<'a> Tracer<'a> {
    fn child(&self, suffix: &str) -> Tracer<'a> {
        let path = if self.path.is_empty() {
            suffix.to_owned()
        } else if suffix.starts_with('[') {
            format!("{}{suffix}", self.path)
        } else {
            format!("{}.{suffix}", self.path)
        };
        Tracer {
            rec: self.rec,
            path,
        }
    }
    fn record(&self, kind: Kind) {
        let mut rec = self.rec.borrow_mut();
        let node = rec.nodes.entry(self.path.clone()).or_insert(Node {
            kind: Kind::Any,
            optional: false,
            required: false,
        });
        node.kind = kind;
    }
}

macro_rules! leaf {
    ($($method:ident => $kind:expr, $visit:ident($value:expr);)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TraceError> {
            self.record($kind);
            visitor.$visit($value)
        }
    )*};
}

impl<'de> Deserializer<'de> for Tracer<'_> {
    type Error = TraceError;
    leaf! {
        deserialize_any => Kind::Any, visit_bool(false);
        deserialize_bool => Kind::Bool, visit_bool(false);
        deserialize_i8 => Kind::Signed, visit_i64(0);
        deserialize_i16 => Kind::Signed, visit_i64(0);
        deserialize_i32 => Kind::Signed, visit_i64(0);
        deserialize_i64 => Kind::Signed, visit_i64(0);
        deserialize_u8 => Kind::Unsigned, visit_u64(0);
        deserialize_u16 => Kind::Unsigned, visit_u64(0);
        deserialize_u32 => Kind::Unsigned, visit_u64(0);
        deserialize_u64 => Kind::Unsigned, visit_u64(0);
        deserialize_f32 => Kind::Float, visit_f64(0.0);
        deserialize_f64 => Kind::Float, visit_f64(0.0);
        deserialize_char => Kind::String, visit_char('x');
        deserialize_str => Kind::String, visit_str("x");
        deserialize_string => Kind::String, visit_str("x");
        deserialize_identifier => Kind::String, visit_str("x");
    }
    fn deserialize_bytes<V: Visitor<'de>>(self, _: V) -> Result<V::Value, TraceError> {
        Err(TraceError(format!(
            "{}: byte fields are not traced",
            self.path
        )))
    }
    fn deserialize_byte_buf<V: Visitor<'de>>(self, v: V) -> Result<V::Value, TraceError> {
        self.deserialize_bytes(v)
    }
    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TraceError> {
        {
            let mut rec = self.rec.borrow_mut();
            let node = rec.nodes.entry(self.path.clone()).or_insert(Node {
                kind: Kind::Any,
                optional: false,
                required: false,
            });
            node.optional = true;
        }
        visitor.visit_some(self)
    }
    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TraceError> {
        visitor.visit_unit()
    }
    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, TraceError> {
        visitor.visit_unit()
    }
    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, TraceError> {
        visitor.visit_newtype_struct(self)
    }
    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TraceError> {
        self.record(Kind::Seq);
        visitor.visit_seq(Elements {
            item: self.child("[]"),
            left: 1,
        })
    }
    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, TraceError> {
        self.record(Kind::Tuple(len));
        visitor.visit_seq(Elements {
            item: self.child("[]"),
            left: len,
        })
    }
    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, TraceError> {
        self.deserialize_tuple(len, visitor)
    }
    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TraceError> {
        self.record(Kind::Map);
        visitor.visit_map(Fields {
            parent: self.child("*"),
            keys: vec!["*"],
            next: 0,
            entry: true,
        })
    }
    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, TraceError> {
        self.record(Kind::Struct(fields.to_vec()));
        let omit = self.rec.borrow().omit.clone();
        let keys = fields
            .iter()
            .copied()
            .filter(|f| omit.as_deref() != Some(self.child(f).path.as_str()))
            .collect();
        visitor.visit_map(Fields {
            parent: Tracer {
                rec: self.rec,
                path: self.path.clone(),
            },
            keys,
            next: 0,
            entry: false,
        })
    }
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, TraceError> {
        self.record(Kind::Enum(variants.to_vec()));
        visitor.visit_enum(Variant(variants[0], self.path))
    }
    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TraceError> {
        visitor.visit_unit()
    }
}

struct Elements<'a> {
    item: Tracer<'a>,
    left: usize,
}
impl<'de> de::SeqAccess<'de> for Elements<'_> {
    type Error = TraceError;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, TraceError> {
        if self.left == 0 {
            return Ok(None);
        }
        self.left -= 1;
        seed.deserialize(Tracer {
            rec: self.item.rec,
            path: self.item.path.clone(),
        })
        .map(Some)
    }
}

/// Struct fields (`entry = false`: values at `parent.key`) or the single
/// wildcard entry of a map (`entry = true`: value at `parent`, already `.*`).
struct Fields<'a> {
    parent: Tracer<'a>,
    keys: Vec<&'static str>,
    next: usize,
    entry: bool,
}
impl<'de> de::MapAccess<'de> for Fields<'_> {
    type Error = TraceError;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, TraceError> {
        let Some(key) = self.keys.get(self.next) else {
            return Ok(None);
        };
        seed.deserialize(IntoDeserializer::<TraceError>::into_deserializer(*key))
            .map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, TraceError> {
        let key = self.keys[self.next];
        self.next += 1;
        let tracer = if self.entry {
            Tracer {
                rec: self.parent.rec,
                path: self.parent.path.clone(),
            }
        } else {
            self.parent.child(key)
        };
        seed.deserialize(tracer)
    }
}

struct Variant(&'static str, String);
impl<'de> de::EnumAccess<'de> for Variant {
    type Error = TraceError;
    type Variant = Self;
    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self), TraceError> {
        let value = seed.deserialize(IntoDeserializer::<TraceError>::into_deserializer(self.0))?;
        Ok((value, self))
    }
}
impl<'de> de::VariantAccess<'de> for Variant {
    type Error = TraceError;
    fn unit_variant(self) -> Result<(), TraceError> {
        Ok(())
    }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, _: T) -> Result<T::Value, TraceError> {
        Err(TraceError(format!(
            "{}: data-carrying enum variants are not traced",
            self.1
        )))
    }
    fn tuple_variant<V: Visitor<'de>>(self, _: usize, _: V) -> Result<V::Value, TraceError> {
        Err(TraceError(format!(
            "{}: data-carrying enum variants are not traced",
            self.1
        )))
    }
    fn struct_variant<V: Visitor<'de>>(
        self,
        _: &'static [&'static str],
        _: V,
    ) -> Result<V::Value, TraceError> {
        Err(TraceError(format!(
            "{}: data-carrying enum variants are not traced",
            self.1
        )))
    }
}

fn trace_once<T: for<'de> serde::Deserialize<'de>>(
    omit: Option<String>,
) -> Result<BTreeMap<String, Node>, String> {
    let rec = RefCell::new(Recorder {
        nodes: BTreeMap::new(),
        omit,
    });
    T::deserialize(Tracer {
        rec: &rec,
        path: String::new(),
    })
    .map_err(|e| e.0)?;
    Ok(rec.into_inner().nodes)
}

/// Every key path the serde type `T` accepts, with its shape. Paths use `.`
/// between tables, `[]` for array elements and `*` for free keys
/// (`pseudopotentials.*`); the root is the empty path. A field is `required`
/// when deserializing without it fails (found by omitting each field once).
pub fn trace_type<T: for<'de> serde::Deserialize<'de>>() -> Result<BTreeMap<String, Node>, String> {
    let mut nodes = trace_once::<T>(None)?;
    let fields: Vec<String> = nodes
        .iter()
        .filter_map(|(path, node)| match &node.kind {
            Kind::Struct(fields) => Some(fields.iter().map(move |f| join(path, f))),
            _ => None,
        })
        .flatten()
        .collect();
    for path in fields {
        if let Err(e) = trace_once::<T>(Some(path.clone())) {
            if e.starts_with("missing field") {
                nodes.get_mut(&path).expect("traced field").required = true;
            } else {
                return Err(format!("{path}: {e}"));
            }
        }
    }
    Ok(nodes)
}

/// [`trace_type`] of [`Config`]: the key tree of the serde structs.
pub fn trace() -> Result<BTreeMap<String, Node>, String> {
    trace_type::<Config>()
}

fn join(parent: &str, key: &str) -> String {
    if parent.is_empty() {
        key.to_owned()
    } else {
        format!("{parent}.{key}")
    }
}

// ---------------------------------------------------------------------------
// Annotations: what serde cannot express
// ---------------------------------------------------------------------------

/// Where a key is defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// A field of the serde structs (traced).
    Serde,
    /// A key of the raw text rewritten before deserialization (config::normalize,
    /// structure_input, preflight::normalize).
    Raw,
    /// A `[performance]`/`[profile]` switch of the `dft_numerics::switches` registry.
    Switch,
}

/// The `x-baandi` annotation of one key path.
#[derive(Clone, Debug)]
pub struct Key {
    pub path: String,
    /// Unit of the value (`-` for names, paths, booleans and choices).
    pub unit: &'static str,
    /// One-line, task-oriented meaning.
    pub meaning: String,
    /// Effective value when the key is omitted, when it is one fixed value.
    pub default: Option<Value>,
    /// How the effective value is chosen when it is not one fixed value.
    pub default_rule: Option<String>,
    /// Accepted string values (serde enums and strings checked in code).
    pub allowed: Vec<String>,
    /// Keys that must not be given together with this one.
    pub exclusive: Vec<&'static str>,
    /// Keys that must be given together with this one.
    pub requires: Vec<&'static str>,
    /// Further cross-key or value rules, in words.
    pub notes: Option<&'static str>,
    /// The value may also be an expression string (`"5.43/2"`, ADR 0014).
    pub expression: bool,
    pub origin: Origin,
}

fn k(path: &str, unit: &'static str, meaning: &str) -> Key {
    Key {
        path: path.to_owned(),
        unit,
        meaning: meaning.to_owned(),
        default: None,
        default_rule: None,
        allowed: Vec::new(),
        exclusive: Vec::new(),
        requires: Vec::new(),
        notes: None,
        expression: false,
        origin: Origin::Serde,
    }
}
impl Key {
    fn d(mut self, value: impl Into<Value>) -> Self {
        self.default = Some(value.into());
        self
    }
    fn rule(mut self, rule: &str) -> Self {
        self.default_rule = Some(rule.to_owned());
        self
    }
    fn allowed(mut self, values: &[&str]) -> Self {
        self.allowed = values.iter().map(|s| (*s).to_owned()).collect();
        self
    }
    fn excl(mut self, keys: &[&'static str]) -> Self {
        self.exclusive = keys.to_vec();
        self
    }
    fn req(mut self, keys: &[&'static str]) -> Self {
        self.requires = keys.to_vec();
        self
    }
    fn note(mut self, note: &'static str) -> Self {
        self.notes = Some(note);
        self
    }
    fn expr(mut self) -> Self {
        self.expression = true;
        self
    }
    fn raw(mut self) -> Self {
        self.origin = Origin::Raw;
        self
    }
}

/// Documentation of each top-level table: (table, file, heading in that file).
pub const TABLE_DOCS: &[(&str, &str, Option<&str>)] = &[
    ("system", "docs/cli.md", Some("Structure input")),
    ("structure", "docs/cli.md", Some("Structure input")),
    (
        "pseudopotentials",
        "docs/cli.md",
        Some("Pseudopotential directory"),
    ),
    ("basis", "docs/cli.md", Some("K-point sampling (P7A2)")),
    (
        "xc",
        "docs/cli.md",
        Some("PBE selection and explicit pseudopotential override (P7B)"),
    ),
    (
        "compat",
        "docs/decisions/0038-reference-compat-mode.md",
        None,
    ),
    (
        "pseudo",
        "docs/decisions/0037-radial-convention-options.md",
        None,
    ),
    (
        "symmetry",
        "docs/cli.md",
        Some("P19A crystal symmetry (opt-in)"),
    ),
    ("spin", "docs/user/collinear-spin.md", None),
    (
        "occupations",
        "docs/cli.md",
        Some("Finite-temperature occupations (P17B)"),
    ),
    (
        "scf",
        "docs/cli.md",
        Some("Single SCF path and fixed-point verification (ADR 0043, default since 2026-11-16)"),
    ),
    ("output", "docs/cli.md", Some("Volumetric output (P8B)")),
    (
        "bands",
        "docs/cli.md",
        Some("Fixed-density bands and DOS (P8A)"),
    ),
    (
        "dos",
        "docs/cli.md",
        Some("Fixed-density bands and DOS (P8A)"),
    ),
    (
        "nscf",
        "docs/cli.md",
        Some("Many-band fixed-density solve `baandi nscf` (R1)"),
    ),
    (
        "response",
        "docs/cli.md",
        Some("Dielectric tensor `baandi dielectric` (R2)"),
    ),
    (
        "rpa",
        "docs/cli.md",
        Some("RPA correlation energy `baandi rpa` (R3)"),
    ),
    (
        "subspace",
        "docs/decisions/0059-subspace-atomic-projection.md",
        None,
    ),
    ("crpa", "docs/decisions/0063-crpa-conventions.md", None),
    (
        "transport",
        "docs/decisions/0073-transport-crta-t1.md",
        None,
    ),
    ("relax", "docs/user/relaxation.md", None),
    ("phonon", "docs/roadmap/md-phonons-plan.md", None),
    (
        "dispersion",
        "docs/cli.md",
        Some("Dispersion correction `[dispersion]` (D3-DISPERSION, ADR 0048)"),
    ),
    (
        "solvation",
        "docs/decisions/0061-typed-electrostatics-and-solvation-seam.md",
        None,
    ),
    (
        "embedding",
        "docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md",
        None,
    ),
    (
        "md",
        "docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md",
        None,
    ),
    (
        "ces",
        "docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md",
        None,
    ),
    ("performance", "docs/performance/run-config.md", None),
    ("profile", "docs/performance/run-config.md", None),
    (
        "task",
        "docs/decisions/0053-single-entry-and-progress-stream.md",
        None,
    ),
    (
        "workflow",
        "docs/architecture/shared-toml-workflows.md",
        None,
    ),
    (
        "preflight",
        "docs/cli.md",
        Some("Full input preflight (P8G)"),
    ),
];

/// GitHub-style anchor of a Markdown heading.
pub fn slug(heading: &str) -> String {
    heading
        .to_lowercase()
        .chars()
        .filter_map(|c| match c {
            ' ' => Some('-'),
            c if c.is_alphanumeric() || c == '-' || c == '_' => Some(c),
            _ => None,
        })
        .collect()
}

/// Repository-relative documentation link of a key (by its top-level table).
pub fn doc_link(path: &str) -> Option<String> {
    let table = path.split(['.', '[']).next()?;
    TABLE_DOCS
        .iter()
        .find(|(t, ..)| *t == table)
        .map(|(_, file, heading)| match heading {
            Some(h) => format!("{file}#{}", slug(h)),
            None => (*file).to_owned(),
        })
}

/// Keys whose strings are resolved as expressions before deserialization
/// (config::normalize; array keys: every element).
pub const EXPRESSION_KEYS: &[&str] = &[
    "system.lattice_vectors",
    "system.atoms[].fractional",
    "system.atoms[].cartesian",
    "basis.ecutwfc_ry",
    "basis.kpoints",
    "basis.kshift",
    "basis.kgrid",
    "basis.fft_grid",
    "scf.standard_threshold_ha",
    "scf.mixing_beta",
    "scf.max_iterations",
    "scf.nbands",
    "scf.extra_bands",
    "scf.seed",
    "scf.mixing_history",
];

/// Removed keys: still named by the parser only to give a specific error.
pub const REMOVED_KEYS: &[(&str, &str)] = &[(
    "scf.convergence_profile",
    "removed 2026-11-16 (ADR 0043): set scf.standard_threshold_ha and scf.verify instead",
)];

/// Groups of keys of one table of which exactly one must be given
/// (parent path, keys).
pub const ONE_OF: &[(&str, &[&str])] = &[
    ("", &["system", "structure"]),
    ("system", &["lattice_vectors", "lattice_vectors_with_units"]),
    ("system.atoms[]", &["fractional", "cartesian"]),
    ("basis", &["ecutwfc_ry", "cutoff"]),
    ("hubbard.site[]", &["shell", "l"]),
    ("hubbard.site[]", &["u_ev", "u_ha"]),
    ("embedding.mm_charges[]", &["fractional", "cartesian_bohr"]),
];

fn relax_default(field: &str) -> Value {
    serde_json::to_value(crate::relax::Settings::default()).expect("relax defaults")[field].clone()
}

/// Every annotated key (serde and raw-text keys; switches come from the registry).
pub fn annotations() -> Vec<Key> {
    let scf = dft_engine::ScfOptions::default();
    let standard = dft_engine::StandardProfile::default().threshold_ha;
    let solv = dft_engine::SolvationConfig::default();
    let sccs = dft_physics::solvation::SolvationParams::sccs_water();
    let (vaspsol_nc, vaspsol_sigma) = match dft_physics::solvation::CavityModel::vaspsol_water() {
        dft_physics::solvation::CavityModel::VaspSol { nc_bohr3, sigma } => (nc_bohr3, sigma),
        _ => unreachable!("vaspsol_water is a VASPsol cavity"),
    };
    let (sccs_min, sccs_max, sccs_log) = match sccs.cavity {
        dft_physics::solvation::CavityModel::Sccs {
            rho_min_bohr3,
            rho_max_bohr3,
            log_epsilon,
        } => (rho_min_bohr3, rho_max_bohr3, log_epsilon),
        _ => unreachable!("sccs_water is an SCCS cavity"),
    };
    let symmetry = super::Symmetry::default();
    let r = relax_default;
    let fd_cap = super::DEFAULT_FD_BAND_CAP;
    vec![
        // [system]
        k("system", "-", "Explicit structure: cell, atoms and a name (alternative to [structure])."),
        k("system.name", "-", "Free-text name of the system, copied into the results."),
        k("system.lattice_unit", "-", "Length unit of lattice_vectors and of Cartesian atom positions.")
            .req(&["system.lattice_vectors"]).excl(&["system.lattice_vectors_with_units"])
            .rule("required with lattice_vectors; lattice_vectors_with_units sets Bohr"),
        k("system.lattice_vectors", "lattice_unit", "Lattice vectors, one row per vector.")
            .expr().req(&["system.lattice_unit"]).excl(&["system.lattice_vectors_with_units"])
            .rule("required unless lattice_vectors_with_units is given"),
        k("system.lattice_vectors_with_units", "length string", "Lattice vectors as 3x3 strings with a length unit each (\"5.43 Angstrom\"); replaces lattice_vectors and lattice_unit.")
            .raw().excl(&["system.lattice_vectors", "system.lattice_unit"])
            .rule("required unless lattice_vectors is given"),
        k("system.atoms", "-", "Atoms of the cell, one [[system.atoms]] table each."),
        k("system.atoms[].species", "-", "Species label; must have an entry in [pseudopotentials]."),
        k("system.atoms[].fractional", "fractional", "Position in the basis of the lattice vectors.")
            .expr().excl(&["system.atoms[].cartesian"]).rule("required unless cartesian is given"),
        k("system.atoms[].cartesian", "lattice_unit", "Cartesian position in lattice_unit (Bohr with lattice_vectors_with_units); converted to fractional.")
            .raw().expr().excl(&["system.atoms[].fractional"]).rule("required unless fractional is given"),
        k("system.provenance", "-", "Optional record from the structure converter; copied into results.json, never used in physics.")
            .rule("absent: no provenance block"),
        k("system.provenance.*", "-", "One provenance entry: string, number, boolean or array of them (no tables, no datetimes)."),
        // [structure]
        k("structure", "-", "Compact structure (one atom per line) or a structure file; alternative to [system].").raw(),
        k("structure.name", "-", "Name of the system.").raw().rule("the chemical formula, e.g. \"Si2\""),
        k("structure.lattice_unit", "-", "Length unit of lattice and of Cartesian positions (compact form).")
            .raw().allowed(&["angstrom", "bohr"]).excl(&["structure.file"])
            .rule("required in the compact form"),
        k("structure.lattice", "lattice_unit", "Lattice vectors, one row per vector (numbers or expression strings).")
            .raw().expr().excl(&["structure.file"]).rule("required in the compact form"),
        k("structure.coordinates", "-", "How atom positions are given (Cartesian in lattice_unit).")
            .raw().allowed(&["fractional", "cartesian"]).excl(&["structure.file"])
            .rule("required in the compact form"),
        k("structure.atoms", "-", "Multi-line string: `SPECIES c1 c2 c3 [fixed=xyz] [magmom=m]` per line; `#` comments.")
            .raw().excl(&["structure.file"]).rule("required in the compact form")
            .note("fixed= freezes Cartesian components for relax (not together with relax.fixed); magmom (Bohr magnetons) sums into spin.initial_moment_seed and needs spin.mode = \"collinear\""),
        k("structure.file", "path", "Structure file (VASP POSCAR/CONTCAR or extended XYZ), relative to the input file.")
            .raw().excl(&["structure.lattice", "structure.lattice_unit", "structure.coordinates", "structure.atoms"])
            .rule("absent: compact form"),
        k("structure.format", "-", "Format of structure.file.").raw().allowed(&["poscar", "extxyz"]).req(&["structure.file"])
            .rule("from the file name: POSCAR*, CONTCAR*, *.vasp, *.poscar -> poscar; *.extxyz, *.xyz -> extxyz"),
        k("structure.frame", "index", "Extended XYZ frame, zero-based; negative counts from the end.").raw().req(&["structure.file"]).d(-1),
        k("structure.provenance", "-", "Optional provenance table, copied like [system.provenance].").raw().rule("absent: no provenance block"),
        k("structure.provenance.*", "-", "One provenance entry: string, number, boolean or array of them.").raw(),
        // [pseudopotentials]
        k("pseudopotentials", "-", "Pseudopotential file of each species (UPF, norm-conserving)."),
        k("pseudopotentials.*", "path", "Species label = UPF path (relative to the input file), or a table {path, element, allow_element_mismatch}."),
        k("pseudopotentials.*.path", "path", "UPF file of the species.").raw(),
        k("pseudopotentials.*.element", "-", "Expected element symbol; checked against the UPF header.").raw().rule("the element is taken from the UPF header"),
        k("pseudopotentials.*.allow_element_mismatch", "-", "Accept a UPF whose element differs from `element` (deliberate experiments only).").raw().d(false),
        k("pseudopotentials.dir", "path", "Directory searched for species without an explicit entry (<label>.upf, <element>.upf, prefixed names).")
            .raw().rule("absent: every species needs an explicit entry"),
        // [basis]
        k("basis", "-", "Plane-wave cutoff, k-point sampling and FFT grid."),
        k("basis.ecutwfc_ry", "Ry", "Wavefunction kinetic-energy cutoff.").expr().excl(&["basis.cutoff"])
            .rule("required unless basis.cutoff is given"),
        k("basis.cutoff", "energy string", "Wavefunction cutoff with a unit (\"30 Ry\", \"408 eV\"); replaces ecutwfc_ry.")
            .raw().excl(&["basis.ecutwfc_ry"]).rule("required unless ecutwfc_ry is given"),
        k("basis.kpoints", "fractional", "Explicit k points as [kx, ky, kz, weight] rows (reciprocal-lattice fractions; weights sum to 1); [[0,0,0]] is legacy Gamma.")
            .expr().rule("absent: kgrid is used (one of kgrid and kpoints is required)")
            .note("not together with kgrid, except the legacy Gamma placeholder [[0,0,0]], which kgrid then overrides"),
        k("basis.kgrid", "count", "Monkhorst-Pack grid dimensions.").expr().rule("absent: explicit kpoints are used"),
        k("basis.kshift", "grid steps", "Grid shift per axis, each 0 or 0.5.").expr().req(&["basis.kgrid"]).d(json!([0.0, 0.0, 0.0])),
        k("basis.ktime_reversal", "-", "Reduce k points by time reversal (k ~ -k).").rule("true with kgrid, false with an explicit kpoints list"),
        k("basis.fft_grid", "count", "Explicit FFT grid dimensions (the dense density grid when basis.ecutrho_ry > 4 * ecutwfc_ry).").expr().rule("automatic from the density cutoff (and symmetry when symmetry.mode = auto)"),
        k("basis.ecutrho_ry", "Ry", "Density cutoff, same meaning for NC, USPP and PAW (ADR 0067 decision 1); above 4 * ecutwfc_ry the density, Hartree, XC and local potentials use a dense grid and H applies on the smooth 4 * ecutwfc_ry grid.")
            .rule("absent: 4 * ecutwfc_ry (single grid, unchanged); must be >= 4 * ecutwfc_ry")
            .note("USPP/PAW: validate reports PF_ECUTRHO_BELOW_AUGMENTED below 8 * ecutwfc_ry; dual grid (USPP-S2a): symmetry.mode = off, no bands/dos/nscf/response/checkpoints; forces for NC, USPP and PAW (USPP-S4a); stress and relax only with a USPP or PAW species (USPP-S4b), complex k path"),
        k("basis.smooth_fft_grid", "count", "Explicit smooth (wavefunction) FFT grid of a dual-grid run; activates the dual grid; must not exceed basis.fft_grid on any axis.")
            .rule("automatic from the 4 * ecutwfc_ry sphere"),
        // [xc]
        k("xc", "-", "Exchange-correlation functional."),
        k("xc.functional", "-", "Exchange-correlation functional; must match the pseudopotentials unless allow_functional_override."),
        k("xc.pw92_prefactor", "-", "PW92 correlation prefactor convention (ADR 0036); original requires unpolarized PBE.")
            .allowed(&["modified", "original"]).d("modified")
            .note("compat.mode = \"reference\" sets original"),
        k("xc.negative_density", "-", "Treatment of negative densities in the PBE evaluation (ADR 0046 amendment 2026-12-02). screen: points with n <= 1e-10 Bohr^-3 contribute no XC energy or potential (engine rule). abs (QE-compatibility option): points with n < -1e-10 are evaluated at |n| with LDA only (energy density eps(|n|) times the signed n, potential v(|n|), no gradient correction).")
            .allowed(&["screen", "abs"]).d("screen")
            .note("abs requires unpolarized PBE without forces, stress, relaxation, [md] or [ces]; the scope is checked on the effective value, whichever layer sets it (the environment variable BAANDI_XC_NEGATIVE overrides [xc] negative_density or [performance] xc_negative); matters where the density goes negative, e.g. USPP slabs in vacuum"),
        k("xc.allow_functional_override", "-", "Run a functional different from the one recorded in the UPF files.").d(false),
        // [compat], [pseudo]
        k("compat", "-", "Compatibility mode for reference comparisons (ADR 0038)."),
        k("compat.mode", "-", "reference: QE-matching conventions for unpolarized PBE energies and densities (no forces, stress, relax, spin).")
            .allowed(&["none", "reference"]).d("none"),
        k("pseudo", "-", "Research options of the pseudopotential integration conventions (ADR 0037)."),
        k("pseudo.local_mesh", "-", "Radial mesh treatment of the local potential.").allowed(&["baandi", "qe_like", "qe_like_g0"]).d("baandi")
            .note("compat.mode = \"reference\" sets qe_like; transport T1 requires baandi"),
        k("pseudo.radial_even_rule", "-", "Radial quadrature rule for an even number of mesh points.")
            .allowed(&["simpson_3_8", "simpson_quadratic_end"]).d("simpson_3_8")
            .note("compat.mode = \"reference\" sets simpson_quadratic_end; transport T1 requires simpson_3_8"),
        // [symmetry]
        k("symmetry", "-", "Crystal symmetry: k-point reduction and symmetrization (opt-in)."),
        k("symmetry.mode", "-", "off: no symmetry; auto: detect the group, project the input onto it and reduce the k mesh.").d("off"),
        k("symmetry.density_group", "-", "Group used to symmetrize the density: the mesh subgroup or the full crystal group.")
            .d("mesh").note("crystal requires mode = \"auto\" and no spin, forces, stress or relaxation; compat.mode = \"reference\" sets crystal with mode = auto"),
        k("symmetry.tolerance_bohr", "Bohr", "Tolerance of symmetry detection and of the input projection.").d(symmetry.tolerance_bohr),
        // [spin]
        k("spin", "-", "Collinear spin polarization with an explicit electron sector."),
        k("spin.mode", "-", "unpolarized (no other spin keys allowed) or collinear."),
        k("spin.n_up", "count", "Spin-up electron count (fixed sector); with n_down.").req(&["spin.n_down"]).excl(&["spin.total_moment"])
            .rule("absent: total_moment or, with Fermi-Dirac occupations, a free moment"),
        k("spin.n_down", "count", "Spin-down electron count (fixed sector); with n_up.").req(&["spin.n_up"]).excl(&["spin.total_moment"])
            .rule("absent: total_moment or, with Fermi-Dirac occupations, a free moment"),
        k("spin.total_moment", "mu_B", "Fixed total moment n_up - n_down (integer channels with fixed occupations).")
            .excl(&["spin.n_up", "spin.n_down"]).rule("absent: n_up/n_down or, with Fermi-Dirac occupations, a free moment"),
        k("spin.axis", "-", "Spin quantization axis label.").allowed(&["x", "y", "z"]).excl(&["spin.axis_cartesian"]).d("z"),
        k("spin.axis_cartesian", "dimensionless", "Spin quantization axis as a Cartesian direction.").excl(&["spin.axis"]).d(json!([0.0, 0.0, 1.0])),
        k("spin.initial_moment_seed", "mu_B", "Initial moment of the start polarization (start value only, not a constraint).")
            .rule("absent: the engine's start polarization; [structure] magmom values set their sum"),
        k("spin.starting_magnetization", "-", "Initial polarization fractions by pseudopotential species label, not moment constraints.")
            .req(&["spin.mode"]).note("requires spin.mode = \"collinear\""),
        k("spin.starting_magnetization.*", "dimensionless", "Site-resolved starting polarization fraction in [-1, 1]."),
        // [occupations]
        k("occupations", "-", "Occupations: fixed (insulators) or Fermi-Dirac smearing (metals)."),
        k("occupations.mode", "-", "Occupation scheme.").allowed(&["fixed", "fermi_dirac"]),
        k("occupations.smearing_ha", "Ha", "Fermi-Dirac width kT.").excl(&["occupations.smearing_ev", "occupations.smearing_kelvin"])
            .rule("fermi_dirac needs exactly one of smearing_ha, smearing_ev, smearing_kelvin; fixed allows none"),
        k("occupations.smearing_ev", "eV", "Fermi-Dirac width kT.").excl(&["occupations.smearing_ha", "occupations.smearing_kelvin"])
            .rule("fermi_dirac needs exactly one of smearing_ha, smearing_ev, smearing_kelvin; fixed allows none"),
        k("occupations.smearing_kelvin", "K", "Fermi-Dirac electronic temperature.").excl(&["occupations.smearing_ha", "occupations.smearing_ev"])
            .rule("fermi_dirac needs exactly one of smearing_ha, smearing_ev, smearing_kelvin; fixed allows none"),
        k("occupations.band_cap", "count", "Largest band count per spin channel and k point of a Fermi-Dirac run.")
            .rule(&format!("scf.nbands when given, else automatic growth up to max({fd_cap}, automatic cap of the electron count)"))
            .note("fermi_dirac only; scf.nbands above band_cap is an error"),
        k("occupations.chemical_potential_ha", "Ha", "Fixed electron chemical potential (grand-canonical DFT), relative to the bulk electrolyte potential.")
            .excl(&["occupations.chemical_potential_ev"]).rule("absent: fixed electron count")
            .note("requires mode = \"fermi_dirac\"; not with spin total_moment/n_up/n_down or [embedding]"),
        k("occupations.chemical_potential_ev", "eV", "Fixed electron chemical potential (grand-canonical DFT), relative to the bulk electrolyte potential.")
            .excl(&["occupations.chemical_potential_ha"]).rule("absent: fixed electron count")
            .note("requires mode = \"fermi_dirac\"; not with spin total_moment/n_up/n_down or [embedding]"),
        // [scf]
        k("scf", "-", "SCF controls; omitted keys use the engine defaults."),
        k("scf.driver", "-", "Accepted as a no-op; the production reference driver is always used.").allowed(&["reference"]).d("reference"),
        k("scf.reference_preconditioning", "-", "Density-mixing preconditioner of the reference driver (tf = Thomas-Fermi screening).")
            .allowed(&["plain", "tf"]).d("plain"),
        k("scf.start_wavefunctions", "-", "Start wavefunctions.").allowed(&["atomic"]).d("atomic"),
        k("scf.start_density", "-", "Start density (only \"atomic\" may be written).").allowed(&["atomic"])
            .rule("atomic on the reference driver; uniform on the strict oracle unless \"atomic\" is given"),
        k("scf.gamma_real", "-", "Real-wavefunction Gamma path: auto uses it when only Gamma is sampled.").allowed(&["off", "auto", "on"]).d("auto"),
        k("scf.standard_threshold_ha", "Ha", "Accuracy threshold of the SCF stop rule.").expr()
            .rule(&format!("{standard:e} Ha; {:e} Ha with output.stress or cell relaxation; tighter force_tol^2/3200 for relaxations that move atoms", super::STRESS_DEFAULT_THRESHOLD_HA)),
        k("scf.verify", "-", "Fixed-point verification after convergence.").allowed(&["fixed_point", "off"]).d("fixed_point"),
        k("scf.threads", "count", "Threads of the run.").d(1),
        k("scf.max_iterations", "count", "Maximum SCF iterations (must be positive).").expr().d(scf.max_iterations),
        k("scf.mixing", "-", "Density mixing method; plain and broyden are aliases of the Pulay/difference-history mixer.")
            .allowed(&["pulay", "broyden", "plain"]).d("pulay"),
        k("scf.mixing_beta", "dimensionless", "Mixing fraction of the new density.").expr()
            .d(0.7).note("0.7 on the reference driver; the strict oracle keeps 0.3"),
        k("scf.mixing_history", "count", "Number of previous steps kept by the mixer.").expr()
            .d(8).note("8 on the reference driver; the strict oracle keeps 6"),
        k("scf.nbands", "count", "Bands per spin channel and k point.").expr()
            .rule("occupied bands + extra_bands (fixed occupations); Fermi-Dirac: see occupations.band_cap"),
        k("scf.extra_bands", "count", "Empty bands added above the occupied ones when nbands is not given.").expr().d(scf.extra_bands),
        k("scf.seed", "-", "Seed of the deterministic random start vectors.").expr().d(scf.seed),
        k("scf.cutoff_ladder", "-", "Strict-oracle compatibility pin: off keeps the full-cutoff cold start.").allowed(&["off"])
            .rule("absent: the oracle's historical cutoff ladder; no effect on the reference driver"),
        // [output]
        k("output", "-", "Output directory and optional observables."),
        k("output.forces", "-", "Compute atomic forces.").d(false),
        k("output.stress", "-", "Compute the stress tensor and pressure.").d(false),
        k("output.stress_pulay_assessment", "-", "Assess the cutoff (Pulay) stress with three extra SCFs.").d(false),
        k("output.directory", "path", "Output directory, relative to the working directory.").d("results"),
        k("output.volumetric", "-", "Post-SCF volumetric files (density, potentials, ELF, partial charge)."),
        k("output.volumetric.quantities", "-", "Quantities to write (nonempty, no duplicates).")
            .allowed(&["density", "electrostatic_potential", "elf", "hartree", "local_potential", "partial_charge"]),
        k("output.volumetric.formats", "-", "File formats to write (nonempty, no duplicates).").allowed(&["cube", "xsf", "vasp", "vti"]),
        k("output.volumetric.kpoint", "index", "One-based k point of partial_charge.").rule("absent: all k points")
            .note("requires partial_charge in quantities"),
        k("output.volumetric.bands", "index", "One-based inclusive band range [first, last] of partial_charge.")
            .rule("absent: all occupied bands").note("requires partial_charge in quantities"),
        // [bands]
        k("bands", "-", "Fixed-density band path (task bands)."),
        k("bands.preset", "-", "Standard path of a primitive cell.").allowed(&["fcc", "bcc", "sc"]).excl(&["bands.points"])
            .rule("one of preset and points is required by the bands task"),
        k("bands.points", "-", "Explicit path vertices.").excl(&["bands.preset"])
            .rule("one of preset and points is required by the bands task"),
        k("bands.points[].label", "-", "Vertex label (e.g. Gamma, X)."),
        k("bands.points[].fractional", "fractional", "Vertex in reciprocal-lattice fractions."),
        k("bands.points[].break_before", "-", "Start a new path segment at this vertex (no line from the previous one).").d(false),
        k("bands.points_per_segment", "count", "Points per path segment.").excl(&["bands.spacing_inv_bohr"]).d(20),
        k("bands.spacing_inv_bohr", "Bohr^-1", "Target spacing of path points.").excl(&["bands.points_per_segment"])
            .rule("absent: points_per_segment"),
        k("bands.nbands", "count", "Bands to compute (at least occupied + 4).").rule("occupied + max(scf.extra_bands, 4)"),
        k("bands.eigen_tolerance_ha", "Ha", "Residual tolerance of the band solve.").d(1e-8),
        k("bands.max_iterations", "count", "Davidson iterations of the band solve.").d(scf.davidson_max_iterations),
        // [dos]
        k("dos", "-", "Density of states (task dos)."),
        k("dos.dos_kgrid", "count", "Gamma-centred k grid of the DOS.").rule("basis.kgrid (required with an explicit non-Gamma k list)"),
        k("dos.sigma_ev", "eV", "Gaussian broadening.").d(0.1),
        k("dos.spacing_ev", "eV", "Energy spacing of the DOS grid.").d(0.01),
        k("dos.window_ev", "eV", "Energy window [min, max].").rule("[lowest - 8 sigma, highest + 8 sigma] of the computed eigenvalues"),
        k("dos.nbands", "count", "Bands to compute (at least occupied + 4).").rule("occupied + max(scf.extra_bands, 4)"),
        k("dos.eigen_tolerance_ha", "Ha", "Residual tolerance of the band solve.").d(1e-8),
        k("dos.max_iterations", "count", "Davidson iterations of the band solve.").d(scf.davidson_max_iterations),
        // [nscf]
        k("nscf", "-", "Many-band fixed-density solve (task nscf)."),
        k("nscf.bands", "count", "Bands per spin channel and k point."),
        k("nscf.band_solver", "-", "Band solver.").allowed(&["dense", "davidson", "chebyshev"]).d("dense"),
        k("nscf.eigen_tolerance_ha", "Ha", "Residual certificate of every returned band.").d(1e-6),
        k("nscf.k_mesh", "count", "Gamma-centred full k mesh (no symmetry reduction).").rule("absent: the [basis] k points"),
        k("nscf.buffer_bands", "count", "Chebyshev only: uncertified buffer columns.").rule("max(8, bands/10)"),
        k("nscf.filter_degree", "count", "Chebyshev only: filter polynomial degree.").d(10),
        k("nscf.max_iterations", "count", "Chebyshev only: sweeps before failure.").d(300),
        // [response]
        k("response", "-", "Optical-limit dielectric response (tasks dielectric, rpa)."),
        k("response.ecut_chi_ha", "Ha", "Response sphere |G|^2/2 <= ecut_chi_ha, at most 4 x the wavefunction cutoff."),
        k("response.bands", "count", "Bands of the sum over states: \"auto\" or a positive count.")
            .d("auto").note("auto = number of response G vectors, clamped to the smallest k basis"),
        k("response.band_solver", "-", "Band solver.").allowed(&["dense", "chebyshev"]).d("dense"),
        k("response.k_mesh", "count", "Gamma-centred full k mesh of the response."),
        k("response.head", "-", "q -> 0 head treatment.").allowed(&["kp"]).d("kp"),
        k("response.local_fields", "-", "Headline tensor with local fields (both are always written).").d(true),
        k("response.eigen_tolerance_ha", "Ha", "Residual certificate of the bands.").d(1e-6),
        k("response.frequency", "-", "Imaginary-frequency grid."),
        k("response.frequency.grid", "-", "Frequency quadrature.").allowed(&["gauss-legendre"]).d("gauss-legendre"),
        k("response.frequency.points", "count", "Gauss-Legendre points.").d(16),
        k("response.frequency.omega0_ha", "Ha", "Grid scale: \"auto\" or a positive value.").d("auto"),
        // [rpa]
        k("rpa", "-", "RPA (ACFDT) correlation energy (task rpa; uses [response])."),
        k("rpa.ecut_chi_ha_series", "Ha", "Ascending response cutoffs; two or more give the (E_cut)^-3/2 extrapolation.")
            .rule("[response.ecut_chi_ha]"),
        k("rpa.q0_directions", "count", "Lebedev order of the q -> 0 direction average.").d(26).note("one of 6, 14, 26, 50"),
        k("rpa.q_symmetry", "-", "Reduction of the q mesh.").allowed(&["crystal", "time-reversal", "none"]).d("crystal"),
        k("rpa.response_sphere", "-", "Response sphere at finite q: q+G (|q+G|^2/2 <= ecut) or one G set for every q.")
            .allowed(&["q+G", "G"]).d("q+G"),
        // [subspace]
        k("subspace", "-", "Atomic-orbital subspace projection and Wannier90 interface (tasks subspace, wannier-export, crpa)."),
        k("subspace.method", "-", "Projection method.").allowed(&["atomic-projection", "wannier90"]).d("atomic-projection"),
        k("subspace.k_mesh", "count", "Gamma-centred uniform k mesh.").rule("[response].k_mesh when present"),
        k("subspace.bands", "count", "NSCF bands per k point.").rule("max(occupied + 8, occupied + number of orbitals)"),
        k("subspace.band_solver", "-", "Band solver.").allowed(&["dense", "davidson", "chebyshev"]).d("dense"),
        k("subspace.eigen_tolerance_ha", "Ha", "Residual certificate of the bands.").d(1e-6),
        k("subspace.window_ha", "Ha", "Energy window [min, max] relative to the valence-band maximum.").excl(&["subspace.band_range"])
            .rule("absent: band_range or all solved bands"),
        k("subspace.band_range", "index", "One-based inclusive band range [first, last].").excl(&["subspace.window_ha"])
            .rule("absent: window_ha or all solved bands"),
        k("subspace.frozen_window_ha", "Ha", "Inner frozen energy window [min, max] relative to the reference energy (VBM or Fermi level) for SMV disentanglement.")
            .rule("absent: no frozen-window disentanglement"),
        k("subspace.disentangle_max_iter", "count", "Maximum iterations of SMV frozen-window disentanglement.")
            .d(dft_engine::response::subspace::DEFAULT_DISENTANGLE_MAX_ITER),
        k("subspace.disentangle_mix", "dimensionless", "Linear mixing factor in (0, 1] for SMV disentanglement.")
            .d(dft_engine::response::subspace::DEFAULT_DISENTANGLE_MIX),
        k("subspace.disentangle_tol", "Bohr^2", "Convergence tolerance on Delta Omega_I for SMV disentanglement.")
            .d(dft_engine::response::subspace::DEFAULT_DISENTANGLE_TOL),
        k("subspace.singular_tolerance", "dimensionless", "Smallest accepted eigenvalue of the overlap S = A^H A.")
            .d(dft_engine::response::subspace::DEFAULT_SINGULAR_TOLERANCE),
        k("subspace.species", "-", "Single selector: species label of the projected orbitals.").excl(&["subspace.projections"])
            .rule("absent: projections list"),
        k("subspace.atoms", "index", "Single selector: zero-based atom indices of `species`.").rule("all atoms of the species"),
        k("subspace.l", "count", "Single selector: angular momentum 0..=3.").rule("all channels of the species"),
        k("subspace.channel", "-", "Single selector: UPF PSWFC channel label.").rule("selected by l"),
        k("subspace.orbitals", "-", "Single selector: orbital names or shorthands (e.g. [\"dxy\", \"dyz\", \"dxz\"], [\"sp3\"]).")
            .rule("all orbitals of the channel"),
        k("subspace.projections", "-", "Multi-selector list of projections (alternative to the single-selector keys).").excl(&["subspace.species"])
            .d(json!([])),
        k("subspace.projections[].species", "-", "Species label."),
        k("subspace.projections[].atoms", "index", "Zero-based atom indices.").rule("all atoms of the species"),
        k("subspace.projections[].l", "count", "Angular momentum 0..=3.").rule("all channels of the species"),
        k("subspace.projections[].channel", "-", "UPF PSWFC channel label.").rule("selected by l"),
        k("subspace.projections[].orbitals", "-", "Orbital names or shorthands.").rule("all orbitals of the channel"),
        k("subspace.seedname", "-", "Wannier90 seedname.").d("baandi"),
        k("subspace.nnkp", "path", "External .nnkp file written by wannier90.x -pp.").rule("absent: automatic neighbour shells"),
        k("subspace.wannier_dir", "path", "method = wannier90: directory holding <seedname>_u.mat (and _u_dis.mat).")
            .rule("absent: the input file's directory"),
        k("subspace.gauge_tolerance", "dimensionless", "method = wannier90: accepted max |U^H U - I|.")
            .d(dft_engine::response::wannier::DEFAULT_GAUGE_TOLERANCE),
        k("subspace.write_functions", "-", "Write the real-space functions as XSF files.").d(false),
        k("subspace.function_margin", "count", "Cells on each side of the home cell in the function box.").d(1),
        k("subspace.write_gauge", "-", "Write the Loewdin gauge in the Wannier90 _u.mat/_u_dis.mat layout.").d(false),
        // [crpa]
        k("crpa", "-", "Constrained RPA on-site tensors of the [subspace] functions (task crpa)."),
        k("crpa.scheme", "-", "Screening exclusion: weighted (c = 1 - p_n p_m) or band (window exclusion).").allowed(&["weighted", "band"]).d("weighted"),
        k("crpa.ecut_chi_ha", "Ha", "Response sphere |q+G|^2/2 <= ecut_chi_ha.").rule("[response].ecut_chi_ha"),
        k("crpa.ecut_bare_ha", "Ha", "Bare-tensor sphere: \"density\" (4 E_cut, clipped to the density grid), \"same\" (= ecut_chi_ha) or a value.")
            .d("density"),
        k("crpa.bands", "count", "NSCF bands (must agree with subspace.bands when both are set).").rule("[subspace].bands"),
        k("crpa.frequencies", "-", "static (w = 0) or grid (w = 0 plus a Gauss-Legendre grid).").allowed(&["static", "grid"]).d("static"),
        k("crpa.frequency_points", "count", "Grid nodes in grid mode.").d(12).note("requires frequencies = \"grid\""),
        k("crpa.omega0_ha", "Ha", "Grid scale in grid mode.").rule("from the computed spectrum (R2 rule)").note("requires frequencies = \"grid\""),
        k("crpa.q0", "-", "q = 0 head treatment.").allowed(&["madelung", "mini-bz", "sphere"]).d("madelung"),
        k("crpa.neighbors", "count", "R shells beyond on-site (only 0 is implemented).").d(0),
        k("crpa.spin", "-", "Spin handling (spin-unpolarized densities only).").allowed(&["auto"]).d("auto"),
        k("crpa.gap_floor_ha", "Ha", "Floor of the constrained-gap guard |D|.").d(1e-6),
        k("crpa.band_block", "count", "Right bands per transition unit.").d(32),
        k("crpa.occupation_floor", "dimensionless", "Occupation floor of the left band list, as a fraction of the channel maximum (0 = every f > 0).")
            .d(1e-12),
        // [transport]
        k("transport", "-", "3D bulk non-magnetic NC pure-PW linearized Boltzmann electronic transport in CRTA (task transport, ADR 0073; default tricubic_hermite qualified for tested fixed-mu bcc Na and n-type MgO only; p-type/degenerate VBM and unverified radial rules rejected fail-closed)."),
        k("transport.temperatures_k", "K", "Evaluation temperatures (positive finite values).").d(json!([300.0])),
        k("transport.mu_ev", "eV", "Chemical potentials relative to mu_reference.").d(json!([0.0])),
        k("transport.mu_reference", "-", "Energy reference for mu_ev (fermi solves uniquely resolved mu_0(T) under the selected quadrature and rejects wide-gap f64 plateaus; use vbm or absolute for fixed-mu semiconductor runs).").allowed(&["fermi", "absolute", "vbm"]).d("fermi"),
        k("transport.k_mesh", "count", "Uniform full-BZ k mesh [nx, ny, nz] (no symmetry reduction; each dimension >= 2 for default tricubic_hermite).").rule("[nscf].k_mesh or [basis].kgrid when absent"),
        k("transport.k_shift", "dimensionless", "Monkhorst-Pack shift [sx, sy, sz] (each 0.0 or 0.5).").d(json!([0.0, 0.0, 0.0])),
        k("transport.bands", "count", "NSCF bands per k point.").rule("ceil(electrons / 2) + 8, clamped to smallest k basis"),
        k("transport.band_solver", "-", "NSCF eigensolver.").allowed(&["dense", "davidson", "chebyshev"]).d("dense"),
        k("transport.eigen_tolerance_ha", "Ha", "Fresh NSCF residual certificate per band.").d(1e-10),
        k("transport.degeneracy_tolerance_ha", "Ha", "Eigenvalue spacing below which adjacent bands form a degenerate cluster (fail-closed in thermal window, including p-type/degenerate VBM).").d(1e-5),
        k("transport.thermal_window_kt", "dimensionless", "Required headroom (e_top - mu) / (k_B T) above mu.").d(20.0),
        k("transport.singular_rcond", "dimensionless", "Minimum reciprocal condition number lambda_min / lambda_max of L_0.").d(1e-12),
        k("transport.hr", "path", "Uncompressed MgO O 2p subspace_hr.dat with adjacent subspace.json, relative to the input.").rule("required only for wannier_subspace"),
        k("transport.quadrature", "-", "Brillouin-zone k-space quadrature scheme (tricubic_hermite: default qualified route for tested 3D non-magnetic NC pure-PW fixed-mu bcc Na and n-type MgO only; direct: diagnostic/unconverged uninterpolated sum for formula and same-grid reference only, not supported production accuracy).").allowed(&["tricubic_hermite", "direct","wannier_subspace"]).d("tricubic_hermite"),
        k("transport.subgrid", "count", "Per-axis sub-cell subdivisions for tricubic_hermite quadrature.").rule("default 12 for tricubic_hermite; disallowed with direct"),
        // [relax]
        k("relax", "-", "Ionic and variable-cell relaxation (tasks relax, cell-relax)."),
        k("relax.method", "-", "Optimizer (precon_lbfgs: ions mode only).").d(r("method")),
        k("relax.mode", "-", "Degrees of freedom: ions, cell, or ions and cell.").d(r("mode")),
        k("relax.cell_dofs", "-", "Allowed cell deformations in cell modes.").d(r("cell_dofs")),
        k("relax.fixed_axes", "-", "Lattice axes kept fixed in cell modes.").d(r("fixed_axes")),
        k("relax.pressure_ha_bohr3", "Ha/Bohr^3", "External pressure of variable-cell relaxation.").d(r("pressure_ha_bohr3")),
        k("relax.stress_tol_ha_bohr3", "Ha/Bohr^3", "Stress convergence tolerance (cell modes).").d(r("stress_tol_ha_bohr3")),
        k("relax.pulay_warning_ha_bohr3", "Ha/Bohr^3", "Cutoff (Pulay) stress level above which a warning is written.").d(r("pulay_warning_ha_bohr3")),
        k("relax.rebuild_every", "count", "Rebuild the basis every N cell steps (0 = never).").d(r("rebuild_every")),
        k("relax.force_tol_ha_bohr", "Ha/Bohr", "Force convergence tolerance (0.02 eV/Angstrom by default).").d(r("force_tol_ha_bohr")),
        k("relax.force_criterion", "-", "Force measure: largest atomic force norm or largest component.").d(r("force_criterion")),
        k("relax.energy_tol_ha", "Ha", "Optional energy-change requirement together with the force test.")
            .rule("ions mode: no energy test; cell modes: 1e-8 Ha"),
        k("relax.max_steps", "count", "Maximum relaxation steps.").d(r("max_steps")),
        k("relax.max_displacement_bohr", "Bohr", "Largest atomic displacement per step.").d(r("max_displacement_bohr")),
        k("relax.trust_radius_bohr", "Bohr", "Trust radius of the quasi-Newton step.").d(r("trust_radius_bohr")),
        k("relax.warm_start", "-", "Start each SCF from the previous step's state.").d(r("warm_start")),
        k("relax.augmented_warm_start", "-", "USPP/PAW only (opt-in): start each step from the previous step's orbitals, S-orthonormalized and with density, becsum and PAW occupancies rebuilt at the new geometry; a refused seed falls back to the cold start, named in the frame's start_fallback. Off: every USPP/PAW step starts cold.")
            .d(json!(false))
            .note("requires warm_start = true and a USPP or PAW species; not with start_extrapolation; unpolarized fixed occupations (as every relaxation)"),
        k("relax.fire_dt", "Angstrom/sqrt(eV)", "FIRE initial time step (ASE FIRE units).").d(r("fire_dt")),
        k("relax.fire_dt_max", "Angstrom/sqrt(eV)", "FIRE maximum time step (ASE FIRE units).").d(r("fire_dt_max")),
        k("relax.start_extrapolation", "-", "Start-density predictor between ionic steps (ions mode, with warm_start).").d(r("start_extrapolation")),
        k("relax.fixed", "-", "Atoms with frozen Cartesian components.").d(r("fixed"))
            .note("not together with per-atom fixed flags of [structure] or POSCAR selective dynamics"),
        k("relax.fixed[].atom", "index", "Zero-based atom index."),
        k("relax.fixed[].components", "-", "Frozen Cartesian components [x, y, z].").d(json!([true, true, true])),
        // [dispersion]
        k("dispersion", "-", "Grimme D3 dispersion correction (build feature dftd3)."),
        k("dispersion.method", "-", "Damping function.").allowed(&["d3bj", "d3zero"]),
        k("dispersion.s6", "dimensionless", "D3 s6 coefficient.").rule("the library's parameters for the functional"),
        k("dispersion.s8", "dimensionless", "D3 s8 coefficient.").rule("the library's parameters for the functional"),
        k("dispersion.s9", "dimensionless", "Three-body (ATM) scaling.").d(1.0),
        k("dispersion.a1", "dimensionless", "BJ damping a1 (d3bj).").rule("the library's parameters for the functional"),
        k("dispersion.a2", "Bohr", "BJ damping a2 (d3bj).").rule("the library's parameters for the functional"),
        k("dispersion.rs6", "dimensionless", "Zero-damping rs6 (d3zero).").rule("the library's parameters for the functional"),
        k("dispersion.rs8", "dimensionless", "Zero-damping rs8 (d3zero).").rule("the library's parameters for the functional"),
        k("dispersion.alpha6", "dimensionless", "Zero-damping exponent alpha6.").d(14.0),
        k("dispersion.library", "path", "simple-dftd3 shared library.").rule("BAANDI_DFTD3_LIB, else the platform default name"),
        // [hubbard] (Dudarev DFT+U, ADR 0066)
        k("hubbard", "-", "Opt-in DFT+U on the reference spin or Fermi-Dirac driver.")
            .excl(&["mixed_basis"]),
        k("hubbard.form", "-", "DFT+U functional.").allowed(&["dudarev"]).d("dudarev"),
        k("hubbard.projector", "-", "Projector representation.").allowed(&["ortho-atomic", "atomic"]).d("ortho-atomic"),
        k("hubbard.mixing", "-", "Joint density and occupation mixing. Opt-in joint-delayed skips prior secants for iterations 1–3 with active U on collinear pure PW. Lagged is for A/B tests.")
            .allowed(&["joint", "joint-delayed", "lagged"]).d("joint"),
        k("hubbard.site", "-", "One or more Hubbard shell declarations per input.")
            .rule("required with [hubbard]"),
        k("hubbard.site[].species", "-", "Pseudopotential species label of the correlated sites."),
        k("hubbard.site[].shell", "-", "UPF PP_CHI label such as 3D; give exactly one of shell or l.")
            .rule("required unless l is given"),
        k("hubbard.site[].l", "dimensionless", "Angular momentum channel from 0 to 3; give exactly one of shell or l.")
            .rule("required unless shell is given"),
        k("hubbard.site[].channel", "-", "UPF PP_CHI label to disambiguate l when needed.")
            .req(&["hubbard.site[].l"]).rule("absent: resolve the unique channel"),
        k("hubbard.site[].u_ev", "eV", "Hubbard U; give exactly one of u_ev or u_ha.")
            .rule("required unless u_ha is given"),
        k("hubbard.site[].u_ha", "Ha", "Hubbard U; give exactly one of u_ev or u_ha.")
            .rule("required unless u_ev is given"),
        k("hubbard.site[].j_ev", "eV", "Hubbard J in U_eff = U - J; at most one J key.")
            .excl(&["hubbard.site[].j_ha"]).rule("0 if neither J key is given"),
        k("hubbard.site[].j_ha", "Ha", "Hubbard J in U_eff = U - J; at most one J key.")
            .excl(&["hubbard.site[].j_ev"]).rule("0 if neither J key is given"),
        k("hubbard.site[].u_source", "-", "Reserved cRPA handoff; rejected by DFTU-1.")
            .rule("absent: give u_ev or u_ha"),
        // [mixed_basis] (Track A PW+AO, ADR 0065)
        k("mixed_basis", "-", "Opt-in PW + AO mixed-basis solver; absent = pure plane waves."),
        k("mixed_basis.ecutaug_ry", "Ry", "Augmentation cutoff of the AO enrichment; must exceed basis.ecutwfc_ry."),
        k("mixed_basis.enrichment", "-", "AO enrichment functions.").allowed(&["pswfc", "pswfc_radial_deriv", "contracted_gaussian"]).d("pswfc"),
        k("mixed_basis.overlap_threshold", "dimensionless", "Overlap eigenvalue threshold for truncating near-dependent functions.").d(1e-10),
        k("mixed_basis.truncation_force_policy", "-", "Forces when the overlap is truncated.").allowed(&["fail_closed", "exact_daleckii_krein"]).d("fail_closed"),
        k("mixed_basis.dense_solver_max_dim", "count", "Largest mixed-basis dimension solved densely.").d(768),
        k("mixed_basis.species", "-", "Species labels that receive AO enrichment.").rule("absent: every species"),
        k("mixed_basis.gaussian_shells", "-", "Analytic Gaussian shells; only with enrichment = \"contracted_gaussian\".").rule("absent"),
        k("mixed_basis.gaussian_shells[].species", "-", "Species label of the shell."),
        k("mixed_basis.gaussian_shells[].l", "-", "Angular momentum of the shell."),
        k("mixed_basis.gaussian_shells[].alpha_bohr_inv2", "Bohr^-2", "Gaussian exponent."),
        // [solvation]
        k("solvation", "-", "Implicit continuum solvation (generalized Poisson / linearized Poisson-Boltzmann)."),
        k("solvation.model", "-", "Cavity model.").allowed(&["vaspsol", "sccs"]).d("vaspsol"),
        k("solvation.epsilon_bulk", "dimensionless", "Bulk relative permittivity of the solvent.").d(solv.params.epsilon_bulk),
        k("solvation.nc_bohr3", "Bohr^-3", "VASPsol cavity density threshold n_c.").d(vaspsol_nc)
            .excl(&["solvation.rho_min_bohr3", "solvation.rho_max_bohr3", "solvation.log_epsilon"]).note("vaspsol only"),
        k("solvation.sigma", "dimensionless", "VASPsol cavity width (in ln n).").d(vaspsol_sigma)
            .excl(&["solvation.rho_min_bohr3", "solvation.rho_max_bohr3", "solvation.log_epsilon"]).note("vaspsol only"),
        k("solvation.rho_min_bohr3", "Bohr^-3", "SCCS lower density threshold.").d(sccs_min)
            .excl(&["solvation.nc_bohr3", "solvation.sigma"]).note("sccs only"),
        k("solvation.rho_max_bohr3", "Bohr^-3", "SCCS upper density threshold.").d(sccs_max)
            .excl(&["solvation.nc_bohr3", "solvation.sigma"]).note("sccs only"),
        k("solvation.log_epsilon", "-", "SCCS: interpolate ln(epsilon) instead of epsilon.").d(sccs_log)
            .excl(&["solvation.nc_bohr3", "solvation.sigma"]).note("sccs only"),
        k("solvation.kappa_inv_bohr", "Bohr^-1", "Inverse Debye screening length kappa of the electrolyte (0 = no electrolyte).").d(solv.params.kappa_inv_bohr),
        k("solvation.tau_ha_bohr2", "Ha/Bohr^2", "Effective cavity surface tension.").d(solv.params.tau_ha_bohr2),
        k("solvation.beta_ha_bohr3", "Ha/Bohr^3", "Cavity volume coefficient.").d(solv.params.beta_ha_bohr3),
        k("solvation.solver", "-", "Poisson solver.").allowed(&["direct_pcg", "fisicaro_pcg"]).d("direct_pcg"),
        k("solvation.tolerance", "dimensionless", "Relative L2 residual tolerance of the Poisson solver.").d(solv.solver.tolerance),
        k("solvation.max_iterations", "count", "Poisson solver iterations.").d(solv.solver.max_iterations),
        k("solvation.warm_start", "-", "Start each Poisson solve from the previous solution.").d(solv.solver.warm_start),
        k("solvation.adaptive_tolerance", "-", "Tie the Poisson tolerance to the SCF progress.").d(solv.adaptive_tolerance),
        k("solvation.ionic_width_bohr", "Bohr", "Gaussian width of the ionic charges in the solvation electrostatics.").d(solv.ionic_width_bohr),
        // [embedding]
        k("embedding", "-", "Electrostatic QM/MM charges and/or DFT-CES grid coupling (not with [solvation]).")
            .excl(&["solvation"]),
        k("embedding.mm_charges", "-", "Classical charge sites.").d(json!([])),
        k("embedding.mm_charges[].charge_e", "e", "Site charge."),
        k("embedding.mm_charges[].fractional", "fractional", "Site position in lattice fractions.").excl(&["embedding.mm_charges[].cartesian_bohr"])
            .rule("required unless cartesian_bohr is given"),
        k("embedding.mm_charges[].cartesian_bohr", "Bohr", "Cartesian site position.").excl(&["embedding.mm_charges[].fractional"])
            .rule("required unless fractional is given"),
        k("embedding.mm_charges[].sigma_bohr", "Bohr", "Gaussian width of the site charge (0 = point charge).").d(0.0),
        k("embedding.rho_mm_cube", "path", "Cube file of the MM charge density (DFT-CES), on the run's FFT grid.").rule("absent: no grid density"),
        k("embedding.v_pauli_cube", "path", "Cube file of the Pauli repulsion potential (Ha), on the run's FFT grid.").rule("absent: no Pauli potential"),
        k("embedding.ewald_eta", "Bohr^-1", "Ewald splitting parameter of the QM-MM cross sum.").rule("sqrt(pi) / Omega^(1/3)"),
        k("embedding.ewald_tail_target", "dimensionless", "Truncation target of the QM-MM Ewald sum, in (0, 1).")
            .d(dft_physics::embedding::DEFAULT_EWALD_TAIL_TARGET),
        // [md], [md.lammps] & [md.bomd]
        k("md", "-", "Molecular dynamics configuration (`[md.lammps]` for `baandi ces`, `[md.bomd]` for native `baandi md`)."),
        k("md.bomd", "-", "Native fixed-cell Born-Oppenheimer molecular dynamics settings (`baandi md`, bounded v3 NVE and fixed-cell NVT CSVR)."),
        k("md.bomd.ensemble", "-", "Thermodynamic ensemble: microcanonical `nve` or fixed-cell canonical Bussi-Donadio-Parrinello CSVR `nvt_csvr` (NPT/barostats are deferred).").d("nve"),
        k("md.bomd.dt_fs", "fs", "Integration time step (finite and > 0).").d(1.0),
        k("md.bomd.steps", "steps", "Number of propagation steps (total frames = steps + 1).").d(100),
        k("md.bomd.initial_velocities", "-", "Initial nuclear velocity preparation mode.").d("zero"),
        k("md.bomd.temperature_k", "K", "Target temperature for Maxwell-Boltzmann initial velocities.").rule("required when initial_velocities = \"maxwell_boltzmann\""),
        k("md.bomd.seed", "-", "Deterministic PRNG seed for Maxwell-Boltzmann initial velocities.").d(0),
        k("md.bomd.velocities", "Bohr/a.u. or A/fs", "Explicit per-atom Cartesian velocities (one [vx, vy, vz] per atom).").rule("required when initial_velocities is explicit_bohr_per_au or explicit_ang_per_fs"),
        k("md.bomd.remove_com_momentum", "-", "Remove net center-of-mass momentum at initialization (for N > 1) and use dof = 3N - 3 for temperature and CSVR active DOF.").d(true),
        k("md.bomd.thermostat_temperature_k", "K", "Target bath temperature for fixed-cell canonical NVT CSVR dynamics (finite and > 0; rejected for ensemble = \"nve\").").rule("required when ensemble = \"nvt_csvr\"; rejected for ensemble = \"nve\""),
        k("md.bomd.thermostat_tau_fs", "fs", "CSVR thermostat relaxation time constant tau for fixed-cell canonical NVT CSVR dynamics (finite and > 0; rejected for ensemble = \"nve\").").rule("required when ensemble = \"nvt_csvr\"; rejected for ensemble = \"nve\""),
        k("md.bomd.thermostat_seed", "-", "Deterministic SplitMix64 PRNG seed for fixed-cell canonical NVT CSVR dynamics (rejected for ensemble = \"nve\").").rule("0 when ensemble = \"nvt_csvr\"; rejected for ensemble = \"nve\""),
        k("md.bomd.warm_start", "-", "Reuse the previous step's in-memory electronic seed to warm-start the next SCF.")
            .d(true)
            .note("restart.json (version 3, bounded O(N_atoms) latest state + running summary + 19-column md.csv/trajectory.extxyz stream watermarks) is nuclear-only (IonicSeed is not persisted across process restarts): default warm_start = true resumes with a fresh (cold) SCF on the first resumed step and then reuses the electronic seed on subsequent steps; bit-exact split-resume continuity is reserved strictly for qualified warm_start = false fixtures"),
        k("md.bomd.mass_overrides_amu", "u", "Explicit per-species atomic mass overrides in unified atomic mass units (u / amu)."),
        k("md.bomd.mass_overrides_amu.*", "u", "Atomic mass override in unified atomic mass units (u / amu, finite and > 0)."),
        k("md.lammps", "-", "Runtime-loaded LAMMPS shared library and MD sampling settings (ADR 0068)."),
        k("md.lammps.library_path", "path", "Path to liblammps shared library (highest priority; relative to input file directory).").rule("absent: fall back to --config, ~/.baandi.conf, then BAANDI managed cache"),
        k("md.lammps.input_script", "path", "LAMMPS setup script executed before the fix external MD run (relative to input file directory).").rule("absent: require pre-configured LAMMPS script in workflow"),
        k("md.lammps.units", "-", "LAMMPS unit system at the BAANDI callback boundary.").d("real"),
        k("md.lammps.mpi_mode", "-", "Required LAMMPS library MPI build mode (auto, serial, mpi).").d("auto"),
        k("md.lammps.working_dir", "-", "Working directory for LAMMPS script execution (cwd: caller directory [default]; script_dir: input_script parent directory, keeping --output-dir anchored to caller CWD).").d("cwd"),
        k("md.lammps.session_mode", "-", "LAMMPS session lifecycle across outer CES iterations (fresh: new instance per iteration [default]; reuse_reset: opt-in clear + script replay guarded by static nested-command auditing and live runtime variable-table checks).").d("fresh"),
        k("md.lammps.fix_id", "-", "Identifier of the `fix external pf/callback` command in the LAMMPS script.").d("ces_ext"),
        k("md.lammps.equil_steps", "steps", "Equilibration MD steps with QM forces applied before grid averaging.").d(0),
        k("md.lammps.average_steps", "steps", "Production MD steps over which MM densities are averaged.").d(100),
        k("md.lammps.sample_interval", "steps", "Sampling interval in timesteps during average_steps.").d(1),
        k("md.lammps.supercell_factor", "count", "Supercell replication factor dividing accumulated MM densities.").d(1),
        k("md.lammps.species_types", "-", "Map from 1-based LAMMPS atom type ID string to chemical symbol (for DFT-CES2 Pauli/polarizability)."),
        k("md.lammps.species_types.*", "-", "Chemical symbol (e.g. O, H) for the given 1-based LAMMPS atom type."),
        k("md.lammps.tip4p", "-", "Optional TIP4P rigid-water virtual M-site geometry (electrostatic/induction on M-site, Pauli on O, chain-rule force split)."),
        k("md.lammps.tip4p.oxygen_type", "index", "1-based LAMMPS atom type ID of TIP4P oxygen atoms."),
        k("md.lammps.tip4p.hydrogen_type", "index", "1-based LAMMPS atom type ID of TIP4P hydrogen atoms (bonded at IDs O+1, O+2)."),
        k("md.lammps.tip4p.bond_length_bohr", "Bohr", "TIP4P O-H bond length.").d(0.9572 / 0.529_177_210_903),
        k("md.lammps.tip4p.angle_deg", "deg", "TIP4P H-O-H bond angle in degrees.").d(104.52),
        k("md.lammps.tip4p.om_distance_bohr", "Bohr", "TIP4P O-M virtual charge site distance.").d(0.1546 / 0.529_177_210_903),
        // [ces]
        k("ces", "-", "DFT-CES / DFT-CES2 mean-field QM<->MD outer-loop controls (`baandi ces`, ADR 0068)."),
        k("ces.mode", "-", "Coupling formulation: dft-ces (electrostatic) or dft-ces2 (electrostatic + induction + Pauli).").d("dft-ces2"),
        k("ces.max_iterations", "count", "Maximum outer QM<->MD self-consistency iterations.").d(6),
        k("ces.energy_tol_ha", "Ha", "Convergence threshold on double-counting-free internal QM energy change.").d(1.6e-4),
        k("ces.density_tol", "e/Bohr^3", "Convergence threshold on L_inf change of mixed rho_MM grid.").d(1.0e-4),
        k("ces.mixing_beta", "dimensionless", "Linear mixing factor in (0, 1] for MM grids between outer iterations.").d(1.0),
        k("ces.charge_smearing_bohr", "Bohr", "Optional isotropic Gaussian smearing width applied to <rho_MM> (0 = none).").d(0.0),
        k("ces.enable_induction", "-", "Enable 2nd-order MM induced-dipole polarization and bound charge in dft-ces2 mode.").d(true),
        k("ces.dipole_correction", "-", "Optional slab dipole correction (`dipc2`) inserting a neutralizing dipole sheet on <rho_MM>."),
        k("ces.dipole_correction.axis", "index", "Zero-based lattice axis normal to the slab (0=x, 1=y, 2=z)."),
        k("ces.dipole_correction.position_frac", "fractional", "Fractional plane position in (0, 1) for the neutralizing dipole sheet."),
        k("ces.bj_dispersion", "-", "Optional QM-MM Becke-Johnson damped C6 dispersion pairs evaluated in Rust (`bjdisp`).").d(json!([])),
        k("ces.bj_dispersion[].qm_species", "-", "QM atomic species symbol (e.g. Mg, O, C, Pt)."),
        k("ces.bj_dispersion[].mm_type", "index", "1-based LAMMPS atom type ID of the MM partner."),
        k("ces.bj_dispersion[].c6_au", "Ha*Bohr^6", "Becke-Johnson C6 dispersion coefficient in atomic units (>= 0)."),
        k("ces.bj_dispersion[].r0_bohr", "Bohr", "Becke-Johnson damping radius R0 (> 0)."),
        k("ces.bj_dispersion[].cutoff_bohr", "Bohr", "Real-space cutoff radius (> 0).").d(15.0 / 0.529_177_210_903),
        k("ces.bj_dispersion[].shift_cutoff", "-", "Shift pair dispersion energy to zero at cutoff_bohr.").d(true),
        k("ces.qm_parallel", "-", "QM execution policy: root control or collective NC pure-PW MPI SCF.").d("root"),
        k("ces.qm_relax", "-", "Run QM ionic relaxation (`[relax]`) inside CES outer iterations (iter >= 1).").d(false),
        k("ces.pauli_species", "-", "Optional per-species overrides for DFT-CES2 Pauli repulsion and polarizability.").d(json!([])),
        k("ces.pauli_species[].symbol", "-", "Chemical element symbol (e.g. O, H)."),
        k("ces.pauli_species[].repulsion_a_au", "Ha*Bohr^3", "Pauli repulsion amplitude a_b in atomic units (>= 0)."),
        k("ces.pauli_species[].polarizability_alpha_bohr3", "Bohr^3", "Isotropic atomic polarizability alpha_b (>= 0)."),
        // [phonon]
        k("phonon", "-", "Native phonon settings (`baandi phonon`, Phase 1B central FD default or opt-in Phase 1 DFPT, symmetry off)."),
        k("phonon.method", "-", "Phonon calculation method: `finite_difference` (default #210 supercell central FD) or `dfpt` (opt-in #228 primitive-cell linear response for NC pure-PW LDA insulators).")
            .d("finite_difference"),
        k("phonon.displacement_bohr", "Bohr", "Cartesian central finite-difference displacement amplitude (finite and > 0; used by finite_difference).").d(dft_engine::phonon::DEFAULT_DISPLACEMENT_BOHR),
        k("phonon.supercell", "count", "Supercell replication factors [N1, N2, N3] along primitive lattice vectors (each >= 1).")
            .d(json!([1, 1, 1]))
            .note("for finite_difference, [basis] kgrid / kpoints are interpreted in the supercell reciprocal basis (`supercell_reciprocal`) and [1, 1, 1] supports only Gamma modulo integer reciprocal vectors (q in Z^3); for dfpt, supercell must be [1, 1, 1] because arbitrary q-points are solved directly on the primitive cell"),
        k("phonon.asr", "-", "Acoustic sum rule projection mode (`none`, `simple`, or `iterative`).").d("simple"),
        k("phonon.asr_max_iterations", "count", "Maximum iterations when `phonon.asr = \"iterative\"`.")
            .d(dft_engine::phonon::DEFAULT_ASR_MAX_ITERATIONS)
            .note("if iterative ASR reaches asr_max_iterations without converging below asr_tolerance, outputs explicitly report asr_converged = false, asr_status = \"not_converged\", and a non-null asr_warning"),
        k("phonon.asr_tolerance", "Ha/Bohr^2", "Residual tolerance when `phonon.asr = \"iterative\"`.").d(dft_engine::phonon::DEFAULT_ASR_TOLERANCE_HA_BOHR2),
        k("phonon.symmetrize_force_constants", "-", "Symmetrize force constants 0.5*(Phi + Phi^T) before dynamical-matrix assembly (finite_difference; raw asymmetry is always recorded).").d(true),
        k("phonon.q_points", "fractional", "Explicit fractional wavevectors in the primitive reciprocal lattice (ignored when q_path or q_grid is set).")
            .d(json!([[0.0, 0.0, 0.0]]))
            .note("for finite_difference with supercell = [1, 1, 1], only Gamma modulo integer reciprocal vectors (q in Z^3) is accepted; for dfpt, arbitrary primitive fractional q-points are solved directly"),
        k("phonon.q_grid", "count", "Optional uniform Gamma-centered primitive fractional q-mesh [nq1, nq2, nq3] (each >= 1; DFPT only, mutually exclusive with q_path).")
            .excl(&["phonon.q_path"])
            .rule("absent: evaluate phonon.q_path or phonon.q_points")
            .note("rejected fail-closed when phonon.method = \"finite_difference\""),
        k("phonon.q_path", "-", "Optional piecewise high-symmetry reciprocal path in primitive fractional coordinates.")
            .excl(&["phonon.q_grid"])
            .rule("absent: evaluate phonon.q_grid or phonon.q_points")
            .note("for finite_difference with supercell = [1, 1, 1], non-Gamma path points are rejected fail-closed before any force evaluation; for dfpt, every point along the path is solved directly on the primitive cell"),
        k("phonon.q_path[].label", "-", "High-symmetry point label (e.g. G, X, L)."),
        k("phonon.q_path[].fractional", "fractional", "Fractional reciprocal-space coordinates of the vertex."),
        k("phonon.q_path[].break_before", "-", "Start a new disconnected path segment at this vertex.").d(false),
        k("phonon.q_path_intervals", "count", "Subdivisions per connected segment when `phonon.q_path` is provided.").d(20),
        k("phonon.q_path_spacing", "Bohr^-1", "Optional maximum reciprocal spacing when `phonon.q_path` is provided.").rule("absent: use phonon.q_path_intervals"),
        k("phonon.warm_start", "-", "Reuse the equilibrium electronic seed for every +-delta displacement without cross-contaminating displacements (finite_difference).").d(true),
        k("phonon.evaluate_equilibrium", "-", "Evaluate equilibrium forces and energy at delta = 0 before displacements (finite_difference).").d(true),
        k("phonon.mass_overrides_amu", "u", "Explicit per-species atomic mass overrides in unified atomic mass units (u / amu)."),
        k("phonon.mass_overrides_amu.*", "u", "Atomic mass override in unified atomic mass units (u / amu, finite and > 0)."),
        k("phonon.dfpt_sternheimer_tol", "Ha", "DFPT Sternheimer preconditioned CG projected-residual tolerance (finite and > 0; DFPT only).")
            .d(dft_engine::dfpt::DEFAULT_STERNHEIMER_TOLERANCE)
            .note("rejected fail-closed when phonon.method = \"finite_difference\""),
        k("phonon.dfpt_scf_tol", "Ha", "DFPT self-consistent induced-potential L2 convergence tolerance (finite and > 0; DFPT only).")
            .d(dft_engine::dfpt::DEFAULT_DFPT_SCF_TOLERANCE)
            .note("rejected fail-closed when phonon.method = \"finite_difference\""),
        k("phonon.dfpt_max_iterations", "count", "Maximum self-consistent DFPT iterations per (q, kappa, alpha) mode (>= 1; DFPT only).")
            .d(dft_engine::dfpt::DEFAULT_DFPT_MAX_ITERATIONS)
            .note("rejected fail-closed when phonon.method = \"finite_difference\""),
        k("phonon.dfpt_mixing_beta", "dimensionless", "DFPT Anderson/Broyden linear-response mixing damping parameter beta in (0, 1] (DFPT only).")
            .d(dft_engine::dfpt::DEFAULT_DFPT_MIXING_BETA)
            .note("rejected fail-closed when phonon.method = \"finite_difference\""),
        k("phonon.dfpt_max_cg_iterations", "count", "Maximum preconditioned CG iterations per DFPT Sternheimer solve (>= 1; DFPT only).")
            .d(dft_engine::dfpt::DEFAULT_STERNHEIMER_MAX_ITERATIONS)
            .note("rejected fail-closed when phonon.method = \"finite_difference\""),
        // [task]
        k("task", "-", "Job run by a bare `baandi` / `baandi FILE.toml` / `baandi -i FILE` (alias subcommands ignore it)."),
        k("task.type", "-", "Job to run.").d("scf").note("relax / cell-relax need [relax]; md needs [md.bomd]; phonon needs [phonon]; workflow needs [workflow]; negf-poisson-3d-model needs [negf_poisson_3d_model]; negf needs [negf]; none selects its task without task.type"),
        k("task.resume", "-", "relax / cell-relax / md: continue from restart.json in the output directory.")
            .d(false)
            .note("for md, restart.json uses bounded O(N_atoms) schema version 3 (latest nuclear state including thermostat RNG/heat, running summary statistics, and byte/SHA-256 watermarks for append-only 19-column md.csv and trajectory.extxyz; no embedded frame history) bounded at 512 MiB before atomic replacement; legacy version 1 (full-history) and version 2 (17-column NVE CSV / pre-NVT) restart.json files are rejected fail-closed before strict payload decoding without mutation, auto-migration, mixed-width append, or conversion to NVT — in-flight v2 runs retain their original v2 binary and input, and any future migration requires a new output segment and separate approval; IonicSeed is not persisted across process restarts, so default md.bomd.warm_start = true runs a cold SCF on the first resumed step and re-acquires warm-start on subsequent steps, while warm_start = false is bit-exact across split/resume"),
        k("task.checkpoint_dir", "path", "nscf / rpa: per-k or per-q checkpoint directory.").rule("absent: no checkpoints"),
        // [workflow]
        k("workflow", "-", "Shared typed multi-stage TOML workflow (demonstrator v1: fixed-occupation nonmagnetic single-rank SCF -> Bands and DOS, sharing certified upstream SCF artifacts)."),
        k("workflow.cache", "-", "Certified SCF artifact cache policy: reuse (content-addressed immutable cache) or off (in-run sharing only).")
            .d("reuse"),
        k("workflow.cache_dir", "path", "Directory for immutable content-addressed certified SCF artifacts (disjoint from stage output directories).")
            .rule("absent: <output.directory>/.workflow-cache"),
        k("workflow.stages", "-", "Explicit ordered stage declarations (`[[workflow.stages]]`, topological DAG, no cycles)."),
        k("workflow.stages[].id", "-", "Unique ASCII stage identifier (`[A-Za-z0-9_-]{1,64}`)."),
        k("workflow.stages[].kind", "-", "Stage kind (`scf`, `bands`, `dos`)."),
        k("workflow.stages[].depends_on", "-", "Upstream `scf` stage id required by downstream `bands` / `dos` stages (forbidden on `scf`).")
            .rule("absent: none (required for bands/dos, forbidden for scf)"),
        k("workflow.stages[].output_subdir", "path", "Optional relative output subdirectory under the run/sample output root.")
            .rule("absent: stages/<id>"),
        k("workflow.stages[].bands_nbands", "count", "Per-stage override of `bands.nbands` (`kind = \"bands\"` only).")
            .rule("absent: inherit [bands] or sample override"),
        k("workflow.stages[].bands_points_per_segment", "count", "Per-stage override of `bands.points_per_segment` (`kind = \"bands\"` only).")
            .rule("absent: inherit [bands] or sample override"),
        k("workflow.stages[].dos_kgrid", "count", "Per-stage override of `dos.dos_kgrid` `[nk1, nk2, nk3]` (`kind = \"dos\"` only).")
            .rule("absent: inherit [dos] or sample override"),
        k("workflow.stages[].dos_sigma_ev", "eV", "Per-stage override of `dos.sigma_ev` (`kind = \"dos\"` only).")
            .rule("absent: inherit [dos] or sample override"),
        k("workflow.stages[].dos_spacing_ev", "eV", "Per-stage override of `dos.spacing_ev` (`kind = \"dos\"` only).")
            .rule("absent: inherit [dos] or sample override"),
        k("workflow.stages[].dos_nbands", "count", "Per-stage override of `dos.nbands` (`kind = \"dos\"` only).")
            .rule("absent: inherit [dos] or sample override"),
        k("workflow.samples", "-", "Optional explicit named samples / parameter sweeps (`[[workflow.samples]]`; no implicit Cartesian expansion).")
            .rule("absent: single unparameterized workflow run"),
        k("workflow.samples[].id", "-", "Unique ASCII sample identifier (`[A-Za-z0-9_-]{1,64}`); writes to `samples/<id>/`."),
        k("workflow.samples[].ecutwfc_ry", "Ry", "Sample override of `basis.ecutwfc_ry` (changes SCF physics and `scf_id`).")
            .rule("absent: inherit [basis].ecutwfc_ry"),
        k("workflow.samples[].kgrid", "count", "Sample override of `basis.kgrid` `[nk1, nk2, nk3]` (clears `basis.kpoints`; changes SCF physics and `scf_id`).")
            .rule("absent: inherit [basis] k-point specification"),
        k("workflow.samples[].bands_nbands", "count", "Sample override of `bands.nbands` (preserves `scf_id`).")
            .rule("absent: inherit [bands].nbands"),
        k("workflow.samples[].bands_points_per_segment", "count", "Sample override of `bands.points_per_segment` (preserves `scf_id`).")
            .rule("absent: inherit [bands].points_per_segment"),
        k("workflow.samples[].dos_kgrid", "count", "Sample override of `dos.dos_kgrid` (preserves `scf_id`).")
            .rule("absent: inherit [dos].dos_kgrid"),
        k("workflow.samples[].dos_sigma_ev", "eV", "Sample override of `dos.sigma_ev` (preserves `scf_id`).")
            .rule("absent: inherit [dos].sigma_ev"),
        k("workflow.samples[].dos_spacing_ev", "eV", "Sample override of `dos.spacing_ev` (preserves `scf_id`).")
            .rule("absent: inherit [dos].spacing_ev"),
        k("workflow.samples[].dos_nbands", "count", "Sample override of `dos.nbands` (preserves `scf_id`).")
            .rule("absent: inherit [dos].nbands"),
        // [preflight]
        k("preflight", "-", "Optional advisory structure checks (findings, no change of the input)."),
        k("preflight.minimum_distance_bohr", "Bohr", "Warn when two atoms are closer.").rule("absent: no check"),
        k("preflight.minimum_volume_bohr3", "Bohr^3", "Warn when the cell volume is smaller.").rule("absent: no check"),
        k("preflight.minimum_volume_ratio", "dimensionless", "Warn when volume / (|a1||a2||a3|) is smaller (cell skew; at most 1).")
            .rule("absent: no check"),
        k("preflight.slab_axis", "index", "Zero-based lattice axis normal to a slab.").rule("absent: no slab check"),
        k("preflight.minimum_vacuum_bohr", "Bohr", "Warn when the vacuum gap along slab_axis is smaller.").req(&["preflight.slab_axis"])
            .rule("absent: no check"),
        k("preflight.maximum_k_spacing_inverse_bohr", "Bohr^-1", "Warn when the k-mesh spacing is larger.").rule("absent: no check"),
        // [performance], [profile]
        k("performance", "-", "Numerical and path switches by registry name (environment > input > default)."),
        k("profile", "-", "Measurement switches (clocks, counters, captures); never change the arithmetic."),
    ]
    .into_iter()
    .map(|mut key| {
        if key.path.starts_with("structure") || key.path == "pseudopotentials.dir" {
            key.origin = Origin::Raw;
        }
        key
    })
    .collect()
}

/// Switch keys of `[performance]` and `[profile]` from the registry.
/// Registry switches whose default depends on the MKL build feature:
/// (environment name, pure-build default, MKL-build default). The test
/// `build_dependent_switch_defaults_match_the_registry` checks the entry of
/// the current build against `dft_numerics::switches`.
pub const BUILD_DEPENDENT_SWITCH_DEFAULTS: &[(&str, &str, &str)] = &[
    ("BAANDI_PURE_GEMM", "packed", "nano"),
    ("BAANDI_PAIR_FFT", "grid", "pruned"),
];

fn build_dependent_default(name: &str) -> Option<(&'static str, &'static str)> {
    BUILD_DEPENDENT_SWITCH_DEFAULTS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, p, m)| (*p, *m))
}

pub fn switch_keys() -> Vec<(String, Key)> {
    use dft_numerics::switches::{TABLE, Table, input_key, table_of};
    TABLE
        .iter()
        .filter_map(|s| {
            let table = match table_of(s.id) {
                Table::Performance => "performance",
                Table::Profile => "profile",
                Table::EnvOnly => return None,
            };
            let mut key = k(
                &format!("{table}.{}", input_key(s.id)),
                "-",
                &format!(
                    "{} (environment {}; allowed: {})",
                    s.meaning, s.name, s.allowed
                ),
            );
            match build_dependent_default(s.name) {
                // Build-dependent defaults are written as a rule naming both
                // builds, so the generated reference does not depend on the
                // features of the build that generates it (dev08 gate of #67).
                Some((pure, mkl)) => {
                    key.default_rule = Some(format!(
                        "`\"{pure}\"` in pure builds, `\"{mkl}\"` in MKL builds"
                    ));
                }
                None => key.default = Some(Value::from(s.default)),
            }
            key.origin = Origin::Switch;
            Some((table.to_owned(), key))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Assembled schema
// ---------------------------------------------------------------------------

/// One key of the assembled schema: path, shape and annotation.
#[derive(Clone, Debug)]
pub struct Entry {
    pub key: Key,
    pub kind: Kind,
    pub optional: bool,
    pub required: bool,
}

/// Leaf kinds and table kinds of the raw-text keys (not traced).
fn raw_kind(path: &str) -> Option<Kind> {
    Some(match path {
        "structure" => Kind::Struct(vec![
            "name",
            "lattice_unit",
            "lattice",
            "coordinates",
            "atoms",
            "file",
            "format",
            "frame",
            "provenance",
        ]),
        "structure.lattice" | "system.lattice_vectors_with_units" => Kind::Tuple(3),
        "structure.frame" => Kind::Signed,
        "structure.provenance" => Kind::Map,
        "structure.provenance.*" => Kind::Any,
        "system.atoms[].cartesian" => Kind::Tuple(3),
        "basis.cutoff" => Kind::String,
        "pseudopotentials.dir" => Kind::String,
        "pseudopotentials.*.path"
        | "pseudopotentials.*.element"
        | "structure.name"
        | "structure.lattice_unit"
        | "structure.coordinates"
        | "structure.atoms"
        | "structure.file"
        | "structure.format" => Kind::String,
        "pseudopotentials.*.allow_element_mismatch" => Kind::Bool,
        _ => return None,
    })
}

/// The assembled key list in path order: traced serde keys (array elements
/// folded into their key), raw-text keys and registry switches. Fails when a
/// traced key has no annotation or an annotation names no key.
pub fn entries() -> Result<Vec<Entry>, String> {
    let traced = trace()?;
    let identity = trace_type::<super::preflight::Identity>()?;
    let mut keys: BTreeMap<String, Key> = annotations()
        .into_iter()
        .map(|k| (k.path.clone(), k))
        .collect();
    let mut out = Vec::new();
    let mut missing = Vec::new();
    for (path, node) in &traced {
        if path.is_empty()
            || path.ends_with("[]")
            || path == "performance.*"
            || path == "profile.*"
            || REMOVED_KEYS.iter().any(|(p, _)| p == path)
        {
            continue;
        }
        match keys.remove(path) {
            Some(key) => out.push(Entry {
                key,
                kind: node.kind.clone(),
                optional: node.optional,
                required: node.required,
            }),
            None => missing.push(path.clone()),
        }
    }
    for (path, node) in &identity {
        if path.is_empty() {
            continue;
        }
        let full = format!("pseudopotentials.*.{path}");
        if let Some(key) = keys.remove(&full) {
            out.push(Entry {
                key,
                kind: node.kind.clone(),
                optional: node.optional,
                required: node.required,
            });
        } else {
            missing.push(full);
        }
    }
    for (path, key) in std::mem::take(&mut keys) {
        if key.origin != Origin::Raw {
            return Err(format!("annotation {path} names no key the parser accepts"));
        }
        let kind = raw_kind(&path).ok_or_else(|| format!("raw key {path} has no shape"))?;
        let required = matches!(path.as_str(), "pseudopotentials.*.path");
        out.push(Entry {
            key,
            kind,
            optional: !required,
            required,
        });
    }
    for (_, key) in switch_keys() {
        out.push(Entry {
            key,
            kind: Kind::Any,
            optional: true,
            required: false,
        });
    }
    if !missing.is_empty() {
        return Err(format!("keys without annotation: {}", missing.join(", ")));
    }
    // ONE_OF members are individually optional.
    for e in &mut out {
        let (parent, name) = split(&e.key.path);
        if ONE_OF
            .iter()
            .any(|(p, names)| *p == parent && names.contains(&name))
        {
            e.required = false;
        }
    }
    // lattice_unit is required only with lattice_vectors (dependentRequired).
    if let Some(e) = out.iter_mut().find(|e| e.key.path == "system.lattice_unit") {
        e.required = false;
    }
    // Deserialization supplies an empty vector, but validation requires a shell.
    if let Some(e) = out.iter_mut().find(|e| e.key.path == "hubbard.site") {
        e.required = true;
    }
    out.sort_by(|a, b| a.key.path.cmp(&b.key.path));
    Ok(out)
}

/// Parent path and last key of a path (`a.b[].c` -> (`a.b[]`, `c`)).
pub fn split(path: &str) -> (&str, &str) {
    match path.rfind('.') {
        Some(i) => (&path[..i], &path[i + 1..]),
        None => ("", path),
    }
}

fn is_table(kind: &Kind) -> bool {
    matches!(kind, Kind::Struct(_) | Kind::Map)
}

/// Keys whose unit could not be determined (empty when every key is typed).
pub fn unknown_units(entries: &[Entry]) -> Vec<String> {
    entries
        .iter()
        .filter(|e| e.key.unit == "unknown")
        .map(|e| e.key.path.clone())
        .collect()
}

fn element_schema(traced: &BTreeMap<String, Node>, path: &str) -> Value {
    match traced.get(path).map(|n| &n.kind) {
        Some(Kind::Float) => json!({"type": "number"}),
        Some(Kind::Unsigned) => json!({"type": "integer", "minimum": 0}),
        Some(Kind::Signed) => json!({"type": "integer"}),
        Some(Kind::Bool) => json!({"type": "boolean"}),
        Some(Kind::String) => json!({"type": "string"}),
        Some(Kind::Seq) => {
            json!({"type": "array", "items": element_schema(traced, &format!("{path}[]"))})
        }
        Some(Kind::Tuple(n)) => {
            json!({"type": "array", "items": element_schema(traced, &format!("{path}[]")), "minItems": n, "maxItems": n})
        }
        _ => json!({}),
    }
}

fn with_expression(schema: Value, expression: bool) -> Value {
    if !expression {
        return schema;
    }
    match schema.get("type").and_then(Value::as_str) {
        Some("array") => {
            let mut s = schema.clone();
            s["items"] = with_expression(schema["items"].clone(), true);
            s
        }
        _ => json!({"anyOf": [schema, {"type": "string"}]}),
    }
}

fn plain_value() -> Value {
    json!({"anyOf": [
        {"type": ["string", "number", "boolean"]},
        {"type": "array", "items": {"$ref": "#/$defs/plain_value"}}
    ]})
}

fn leaf_schema(entry: &Entry, traced: &BTreeMap<String, Node>) -> Value {
    let path = entry.key.path.as_str();
    let base = match path {
        "response.bands" => {
            json!({"anyOf": [{"const": "auto"}, {"type": "integer", "minimum": 1}]})
        }
        "response.frequency.omega0_ha" => json!({"anyOf": [{"const": "auto"}, {"type": "number"}]}),
        "crpa.ecut_bare_ha" => {
            json!({"anyOf": [{"enum": ["density", "same"]}, {"type": "number"}]})
        }
        "spin.starting_magnetization.*" => {
            json!({"type": "number", "minimum": -1, "maximum": 1})
        }
        "hubbard.site[].l" => json!({"type": "integer", "minimum": 0, "maximum": 3}),
        "system.provenance.*" | "structure.provenance.*" => json!({"$ref": "#/$defs/plain_value"}),
        "structure.lattice" => json!({"type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"anyOf": [{"type": "number"}, {"type": "string"}]}}}),
        "system.lattice_vectors_with_units" => {
            json!({"type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string"}}})
        }
        "system.atoms[].cartesian" => {
            json!({"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}})
        }
        _ if entry.key.origin == Origin::Switch => json!({"type": ["string", "boolean", "number"]}),
        _ => match &entry.kind {
            Kind::Enum(variants) => json!({"type": "string", "enum": variants}),
            Kind::String if !entry.key.allowed.is_empty() => {
                json!({"type": "string", "enum": entry.key.allowed})
            }
            _ if traced.contains_key(path) => element_schema(traced, path),
            Kind::Signed => json!({"type": "integer"}),
            Kind::Bool => json!({"type": "boolean"}),
            Kind::String => json!({"type": "string"}),
            _ => json!({}),
        },
    };
    let mut schema = with_expression(base, entry.key.expression);
    if let Value::Object(map) = &mut schema {
        map.insert("description".into(), Value::from(entry.key.meaning.clone()));
        map.insert("x-baandi".into(), annotation_json(entry));
    } else {
        schema = json!({"allOf": [schema], "description": entry.key.meaning, "x-baandi": annotation_json(entry)});
    }
    schema
}

/// The `x-baandi` object of one key.
pub fn annotation_json(entry: &Entry) -> Value {
    let k = &entry.key;
    let mut allowed = k.allowed.clone();
    if let Kind::Enum(v) = &entry.kind {
        allowed = v.iter().map(|s| (*s).to_owned()).collect();
    }
    let mut obj = serde_json::Map::new();
    obj.insert("path".into(), Value::from(k.path.clone()));
    obj.insert("type".into(), Value::from(type_name(entry)));
    obj.insert("unit".into(), Value::from(k.unit));
    obj.insert("required".into(), Value::from(entry.required));
    if let Some(d) = &k.default {
        obj.insert("default".into(), d.clone());
    }
    if let Some(r) = &k.default_rule {
        obj.insert("default_rule".into(), Value::from(r.clone()));
    }
    if !allowed.is_empty() {
        obj.insert("allowed".into(), json!(allowed));
    }
    if !k.exclusive.is_empty() {
        obj.insert("exclusive_with".into(), json!(k.exclusive));
    }
    if !k.requires.is_empty() {
        obj.insert("requires".into(), json!(k.requires));
    }
    if let Some(n) = k.notes {
        obj.insert("notes".into(), Value::from(n));
    }
    if k.expression {
        obj.insert("expression".into(), Value::from(true));
    }
    obj.insert(
        "origin".into(),
        Value::from(match k.origin {
            Origin::Serde => "serde",
            Origin::Raw => "raw",
            Origin::Switch => "switch",
        }),
    );
    obj.insert("meaning".into(), Value::from(k.meaning.clone()));
    if let Some(doc) = doc_link(&k.path) {
        obj.insert("doc".into(), Value::from(doc));
    }
    Value::Object(obj)
}

/// Short type name of a key for the tables.
pub fn type_name(entry: &Entry) -> String {
    let base = match &entry.kind {
        Kind::Bool => "boolean".to_owned(),
        Kind::Unsigned => "integer >= 0".to_owned(),
        Kind::Signed => "integer".to_owned(),
        Kind::Float => "number".to_owned(),
        Kind::String => "string".to_owned(),
        Kind::Enum(_) => "string (choice)".to_owned(),
        Kind::Any => match entry.key.path.as_str() {
            "response.bands" => "\"auto\" or integer".to_owned(),
            "response.frequency.omega0_ha" => "\"auto\" or number".to_owned(),
            "crpa.ecut_bare_ha" => "\"density\", \"same\" or number".to_owned(),
            _ if entry.key.origin == Origin::Switch => "string, boolean or number".to_owned(),
            _ => "plain value".to_owned(),
        },
        Kind::Seq => "array".to_owned(),
        Kind::Tuple(n) => format!("array[{n}]"),
        Kind::Map => "table (free keys)".to_owned(),
        Kind::Struct(_) => "table".to_owned(),
    };
    if entry.key.expression {
        format!("{base} (expression strings allowed)")
    } else {
        base
    }
}

fn object_schema(
    parent: &str,
    entries: &[Entry],
    traced: &BTreeMap<String, Node>,
) -> serde_json::Map<String, Value> {
    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();
    let mut all_of = Vec::new();
    let mut dependent = serde_json::Map::new();
    for e in entries.iter().filter(|e| split(&e.key.path).0 == parent) {
        let (_, name) = split(&e.key.path);
        if name == "*" {
            continue;
        }
        let schema = node_schema(e, entries, traced);
        properties.insert(name.to_owned(), schema);
        if e.required {
            required.push(Value::from(name));
        }
        for other in &e.key.exclusive {
            let (op, oname) = split(other);
            if op == parent && name < oname {
                all_of.push(json!({"not": {"required": [name, oname]}}));
            }
        }
        let same: Vec<&str> = e
            .key
            .requires
            .iter()
            .filter(|r| split(r).0 == parent)
            .map(|r| split(r).1)
            .collect();
        if !same.is_empty() {
            dependent.insert(name.to_owned(), json!(same));
        }
    }
    for (_, names) in ONE_OF.iter().filter(|(p, _)| *p == parent) {
        all_of.push(
            json!({"oneOf": names.iter().map(|n| json!({"required": [n]})).collect::<Vec<_>>()}),
        );
    }
    let mut obj = serde_json::Map::new();
    obj.insert("type".into(), Value::from("object"));
    obj.insert("properties".into(), Value::Object(properties));
    let wildcard = entries.iter().find(|e| e.key.path == join(parent, "*"));
    match wildcard {
        Some(w) if parent == "pseudopotentials" => {
            let identity = object_schema("pseudopotentials.*", entries, traced);
            let mut value = leaf_schema(w, traced);
            if let Value::Object(m) = &mut value {
                m.remove("type");
            }
            value["anyOf"] = json!([{"type": "string"}, Value::Object(identity)]);
            obj.insert("additionalProperties".into(), value);
        }
        Some(w) => {
            obj.insert("additionalProperties".into(), leaf_schema(w, traced));
        }
        None => {
            obj.insert("additionalProperties".into(), Value::from(false));
        }
    }
    if !required.is_empty() {
        obj.insert("required".into(), Value::Array(required));
    }
    if !dependent.is_empty() {
        obj.insert("dependentRequired".into(), Value::Object(dependent));
    }
    if !all_of.is_empty() {
        obj.insert("allOf".into(), Value::Array(all_of));
    }
    obj
}

fn node_schema(entry: &Entry, entries: &[Entry], traced: &BTreeMap<String, Node>) -> Value {
    let path = entry.key.path.as_str();
    let mut schema = match &entry.kind {
        Kind::Struct(_) | Kind::Map => Value::Object(object_schema(path, entries, traced)),
        Kind::Seq
            if entries
                .iter()
                .any(|e| split(&e.key.path).0 == format!("{path}[]")) =>
        {
            json!({"type": "array", "items": Value::Object(object_schema(&format!("{path}[]"), entries, traced))})
        }
        _ => return leaf_schema(entry, traced),
    };
    if path == "hubbard.site" {
        schema["minItems"] = json!(1);
    }
    schema["description"] = Value::from(entry.key.meaning.clone());
    schema["x-baandi"] = annotation_json(entry);
    schema
}

/// JSON Schema (draft 2020-12) of the input file, with one `x-baandi`
/// annotation object per key. `section` restricts it to one top-level table.
pub fn json_schema(section: Option<&str>) -> Result<Value, String> {
    let entries = entries()?;
    let traced = trace()?;
    let mut root = object_schema("", &entries, &traced);
    if let Some(name) = section {
        let table = root["properties"]
            .get(name)
            .cloned()
            .ok_or_else(|| format!("no input table {name:?}"))?;
        return Ok(table);
    }
    root.insert(
        "required".into(),
        json!(["pseudopotentials", "basis", "xc"]),
    );
    let mut schema = serde_json::Map::new();
    schema.insert(
        "$schema".into(),
        Value::from("https://json-schema.org/draft/2020-12/schema"),
    );
    schema.insert(
        "$id".into(),
        Value::from("https://baandi.invalid/input-schema.json"),
    );
    schema.insert("title".into(), Value::from("BAANDI input file (TOML)"));
    schema.insert(
        "description".into(),
        Value::from("Generated by `baandi schema --json` from the parser's serde structs (crates/dft-cli/src/schema.rs); do not edit. The TOML file is validated after conversion to JSON. Cross-key rules that depend on values, other tables or the pseudopotentials are listed in x-baandi and checked by `baandi validate`."),
    );
    schema.insert(
        "x-baandi-removed-keys".into(),
        Value::Object(
            REMOVED_KEYS
                .iter()
                .map(|(k, why)| ((*k).to_owned(), Value::from(*why)))
                .collect(),
        ),
    );
    schema.insert("$defs".into(), json!({"plain_value": plain_value()}));
    schema.extend(root);
    Ok(Value::Object(schema))
}

fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

fn default_text(entry: &Entry) -> String {
    if entry.required {
        return "required".to_owned();
    }
    match (&entry.key.default, &entry.key.default_rule) {
        (Some(d), Some(r)) => format!("`{d}`; {r}"),
        (Some(d), None) => format!("`{d}`"),
        (None, Some(r)) => r.clone(),
        (None, None) => String::new(),
    }
}

/// `docs/reference/input-keys.md`: one table of keys per input table.
pub fn markdown() -> Result<String, String> {
    let entries = entries()?;
    let mut out = String::from(
        "# Input keys\n\n\
         Generated by `baandi schema --markdown` from the parser (crates/dft-cli/src/schema.rs); do not edit.\n\
         Regenerate with `cargo run -p dft-cli -- schema --markdown > docs/reference/input-keys.md` and\n\
         `cargo run -p dft-cli -- schema --json > docs/reference/input-schema.json`; `tests/schema.rs` fails when\n\
         either file is stale. The machine-readable form is [input-schema.json](input-schema.json)\n\
         (JSON Schema draft 2020-12, one `x-baandi` object per key).\n\n\
         Paths: `a.b` is key `b` of table `[a]`, `a[].b` is key `b` of each `[[a]]` entry, `*` is a free key.\n\
         Units: Hartree atomic units unless the key name says otherwise; `lattice_unit` = the unit named by\n\
         `lattice_unit`; `-` = no unit (names, paths, booleans, choices). `Default` is the effective value when\n\
         the key is omitted. Expression strings (`\"5.43/2\"`) are accepted where the type says so (ADR 0014).\n\n\
         Required tables: `[pseudopotentials]`, `[basis]`, `[xc]` and exactly one of `[system]` and `[structure]`.\n\n",
    );
    let mut tables: Vec<&str> = entries
        .iter()
        .map(|e| e.key.path.split(['.', '[']).next().unwrap_or(""))
        .collect();
    tables.dedup();
    for table in tables {
        let head = entries.iter().find(|e| e.key.path == table);
        out.push_str(&format!("## [{table}]\n\n"));
        if let Some(h) = head {
            out.push_str(&h.key.meaning);
            if let Some(doc) = doc_link(table) {
                out.push_str(&format!(" See [{doc}](../../{doc})."));
            }
            out.push_str("\n\n");
        }
        if let Some((_, names)) = ONE_OF.iter().find(|(p, _)| *p == table) {
            out.push_str(&format!(
                "Exactly one of: {}.\n\n",
                names
                    .iter()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        out.push_str("| Key | Type | Unit | Default | Allowed | Rules | Meaning |\n|---|---|---|---|---|---|---|\n");
        for e in entries
            .iter()
            .filter(|e| e.key.path.split(['.', '[']).next() == Some(table) && e.key.path != table)
        {
            let mut allowed = e.key.allowed.clone();
            if let Kind::Enum(v) = &e.kind {
                allowed = v.iter().map(|s| (*s).to_owned()).collect();
            }
            let mut rules = Vec::new();
            if !e.key.exclusive.is_empty() {
                rules.push(format!(
                    "not with {}",
                    e.key
                        .exclusive
                        .iter()
                        .map(|x| format!("`{x}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            if !e.key.requires.is_empty() {
                rules.push(format!(
                    "requires {}",
                    e.key
                        .requires
                        .iter()
                        .map(|x| format!("`{x}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            if let Some(n) = e.key.notes {
                rules.push(n.to_owned());
            }
            let meaning = e.key.meaning.clone();
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} |\n",
                e.key.path,
                cell(&type_name(e)),
                cell(e.key.unit),
                cell(&default_text(e)),
                cell(
                    &allowed
                        .iter()
                        .map(|a| format!("`{a}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                cell(&rules.join("; ")),
                cell(&meaning),
            ));
        }
        out.push('\n');
    }
    out.push_str(
        "## Removed keys\n\nThese keys are named by the parser only to give a specific error.\n\n",
    );
    for (key, why) in REMOVED_KEYS {
        out.push_str(&format!("- `{key}`: {why}\n"));
    }
    Ok(out)
}

/// Terminal listing: path, type, unit, default and meaning, one key per line.
pub fn text(section: Option<&str>) -> Result<String, String> {
    let entries = entries()?;
    if let Some(s) = section
        && !entries.iter().any(|e| e.key.path == s)
    {
        return Err(format!("no input table {s:?}"));
    }
    let mut out = String::new();
    for e in entries
        .iter()
        .filter(|e| section.is_none_or(|s| e.key.path.split(['.', '[']).next() == Some(s)))
    {
        if is_table(&e.kind) && !e.key.path.ends_with('*') {
            out.push_str(&format!("\n[{}]  {}\n", e.key.path, e.key.meaning));
            continue;
        }
        out.push_str(&format!(
            "  {:<44} {:<24} {:<14} default: {}\n      {}\n",
            e.key.path,
            type_name(e),
            e.key.unit,
            default_text(e),
            e.key.meaning
        ));
    }
    Ok(out)
}
