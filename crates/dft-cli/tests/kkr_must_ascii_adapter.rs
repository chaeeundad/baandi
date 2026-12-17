//! Clean-room synthetic test suite for the MuST ASA/MT ASCII potential adapter
//! (`baandi kkr-import-must`, Issue #221).
//!
//! Uses exclusively self-contained synthetic fixtures and independent analytical identities
//! (NEVER accesses or commits any external packet files).

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use dft_cli::kkr::output::sha256_hex;
use dft_cli::kkr_must_potential::{
    MUST_ASCII_FORMAT_VERSION, MUST_IMPORT_VERIFICATION_STATUS, MUST_RECEIPT_FILENAME,
    MustParseOptions, parse_must_asa_ascii_potential,
};
use dft_physics::kkr::conventions::ry_to_ha;
use dft_physics::kkr::scattering::CommonMuffinTinPotential;

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "baandi-kkr-must-ascii-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn baandi_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_baandi"))
}

fn assert_no_files(dir: &Path) {
    if !dir.exists() {
        return;
    }
    let entries: Vec<_> = fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        entries.is_empty(),
        "expected ZERO files in '{}', found {:?}",
        dir.display(),
        entries
    );
}

struct SyntheticMustOptions {
    nspin: usize,
    vdif_ry: f64,
    z_atom: f64,
    col2_hint_bohr: f64,
    include_z_deep_core: bool,
    e_fermi_ry: f64,
    x_start: f64,
    r_mt_bohr: f64,
    jmt: usize,
    jws: Option<usize>,
    v_mtz_ry: f64,
    n_rho1: usize,
    n_rho2: usize,
    split_channel2_shift_ry: f64,
    channel2_v_mtz_ry_override: Option<f64>,
    channel2_e_fermi_ry_override: Option<f64>,
    channel2_core_eig_shift_ry: f64,
    rho2_constant_density: Option<f64>,
    trailing_label_nuls: usize,
    glued_negative_format: bool,
    trailing_extra_line: Option<&'static str>,
}

impl Default for SyntheticMustOptions {
    fn default() -> Self {
        Self {
            nspin: 1,
            vdif_ry: 0.0,
            z_atom: 13.0,
            col2_hint_bohr: 7.6534,
            include_z_deep_core: false,
            e_fermi_ry: 0.55,
            x_start: -10.5,
            r_mt_bohr: 2.990_000_0,
            jmt: 45,
            jws: Some(45),
            v_mtz_ry: 0.0,
            n_rho1: 45,
            n_rho2: 45,
            split_channel2_shift_ry: 0.0,
            channel2_v_mtz_ry_override: None,
            channel2_e_fermi_ry_override: None,
            channel2_core_eig_shift_ry: 0.0,
            rho2_constant_density: None,
            trailing_label_nuls: 0,
            glued_negative_format: true,
            trailing_extra_line: None,
        }
    }
}

fn build_synthetic_must_bytes(opts: &SyntheticMustOptions) -> Vec<u8> {
    let x_end = opts.r_mt_bohr.ln();
    let h = (x_end - opts.x_start) / ((opts.jmt - 1) as f64);
    let mut out = Vec::<u8>::new();
    let banner = "  NEWSS  nspin    vdif :::::::::::::::::::::::::::::::::::::::::::::::::\n";
    out.extend_from_slice(banner.as_bytes());
    let l2 = format!("  {}   {:20.13e}\n", opts.nspin, opts.vdif_ry).replace('e', "D");
    out.extend_from_slice(l2.as_bytes());

    for ch in 0..opts.nspin {
        let shift_ry = if ch == 1 {
            opts.split_channel2_shift_ry
        } else {
            0.0
        };
        out.extend_from_slice(
            format!("  SYNTHETIC ELEMENT Z={:.0} SPIN={}\n", opts.z_atom, ch + 1).as_bytes(),
        );
        let ef_ry = if ch == 1 {
            opts.channel2_e_fermi_ry_override.unwrap_or(opts.e_fermi_ry)
        } else {
            opts.e_fermi_ry
        };
        let meta = if opts.include_z_deep_core {
            format!(
                "  {:.4}  {:.8}  2.0000  {:.12e}\n",
                opts.z_atom, opts.col2_hint_bohr, ef_ry
            )
            .replace('e', "D")
        } else {
            format!(
                "  {:.4}  {:.8}  {:.12e}\n",
                opts.z_atom, opts.col2_hint_bohr, ef_ry
            )
            .replace('e', "D")
        };
        out.extend_from_slice(meta.as_bytes());

        let grid_line = match opts.jws {
            Some(w) => format!(
                "  {:.14e}  {:.14e}  {}  {}\n",
                opts.x_start, x_end, opts.jmt, w
            ),
            None => format!("  {:.14e}  {:.14e}  {}\n", opts.x_start, x_end, opts.jmt),
        }
        .replace('e', "D");
        out.extend_from_slice(grid_line.as_bytes());

        // r * V_total(r) in Ry * Bohr: -2*Z*exp(-0.8*r) + shift_ry * r
        let mut rv_vals = Vec::with_capacity(opts.jmt);
        for i in 0..opts.jmt {
            let r = if i + 1 == opts.jmt {
                opts.r_mt_bohr
            } else {
                (opts.x_start + (i as f64) * h).exp()
            };
            rv_vals.push(-2.0 * opts.z_atom * (-0.8 * r).exp() + shift_ry * r);
        }
        for chunk in rv_vals.chunks(4) {
            let mut line = String::new();
            for (k, &v) in chunk.iter().enumerate() {
                let s = format!("{v:20.13e}").replace('e', "D");
                if opts.glued_negative_format && k > 0 && v < 0.0 {
                    line.push_str(s.trim_start());
                } else {
                    if k > 0 {
                        line.push(' ');
                    }
                    line.push_str(&s);
                }
            }
            line.push('\n');
            out.extend_from_slice(line.as_bytes());
        }

        let ch_v_mtz_ry = if ch == 1 {
            opts.channel2_v_mtz_ry_override.unwrap_or(opts.v_mtz_ry)
        } else {
            opts.v_mtz_ry
        };
        let mtz_line = format!("  {:.13e}   v_mtz\n", ch_v_mtz_ry).replace('e', "D");
        out.extend_from_slice(mtz_line.as_bytes());

        // rho1 header + values
        out.extend_from_slice(format!("  {}  0.0\n", opts.n_rho1).as_bytes());
        for chunk in (0..opts.n_rho1).collect::<Vec<_>>().chunks(4) {
            let mut line = String::new();
            for &i in chunk {
                let val = 0.05 * (-(i as f64) * 0.02).exp();
                let _ = write!(line, " {:19.12e}", val);
            }
            line.push('\n');
            out.extend_from_slice(line.as_bytes());
        }

        // core header + 2 core states + optional rho2
        let core_eig1 = -110.0
            + if ch == 1 {
                opts.channel2_core_eig_shift_ry
            } else {
                0.0
            };
        out.extend_from_slice(format!("  2  {}\n", opts.n_rho2).as_bytes());
        out.extend_from_slice(
            format!("  1  0 -1  {core_eig1:.12e}  1s1/2")
                .replace('e', "D")
                .as_bytes(),
        );
        out.extend(std::iter::repeat_n(0x00u8, opts.trailing_label_nuls));
        out.push(b'\n');
        out.extend_from_slice(b"  2  0 -1  -8.200000000000D+00  2s1/2\n");

        if opts.n_rho2 > 0 {
            for chunk in (0..opts.n_rho2).collect::<Vec<_>>().chunks(4) {
                let mut line = String::new();
                for &i in chunk {
                    let val = opts
                        .rho2_constant_density
                        .unwrap_or_else(|| 0.03 * (-(i as f64) * 0.04).exp());
                    let _ = write!(line, " {:19.12e}", val);
                }
                line.push('\n');
                out.extend_from_slice(line.as_bytes());
            }
        }
    }

    if let Some(extra) = opts.trailing_extra_line {
        out.extend_from_slice(extra.as_bytes());
        out.push(b'\n');
    }

    out
}

fn write_synthetic_deck(
    deck_dir: &Path,
    a_bohr: f64,
    spin_index: usize,
    potential_type: usize,
    input_form: isize,
    components: &[(&str, f64)],
) {
    fs::create_dir_all(deck_dir).expect("mkdir deck");
    let mut i_new = String::new();
    let _ = writeln!(i_new, "Text Identification        :: SyntheticDeck");
    let _ = writeln!(i_new, "Default Potential Input File Form :: {input_form}");
    let _ = writeln!(i_new, "No. Iterations (> 0)       :: 20");
    let _ = writeln!(i_new, "Method of SCF Calculation  :: 3");
    let _ = writeln!(i_new, "Temperature Parameter (K)  :: 0.0");
    let _ = writeln!(i_new, "Val. Electron Rel (>= 0)   :: 0");
    let _ = writeln!(i_new, "Core Electron Rel (>= 0)   :: 0");
    let _ = writeln!(i_new, "Potential Type (>= 0)      :: {potential_type}");
    let _ = writeln!(i_new, "Exch-Corr. LDA Type (>= 0) :: 1");
    let _ = writeln!(i_new, "Read E-mesh from emeshs.inp :: 0");
    let _ = writeln!(i_new, "No. Energy Grids           :: 16");
    let _ = writeln!(i_new, "Real Axis Bottom, erbot    :: -0.50");
    let _ = writeln!(i_new, "Spin Index Param (>= 1)    :: {spin_index}");
    let _ = writeln!(i_new, "Default Lmax-T matrix      :: 2");
    let _ = writeln!(i_new, "Default No. Rad Points ndivin :: 45");
    let _ = writeln!(i_new, "Scheme to Generate K (>=0) :: 0");
    let _ = writeln!(i_new, "Kx, Ky, Kz Division (> 0)  :: 4 4 4");
    let _ = writeln!(i_new, "Symmetrize BZ Integration  :: 1");
    let _ = writeln!(i_new, "Mixing Algorithm           :: 0");
    let _ = writeln!(i_new, "Potential Mixing Quantity  :: 0");
    let _ = writeln!(i_new, "Potential Mixing Parameter :: 0.1");
    let _ = writeln!(i_new, "Energy (Ryd) Tol.          :: 1.0e-7");
    let _ = writeln!(i_new, "Potential (Ryd) Tol.       :: 1.0e-6");
    let _ = writeln!(i_new, "CPA Max. Iterations        :: 100");
    let _ = writeln!(i_new, "CPA Mixing Scheme          :: 0");
    let _ = writeln!(i_new, "CPA Mixing Alpha           :: 0.5");
    let _ = writeln!(i_new, "CPA T-matrix Tol.          :: 1.0e-10");
    fs::write(deck_dir.join("i_new"), i_new).expect("write i_new");

    let mut pos = String::new();
    let _ = writeln!(pos, "{a_bohr:.10}");
    let _ = writeln!(pos, "0.0 0.5 0.5");
    let _ = writeln!(pos, "0.5 0.0 0.5");
    let _ = writeln!(pos, "0.5 0.5 0.0");
    if components.len() == 1 {
        let _ = writeln!(pos, "{} 0.0 0.0 0.0", components[0].0);
    } else {
        let mut line = String::from("CPA 0.0 0.0 0.0");
        for (lbl, conc) in components {
            let _ = write!(line, " {lbl} {conc:.6}");
        }
        let _ = writeln!(pos, "{line}");
    }
    fs::write(deck_dir.join("position.dat"), pos).expect("write position.dat");
}

#[test]
fn exact_round_trip_conversion_mesh_preservation_cusp_receipt_and_baandi_validate_only() {
    let dir = fresh_temp_dir("roundtrip");
    let r_ws = ((3.0 / (16.0 * PI)).cbrt()) * 7.6534;

    // 1. Standard nspin=1 potential with glued negatives + trailing label NUL bytes.
    let opts = SyntheticMustOptions {
        nspin: 1,
        z_atom: 13.0,
        r_mt_bohr: r_ws,
        jmt: 45,
        jws: Some(45),
        v_mtz_ry: 0.0,
        e_fermi_ry: 0.62,
        n_rho1: 49,
        n_rho2: 49,
        trailing_label_nuls: 5,
        glued_negative_format: true,
        ..SyntheticMustOptions::default()
    };
    let raw_bytes = build_synthetic_must_bytes(&opts);
    let in_path = dir.join("Al_mt_v");
    fs::write(&in_path, &raw_bytes).expect("write input");
    let out_dir = dir.join("out");

    let output = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            in_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run baandi kkr-import-must");
    assert!(
        output.status.success(),
        "kkr-import-must failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let csv_path = out_dir.join("al_native_potential.csv");
    let receipt_path = out_dir.join(MUST_RECEIPT_FILENAME);
    assert!(csv_path.is_file(), "native CSV must be written");
    assert!(receipt_path.is_file(), "receipt JSON must be written");

    let csv_text = fs::read_to_string(&csv_path).expect("read CSV");
    let receipt_text = fs::read_to_string(&receipt_path).expect("read receipt");
    let receipt: serde_json::Value = serde_json::from_str(&receipt_text).expect("valid JSON");

    assert_eq!(receipt["format_version"], MUST_ASCII_FORMAT_VERSION);
    assert_eq!(
        receipt["verification_status"],
        MUST_IMPORT_VERIFICATION_STATUS
    );
    let comp = &receipt["components"][0];
    assert_eq!(comp["element_symbol"], "Al");
    assert_eq!(comp["z_atom"], 13.0);
    assert_eq!(comp["input_sha256"], sha256_hex(&raw_bytes));
    assert_eq!(comp["output_csv_sha256"], sha256_hex(csv_text.as_bytes()));
    assert_eq!(comp["n_radial_points"], 45);
    assert_eq!(comp["resampling_applied"], false);
    assert_eq!(comp["sanitized_label_nul_bytes"], 5);
    assert_eq!(comp["rho2_present"], true);
    assert_eq!(comp["core_states_electron_count"], 4);
    assert_eq!(comp["core_density_csv_emitted"], false);
    assert!(comp["rho2_integral_jmt"].as_f64().unwrap() > 0.0);
    assert!((comp["v_mtz_ha"].as_f64().unwrap() - 0.0).abs() < 1e-15);
    assert!((comp["e_fermi_ha"].as_f64().unwrap() - ry_to_ha(0.62)).abs() < 1e-15);
    assert!((comp["measured_cusp_ha_bohr"].as_f64().unwrap() + 13.0).abs() < 1e-4);

    // Exact native grid preservation & value verification via CommonMuffinTinPotential
    let common = CommonMuffinTinPotential::from_csv_str(&csv_text, 2)
        .expect("native BAANDI loader accepts converted CSV");
    assert_eq!(common.potential().r_bohr().len(), 45);
    assert!((common.v_mtz_ha() - 0.0).abs() < 1e-15);
    let parsed_direct = parse_must_asa_ascii_potential(&raw_bytes, &MustParseOptions::default())
        .expect("direct parse");
    for (i, (&r_csv, &r_src)) in common
        .potential()
        .r_bohr()
        .iter()
        .zip(parsed_direct.channel.r_bohr.iter())
        .enumerate()
    {
        assert!(
            (r_csv - r_src).abs() < 1e-14,
            "grid point {i} drifted: {r_csv} vs {r_src}"
        );
    }

    // Native `baandi kkr --validate-only` accepts the converted CSV directly!
    let kkr_toml = dir.join("validate_converted.toml");
    fs::write(
        &kkr_toml,
        format!(
            r#"
schema_version = 1
mode = "fixed_potential_dos"

[units]
length = "bohr"
energy = "hartree"

[lattice]
bravais = "fcc"
a = 7.6534

[kkr]
lmax = 2
v_mtz = {v_mtz:.17e}
eta = 0.005
spin = "nonmagnetic"
potential_shape = "asa"

[k_mesh]
grid = [2, 2, 2]
shift = [0.0, 0.0, 0.0]
symmetry = "fcc_oh"

[energy_grid]
e_min = -0.1
e_max = 0.5
n_points = 5

[[components]]
label = "Al"
concentration = 1.0
potential_csv = "{csv}"

[output]
directory = "out_val"
"#,
            v_mtz = 0.0,
            csv = csv_path.display()
        ),
    )
    .expect("write toml");
    let val = Command::new(baandi_bin())
        .args(["kkr", kkr_toml.to_str().unwrap(), "--validate-only"])
        .output()
        .expect("run baandi kkr --validate-only");
    assert!(
        val.status.success(),
        "baandi kkr --validate-only rejected converted CSV: {}",
        String::from_utf8_lossy(&val.stderr)
    );

    // 2. Also verify Ag-like n_rho2 == 0, jws > jmt, 4-column metadata (z_deep_core) parses cleanly!
    let ag_opts = SyntheticMustOptions {
        nspin: 1,
        z_atom: 47.0,
        col2_hint_bohr: 2.75772,
        include_z_deep_core: true,
        r_mt_bohr: 2.75772,
        jmt: 40,
        jws: Some(44),
        n_rho1: 44,
        n_rho2: 0,
        ..SyntheticMustOptions::default()
    };
    let ag_bytes = build_synthetic_must_bytes(&ag_opts);
    let ag_parsed = parse_must_asa_ascii_potential(&ag_bytes, &MustParseOptions::default())
        .expect("Ag-like n_rho2 == 0 must parse cleanly");
    assert_eq!(ag_parsed.channel.element_symbol, "Ag");
    assert_eq!(ag_parsed.channel.n_rho2, 0);
    assert!(ag_parsed.channel.rho2_core_4pir2.is_empty());
    assert!(ag_parsed.channel.r_ws_bohr > ag_parsed.channel.r_mt_bohr);
}

#[test]
fn imported_nr_asa_identical_components_match_pure_dos() {
    let dir = fresh_temp_dir("asa-identity");
    let opts = SyntheticMustOptions {
        r_mt_bohr: (3.0 / (16.0 * PI)).cbrt() * 7.6534,
        ..Default::default()
    };
    // Generate a screened Coulomb well, then exercise the actual CSV importer.
    fs::write(dir.join("Al_mt_v"), build_synthetic_must_bytes(&opts)).unwrap();
    let import = Command::new(baandi_bin())
        .current_dir(&dir)
        .args(["kkr-import-must", "Al_mt_v", "--output-dir", "import"])
        .output()
        .unwrap();
    assert!(
        import.status.success(),
        "{}",
        String::from_utf8_lossy(&import.stderr)
    );

    let run = |name: &str, shape: &str, components: &[(&str, f64)], error: Option<&str>| {
        let mut deck = format!(
            r#"
schema_version = 1
mode = "fixed_potential_dos"
[units]
length = "bohr"
energy = "hartree"
[lattice]
bravais = "fcc"
a = 7.6534
[kkr]
lmax = 4
v_mtz = 0.0
eta = 0.005
spin = "nonmagnetic"
valence_relativity = "non_relativistic"
{shape}
[k_mesh]
grid = [4, 4, 4]
symmetry = "fcc_oh"
[energy_grid]
e_min = 0.275
e_max = 0.275
n_points = 1
"#
        );
        for (label, c) in components {
            writeln!(
                deck,
                r#"[[components]]
label = "{label}"
concentration = {c:?}
potential_csv = "import/al_native_potential.csv""#
            )
            .unwrap();
        }
        if components.len() > 1 {
            deck.push_str(
                "[cpa]\nallow_experimental = true\ntolerance = 1e-10\nenforce_causality = true\n",
            );
        }
        fs::write(dir.join("case.toml"), deck).unwrap();
        let output = Command::new(baandi_bin())
            .current_dir(&dir)
            .args(["kkr", "case.toml", "--output-dir", name])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let out = dir.join(name);
        if let Some(reason) = error {
            assert!(
                !output.status.success() && stderr.contains(reason),
                "{name}: {stderr}"
            );
            assert_no_files(&out);
            return None;
        }
        assert!(output.status.success(), "{name}: {stderr}");
        let csv = fs::read_to_string(out.join("kkr_dos.csv")).unwrap();
        let mut lines = csv.lines().filter(|l| !l.starts_with('#'));
        let columns = lines.next().unwrap().split(',');
        let values = lines
            .next()
            .unwrap()
            .split(',')
            .map(|v| v.parse::<f64>().unwrap());
        assert!(lines.next().is_none());
        Some(
            columns
                .map(str::to_owned)
                .zip(values)
                .collect::<std::collections::BTreeMap<_, _>>(),
        )
    };

    let asa = r#"potential_shape = "asa""#;
    let pure = run("pure", asa, &[("A", 1.0)], None).unwrap();
    assert!(pure["total_dos_per_ha"] > 0.0);
    let equal = [("A", 0.5), ("B", 0.5)];
    for (name, pair) in [
        ("equal", equal),
        ("unequal", [("A", 0.75), ("B", 0.25)]),
        ("swapped", [("B", 0.25), ("A", 0.75)]),
    ] {
        let row = run(name, asa, &pair, None).unwrap();
        assert!(row["cpa_t_residual"] <= 1e-10 && row["cpa_tau_residual"] <= 1e-10);
        // Absolute tolerance in states/Ha, including each conditional component.
        for channel in ["total", "l0", "l1", "l2", "l3", "l4"] {
            let total = match channel {
                "total" => "total_dos_per_ha".to_owned(),
                l => format!("dos_{l}_per_ha"),
            };
            let reference = pure[&total];
            assert!((row[&total] - reference).abs() <= 1e-12, "{name}: {total}");
            for label in ["A", "B"] {
                let key = format!("dos_{label}_{channel}_per_ha");
                assert!((row[&key] - reference).abs() <= 1e-12, "{name}: {key}");
            }
        }
    }
    // The legacy path must still report its causality error for this well.
    for (name, shape) in [("omitted", ""), ("mt", r#"potential_shape = "muffin_tin""#)] {
        run(name, shape, &equal, Some("CPA causality violation"));
    }
    run(
        "bad",
        r#"potential_shape = "invalid""#,
        &equal,
        Some("unknown kkr.potential_shape"),
    );
    run(
        "zero",
        asa,
        &[("A", 1.0), ("B", 0.0)],
        Some("concentration must be finite in (0, 1]"),
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn multi_component_bound_deck_and_identical_vs_split_nspin2_controls() {
    let dir = fresh_temp_dir("binary_deck");
    let a_bohr = 6.7274_f64;
    let r_ws = ((3.0 / (16.0 * PI)).cbrt()) * a_bohr;
    let deck_dir = dir.join("deck");
    write_synthetic_deck(&deck_dir, a_bohr, 1, 1, 0, &[("Cu", 0.5), ("Ni", 0.5)]);

    let cu_path = dir.join("Cu_mt_v");
    let ni_path = dir.join("Ni_mt_v");
    fs::write(
        &cu_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 29.0,
            r_mt_bohr: r_ws,
            jmt: 45,
            jws: None,
            n_rho1: 45,
            n_rho2: 45,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    fs::write(
        &ni_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 28.0,
            r_mt_bohr: r_ws,
            jmt: 45,
            jws: Some(45),
            n_rho1: 45,
            n_rho2: 45,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();

    let out_dir = dir.join("out_binary");
    let ok = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            cu_path.to_str().unwrap(),
            ni_path.to_str().unwrap(),
            "--deck",
            deck_dir.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run binary import with bound deck");
    assert!(
        ok.status.success(),
        "binary import failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(out_dir.join("cu_native_potential.csv").is_file());
    assert!(out_dir.join("ni_native_potential.csv").is_file());
    let receipt: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join(MUST_RECEIPT_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(receipt["components"].as_array().unwrap().len(), 2);
    assert!(receipt["bound_deck"]["deck_sha256"].as_str().unwrap().len() == 64);
    assert!(
        receipt["bound_deck"]["position_sha256"]
            .as_str()
            .unwrap()
            .len()
            == 64
    );

    // Zero-split nspin=2: rejected by default (zero files), accepted with --allow-identical-nspin2.
    let zero_split_path = dir.join("Al_nspin2_zerosplit");
    fs::write(
        &zero_split_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            nspin: 2,
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            split_channel2_shift_ry: 0.0,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_def_fail = dir.join("out_nspin2_default_fail");
    let def_res = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            zero_split_path.to_str().unwrap(),
            "--output-dir",
            out_def_fail.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(def_res.status.code(), Some(2));
    assert_no_files(&out_def_fail);

    let out_opt_ok = dir.join("out_nspin2_opt_ok");
    let opt_res = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            zero_split_path.to_str().unwrap(),
            "--allow-identical-nspin2",
            "--output-dir",
            out_opt_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(opt_res.status.success());
    let rec2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_opt_ok.join(MUST_RECEIPT_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(rec2["components"][0]["identical_nspin2_collapsed"], true);

    // Split magnetic nspin=2: ALWAYS rejected even with --allow-identical-nspin2!
    let split_mag_path = dir.join("Ni_nspin2_magnetic");
    fs::write(
        &split_mag_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            nspin: 2,
            z_atom: 28.0,
            r_mt_bohr: r_ws,
            split_channel2_shift_ry: 0.08,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_mag_fail = dir.join("out_nspin2_mag_fail");
    let mag_res = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            split_mag_path.to_str().unwrap(),
            "--allow-identical-nspin2",
            "--output-dir",
            out_mag_fail.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(mag_res.status.code(), Some(2));
    assert_no_files(&out_mag_fail);
}

#[test]
fn fail_closed_negative_controls_all_exit_nonzero_with_zero_output_files() {
    let dir = fresh_temp_dir("negatives");
    let a_bohr = 7.6534_f64;
    let r_ws = ((3.0 / (16.0 * PI)).cbrt()) * a_bohr;
    let valid_al = build_synthetic_must_bytes(&SyntheticMustOptions {
        z_atom: 13.0,
        r_mt_bohr: r_ws,
        ..SyntheticMustOptions::default()
    });

    let run_expect_fail = |tag: &str, args: &[&str]| {
        let out_dir = dir.join(format!("out_{tag}"));
        let mut cmd_args: Vec<&str> = vec!["kkr-import-must"];
        cmd_args.extend_from_slice(args);
        cmd_args.push("--output-dir");
        let out_str = out_dir.to_str().unwrap();
        cmd_args.push(out_str);
        let res = Command::new(baandi_bin())
            .args(&cmd_args)
            .output()
            .expect("invoke CLI");
        assert!(
            !res.status.success(),
            "negative control '{tag}' unexpectedly succeeded!"
        );
        assert_no_files(&out_dir);
    };

    // 1. Empty file
    let empty_p = dir.join("empty");
    fs::write(&empty_p, b"").unwrap();
    run_expect_fail("empty", &[empty_p.to_str().unwrap()]);

    // 2. Malformed / non-MuST banner
    let bad_banner = dir.join("bad_banner");
    fs::write(&bad_banner, b"not a must header\n1 0.0\n3\n4\n5\n6\n7\n8\n").unwrap();
    run_expect_fail("bad_banner", &[bad_banner.to_str().unwrap()]);

    // 3. Truncated file
    let trunc_p = dir.join("truncated");
    fs::write(&trunc_p, &valid_al[..valid_al.len() / 2]).unwrap();
    run_expect_fail("truncated", &[trunc_p.to_str().unwrap()]);

    // 4. Non-finite NaN float
    let nan_p = dir.join("nan_pot");
    let nan_txt = String::from_utf8(valid_al.clone())
        .unwrap()
        .replacen("-2.59", "NaN  ", 1);
    assert!(nan_txt.contains("NaN"), "fixture must contain NaN");
    fs::write(&nan_p, nan_txt).unwrap();
    run_expect_fail("nan", &[nan_p.to_str().unwrap()]);

    // 5. HDF5 binary magic
    let hdf_p = dir.join("hdf5_pot");
    fs::write(&hdf_p, b"\x89HDF\r\n\x1a\n\x00\x00\x00\x01binary").unwrap();
    run_expect_fail("hdf5", &[hdf_p.to_str().unwrap()]);

    // 6. XDR binary / invalid UTF-8 bytes
    let xdr_p = dir.join("xdr_pot");
    fs::write(&xdr_p, [0x00, 0x00, 0x00, 0x01, 0xff, 0xfe, 0x80, 0x00]).unwrap();
    run_expect_fail("xdr_binary", &[xdr_p.to_str().unwrap()]);

    // 7. Embedded NUL byte inside numeric field
    let nul_num_p = dir.join("nul_numeric");
    let mut nul_num = valid_al.clone();
    let idx = nul_num
        .windows(4)
        .position(|w| w == b"13.0")
        .expect("find Z");
    nul_num[idx + 2] = 0x00;
    fs::write(&nul_num_p, nul_num).unwrap();
    run_expect_fail("nul_numeric", &[nul_num_p.to_str().unwrap()]);

    // 8. Trailing full-potential (l>0) data after channel block
    let fp_p = dir.join("full_pot_tail");
    fs::write(
        &fp_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            trailing_extra_line: Some("  1  0  1.234567890000D-02"),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    run_expect_fail("full_pot_tail", &[fp_p.to_str().unwrap()]);

    // 9. Unknown source unit & unknown source gauge
    let valid_p = dir.join("valid_al");
    fs::write(&valid_p, &valid_al).unwrap();
    run_expect_fail(
        "unknown_unit",
        &[valid_p.to_str().unwrap(), "--source-unit", "hartree"],
    );
    run_expect_fail(
        "unknown_gauge",
        &[valid_p.to_str().unwrap(), "--source-quantity", "v_total_ry"],
    );

    // 10. Wrong nuclear cusp (e.g. Ha values mislabeled as Ry -> cusp = -Z/2 != -Z)
    let bad_cusp_p = dir.join("bad_cusp");
    let bad_cusp_txt = String::from_utf8(valid_al.clone())
        .unwrap()
        .replace("13.0000", "14.0000");
    fs::write(&bad_cusp_p, bad_cusp_txt).unwrap();
    run_expect_fail("bad_cusp", &[bad_cusp_p.to_str().unwrap()]);

    // 11. Inconsistent radii (jws < jmt)
    let bad_jws_p = dir.join("bad_jws");
    fs::write(
        &bad_jws_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            jmt: 45,
            jws: Some(30),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    run_expect_fail("bad_jws", &[bad_jws_p.to_str().unwrap()]);

    // 12. Duplicate component identity in multi-potential import
    let valid_p2 = dir.join("valid_al_copy");
    fs::write(&valid_p2, &valid_al).unwrap();
    run_expect_fail(
        "duplicate_identity",
        &[valid_p.to_str().unwrap(), valid_p2.to_str().unwrap()],
    );

    // 13. Mismatched bound deck (wrong element, ASA radius deficit, magnetic deck, non-ASCII deck)
    let run_expect_fail_msg = |tag: &str, args: &[&str], expected_substr: &str| {
        let out_dir = dir.join(format!("out_{tag}"));
        let mut cmd_args: Vec<&str> = vec!["kkr-import-must"];
        cmd_args.extend_from_slice(args);
        cmd_args.push("--output-dir");
        let out_str = out_dir.to_str().unwrap();
        cmd_args.push(out_str);
        let res = Command::new(baandi_bin())
            .args(&cmd_args)
            .output()
            .expect("invoke CLI");
        assert!(
            !res.status.success(),
            "negative control '{tag}' unexpectedly succeeded!"
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains(expected_substr),
            "negative control '{tag}' stderr did not contain '{expected_substr}': {stderr}"
        );
        assert_no_files(&out_dir);
    };

    let deck_cu = dir.join("deck_cu");
    write_synthetic_deck(&deck_cu, a_bohr, 1, 1, 0, &[("Cu", 1.0)]);
    run_expect_fail_msg(
        "deck_wrong_element",
        &[
            valid_p.to_str().unwrap(),
            "--deck",
            deck_cu.to_str().unwrap(),
        ],
        "not declared in bound deck",
    );

    let deck_deficit = dir.join("deck_radius_deficit");
    write_synthetic_deck(&deck_deficit, a_bohr + 0.5, 1, 1, 0, &[("Al", 1.0)]);
    run_expect_fail_msg(
        "deck_asa_radius_deficit",
        &[
            valid_p.to_str().unwrap(),
            "--deck",
            deck_deficit.to_str().unwrap(),
        ],
        "requires r_mt_bohr == R_WS",
    );

    let deck_mag = dir.join("deck_magnetic");
    write_synthetic_deck(&deck_mag, a_bohr, 2, 1, 0, &[("Al", 1.0)]);
    run_expect_fail_msg(
        "deck_magnetic",
        &[
            valid_p.to_str().unwrap(),
            "--deck",
            deck_mag.to_str().unwrap(),
        ],
        "spin_index=2",
    );

    let deck_xdr = dir.join("deck_xdr_form");
    write_synthetic_deck(&deck_xdr, a_bohr, 1, 1, 1, &[("Al", 1.0)]);
    run_expect_fail_msg(
        "deck_xdr_form",
        &[
            valid_p.to_str().unwrap(),
            "--deck",
            deck_xdr.to_str().unwrap(),
        ],
        "Default Potential Input File Form = 1",
    );
}

#[test]
fn existing_cli_defaults_unchanged() {
    let help = Command::new(baandi_bin())
        .arg("--help")
        .output()
        .expect("baandi --help");
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("kkr-import-must"));
    assert!(stdout.contains("kkr-preflight"));

    for sub in ["kkr", "kkr-preflight", "kkr-import-must"] {
        let out = Command::new(baandi_bin())
            .args([sub, "--help"])
            .output()
            .expect("subcommand --help");
        assert!(out.status.success(), "{sub} --help failed");
    }
}

#[test]
fn nspin2_v_mtz_and_metadata_divergence_rejected_even_with_allow_identical_nspin2() {
    let dir = fresh_temp_dir("nspin2_metadata_guard");
    let r_ws = ((3.0 / (16.0 * PI)).cbrt()) * 7.6534;

    // 1. Otherwise identical nspin=2 pair differing ONLY in v_mtz header -> fail closed exit 2, ZERO files!
    let vmtz_path = dir.join("Al_nspin2_vmtz_diff");
    fs::write(
        &vmtz_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            nspin: 2,
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            v_mtz_ry: 0.0,
            channel2_v_mtz_ry_override: Some(-0.12),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_vmtz = dir.join("out_vmtz_diff");
    let res = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            vmtz_path.to_str().unwrap(),
            "--allow-identical-nspin2",
            "--output-dir",
            out_vmtz.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains("differ in v_mtz_ha"),
        "expected v_mtz_ha mismatch error, got: {stderr}"
    );
    assert_no_files(&out_vmtz);

    // 2. Otherwise identical nspin=2 pair differing ONLY in e_fermi -> fail closed exit 2, ZERO files!
    let ef_path = dir.join("Al_nspin2_ef_diff");
    fs::write(
        &ef_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            nspin: 2,
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            channel2_e_fermi_ry_override: Some(0.56),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_ef = dir.join("out_ef_diff");
    let res_ef = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            ef_path.to_str().unwrap(),
            "--allow-identical-nspin2",
            "--output-dir",
            out_ef.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_ef.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&res_ef.stderr).contains("differ in e_fermi_ha"));
    assert_no_files(&out_ef);

    // 3. Otherwise identical nspin=2 pair differing ONLY in core eigenvalue -> fail closed exit 2, ZERO files!
    let core_path = dir.join("Al_nspin2_core_diff");
    fs::write(
        &core_path,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            nspin: 2,
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            channel2_core_eig_shift_ry: 0.05,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_core = dir.join("out_core_diff");
    let res_core = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            core_path.to_str().unwrap(),
            "--allow-identical-nspin2",
            "--output-dir",
            out_core.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_core.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&res_core.stderr).contains("differ at core state"));
    assert_no_files(&out_core);
}

#[test]
fn discriminator_nonzero_v_mtz_gauge_fails_closed_while_zero_succeeds() {
    let dir = fresh_temp_dir("disc_vmtz");
    let r_ws = ((3.0 / (16.0 * PI)).cbrt()) * 7.6534;

    // Zero v_mtz succeeds unambiguously (shifted and unshifted conventions are identical).
    let zero_p = dir.join("Al_vmtz_zero");
    fs::write(
        &zero_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            v_mtz_ry: 0.0,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_ok = dir.join("out_ok");
    let ok = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            zero_p.to_str().unwrap(),
            "--output-dir",
            out_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(ok.status.success());
    let rec: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_ok.join(MUST_RECEIPT_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(rec["components"][0]["v_mtz_ha"], 0.0);
    assert_eq!(rec["components"][0]["v_zero_ha"], 0.0);

    // Nonzero v_mtz (-0.24 Ry and +0.05 Ry) MUST fail closed (exit 2, ZERO output files).
    for (tag, v_mtz_ry) in [("neg", -0.24_f64), ("pos", 0.05_f64)] {
        let p = dir.join(format!("Al_vmtz_{tag}"));
        fs::write(
            &p,
            build_synthetic_must_bytes(&SyntheticMustOptions {
                z_atom: 13.0,
                r_mt_bohr: r_ws,
                v_mtz_ry,
                ..SyntheticMustOptions::default()
            }),
        )
        .unwrap();
        let out_bad = dir.join(format!("out_bad_{tag}"));
        let res = Command::new(baandi_bin())
            .args([
                "kkr-import-must",
                p.to_str().unwrap(),
                "--output-dir",
                out_bad.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(res.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains("nonzero v_mtz"),
            "expected nonzero v_mtz rejection, got: {stderr}"
        );
        assert_no_files(&out_bad);
    }
}

#[test]
fn discriminator_rmt_less_than_rws_fails_closed_for_both_jws_eq_jmt_and_jws_gt_jmt() {
    let dir = fresh_temp_dir("disc_rmt_rws");
    let a_bohr = 7.6534_f64;
    let r_ws = ((3.0 / (16.0 * PI)).cbrt()) * a_bohr;
    let deck_dir = dir.join("asa_deck");
    write_synthetic_deck(&deck_dir, a_bohr, 1, 1, 0, &[("Al", 1.0)]);

    // 1. Exact r_mt == R_WS succeeds with resampling_applied == false.
    let exact_p = dir.join("Al_exact");
    fs::write(
        &exact_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws,
            jmt: 45,
            jws: Some(45),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_exact = dir.join("out_exact");
    let ok = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            exact_p.to_str().unwrap(),
            "--deck",
            deck_dir.to_str().unwrap(),
            "--output-dir",
            out_exact.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(ok.status.success());

    // 2. ASA r_mt < R_WS with jws == jmt fails closed (exit 2, ZERO files).
    let def_eq_p = dir.join("Al_deficit_jws_eq_jmt");
    fs::write(
        &def_eq_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws - 0.15,
            jmt: 45,
            jws: Some(45),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_eq = dir.join("out_def_eq");
    let res_eq = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            def_eq_p.to_str().unwrap(),
            "--deck",
            deck_dir.to_str().unwrap(),
            "--output-dir",
            out_eq.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_eq.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&res_eq.stderr).contains("requires r_mt_bohr == R_WS"));
    assert_no_files(&out_eq);

    // 3. ASA r_mt < R_WS with jws > jmt (Ag-style: r_ws_bohr > R_WS yet stored potential ends at r_mt < R_WS!)
    //    MUST ALSO fail closed (exit 2, ZERO files; zero silent extrapolation!).
    let def_gt_p = dir.join("Al_deficit_jws_gt_jmt");
    fs::write(
        &def_gt_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws - 0.25,
            jmt: 45,
            jws: Some(50),
            n_rho1: 50,
            n_rho2: 50,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_gt = dir.join("out_def_gt");
    let res_gt = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            def_gt_p.to_str().unwrap(),
            "--deck",
            deck_dir.to_str().unwrap(),
            "--output-dir",
            out_gt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_gt.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&res_gt.stderr).contains("requires r_mt_bohr == R_WS"));
    assert_no_files(&out_gt);

    // 4. ASA r_mt > R_WS (oversize) fails closed (exit 2, ZERO files).
    let over_p = dir.join("Al_oversize");
    fs::write(
        &over_p,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 13.0,
            r_mt_bohr: r_ws + 0.15,
            jmt: 45,
            jws: Some(45),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_over = dir.join("out_over");
    let res_over = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            over_p.to_str().unwrap(),
            "--deck",
            deck_dir.to_str().unwrap(),
            "--output-dir",
            out_over.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_over.status.code(), Some(2));
    assert_no_files(&out_over);
}

#[test]
fn discriminator_n_rho2_core_semicore_accounting_without_guessing() {
    let dir = fresh_temp_dir("disc_n_rho2");
    let r_mt = 2.75_f64;

    // 1. n_rho2 == 0 (Ag-style omission): succeeds, rho2_present=false, rho2_integral_jmt=null,
    //    core_states_electron_count=4, z_deep_core=2.0, core_density_csv_emitted=false (no fabricated core CSV!).
    let p_zero = dir.join("Ag_nrho2_zero");
    fs::write(
        &p_zero,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 47.0,
            include_z_deep_core: true,
            r_mt_bohr: r_mt,
            jmt: 45,
            jws: Some(49),
            n_rho1: 49,
            n_rho2: 0,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_zero = dir.join("out_nrho2_zero");
    let res0 = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            p_zero.to_str().unwrap(),
            "--output-dir",
            out_zero.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(res0.status.success());
    let files0: Vec<_> = fs::read_dir(&out_zero)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        files0.len(),
        2,
        "must write ONLY potential CSV + receipt (never fabricated core CSV)"
    );
    let rec0: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_zero.join(MUST_RECEIPT_FILENAME)).unwrap())
            .unwrap();
    let c0 = &rec0["components"][0];
    assert_eq!(c0["n_rho2"], 0);
    assert_eq!(c0["rho2_present"], false);
    assert!(c0["rho2_integral_jmt"].is_null());
    assert_eq!(c0["core_states_electron_count"], 4);
    assert_eq!(c0["z_deep_core"], 2.0);
    assert_eq!(c0["core_density_csv_emitted"], false);

    // 2. n_rho2 >= jmt with constant rho2(r) = c_val -> exact analytic integral = c_val * (r_mt - r_min).
    let x_start = -10.5_f64;
    let r_min = x_start.exp();
    let target_integral = 2.0_f64;
    let c_val = target_integral / (r_mt - r_min);
    let p_present = dir.join("Cu_nrho2_present");
    fs::write(
        &p_present,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 29.0,
            include_z_deep_core: true,
            x_start,
            r_mt_bohr: r_mt,
            jmt: 45,
            jws: Some(45),
            n_rho1: 45,
            n_rho2: 45,
            rho2_constant_density: Some(c_val),
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_present = dir.join("out_nrho2_present");
    let res1 = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            p_present.to_str().unwrap(),
            "--output-dir",
            out_present.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(res1.status.success());
    let rec1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_present.join(MUST_RECEIPT_FILENAME)).unwrap())
            .unwrap();
    let c1 = &rec1["components"][0];
    assert_eq!(c1["n_rho2"], 45);
    assert_eq!(c1["rho2_present"], true);
    assert_eq!(c1["core_states_electron_count"], 4);
    assert_eq!(c1["core_density_csv_emitted"], false);
    assert!(
        (c1["rho2_integral_jmt"].as_f64().unwrap() - target_integral).abs() < 1e-10,
        "rho2_integral_jmt={} vs expected {target_integral}",
        c1["rho2_integral_jmt"]
    );

    // 3. 0 < n_rho2 < jmt (inconsistent truncated core density) -> fail closed exit 2, ZERO files!
    let p_bad = dir.join("Cu_nrho2_partial");
    fs::write(
        &p_bad,
        build_synthetic_must_bytes(&SyntheticMustOptions {
            z_atom: 29.0,
            r_mt_bohr: r_mt,
            jmt: 45,
            jws: Some(45),
            n_rho1: 45,
            n_rho2: 10,
            ..SyntheticMustOptions::default()
        }),
    )
    .unwrap();
    let out_bad = dir.join("out_nrho2_bad");
    let res_bad = Command::new(baandi_bin())
        .args([
            "kkr-import-must",
            p_bad.to_str().unwrap(),
            "--output-dir",
            out_bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_bad.status.code(), Some(2));
    assert_no_files(&out_bad);
}
