//! R4B-CRPA slice 1 `baandi crpa` adapter gates on a synthetic UPF (never
//! reference evidence): outputs written; the independent Python reader
//! (`scripts/tests/test_crpa_outputs.py`) recomputes the Kanamori and Hubbard
//! averages from the tensor CSV and checks them against the CSV and JSON
//! records, the eV columns, the w = 0 block of the grid file and the tensor
//! symmetries; `[task] type = "crpa"` selects the job and gives identical
//! numbers; bad keys and slice-2 settings reject.
//!
//! Fast gate: `cargo test -p dft-cli --test crpa_r4b`
#[allow(dead_code)]
mod common;
use serde_json::Value;
use std::{fs, path::Path, path::PathBuf, process::Command};

fn atomic(z: f64) -> String {
    let mut pp = common::gaussian_with(z, 0.8, true, 401)
        .replace("SLA PZ", "SLA PW")
        .replace(
            "<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>",
            "<PP_DIJ>-1 0.1 0 0.1 -0.5 0 0 0 0.8</PP_DIJ>",
        );
    let p = dft_upf::parse_upf(&pp).unwrap();
    let array = |f: &dyn Fn(f64) -> f64| {
        p.mesh()
            .r()
            .iter()
            .map(|&r| format!("{:.17e}", f(r)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let rho = array(&|r| {
        4. * z
            * std::f64::consts::PI
            * r
            * r
            * (1. / (2.25 * std::f64::consts::PI)).powf(1.5)
            * (-r * r / 2.25).exp()
    });
    let start = pp.find("<PP_RHOATOM>").unwrap() + "<PP_RHOATOM>".len();
    let end = pp.find("</PP_RHOATOM>").unwrap();
    pp.replace_range(start..end, &rho);
    pp.replace("number_of_wfc=\"0\"", "number_of_wfc=\"2\"").replace(
        "</UPF>",
        &format!(
            "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC></UPF>",
            array(&|r| r * (-0.6 * r * r).exp()),
            array(&|r| r * r * (-0.5 * r * r).exp())
        ),
    )
}

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("r4b-crpa-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ion.upf"), atomic(2.)).unwrap();
        Self(dir)
    }
    fn input(&self, label: &str, tables: &str) -> PathBuf {
        let text = format!(
            "[system]\nname='R4B crpa'\nlattice_unit='bohr'\nlattice_vectors=[[6.0,0.0,0.0],[0.7,5.5,0.0],[0.3,0.4,6.5]]\n[[system.atoms]]\nspecies='Xx'\nfractional=[0.13,0.21,0.37]\n[pseudopotentials]\nXx='ion.upf'\n[basis]\necutwfc_ry=8.0\nkgrid=[2,2,2]\n[xc]\nfunctional='lda-pw'\n[scf]\nmax_iterations=150\n{tables}\n"
        );
        let path = self.0.join(format!("{label}.toml"));
        fs::write(&path, text).unwrap();
        path
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        for (key, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            cmd.env_remove(key);
        }
        cmd.current_dir(&self.0);
        cmd
    }
    fn run(&self, input: &Path, out: &str) -> std::process::Output {
        self.command()
            .arg("crpa")
            .arg(input)
            .arg("--output-dir")
            .arg(self.0.join(out))
            .output()
            .unwrap()
    }
}

fn ok(o: &std::process::Output) {
    assert!(
        o.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}

const SUBSPACE: &str =
    "[subspace]\nspecies='Xx'\norbitals=['sp3']\nk_mesh=[2,2,2]\nbands=12\nband_range=[1,8]\n";

#[test]
fn crpa_outputs_reader_and_task_entry() {
    let case = Case::new("outputs");
    let input = case.input(
        "grid",
        &format!("{SUBSPACE}[crpa]\necut_chi_ha=2.0\nfrequencies='grid'\nfrequency_points=4\nband_block=4\n"),
    );
    let o = case.run(&input, "out");
    ok(&o);
    println!(
        "{}",
        String::from_utf8_lossy(&o.stdout)
            .lines()
            .last()
            .unwrap_or("")
    );
    let out = case.0.join("out");
    for name in [
        "crpa.json",
        "crpa_U.csv",
        "crpa_V.csv",
        "crpa_kanamori.csv",
        "crpa_U_iw.csv",
        "results.json",
    ] {
        assert!(out.join(name).is_file(), "{name}");
    }
    let record: Value =
        serde_json::from_str(&fs::read_to_string(out.join("crpa.json")).unwrap()).unwrap();
    assert_eq!(record["adr"], "0062");
    assert_eq!(record["settings"]["scheme"], "weighted");
    assert_eq!(record["settings"]["q0"], "madelung");
    let s = &record["summary"];
    assert_eq!(s["n_orb"], 4);
    assert!(s["m0_defect"].as_f64().unwrap() < 1e-10);
    assert!(s["loewner_v_minus_u_static"].as_f64().unwrap() >= -1e-12);
    assert!(s["loewner_frequency_order"].as_f64().unwrap() >= -1e-12);
    assert_eq!(record["q_points"].as_array().unwrap().len(), 8);
    // Independent reader.
    let reader =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/tests/test_crpa_outputs.py");
    let o = Command::new("python3")
        .arg("-I")
        .arg(&reader)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    println!("{}", String::from_utf8_lossy(&o.stdout).trim());
    // [task] type = "crpa" single entry: same static tensor bits.
    let task = case.input(
        "input",
        &format!("[task]\ntype='crpa'\n[output]\ndirectory='task'\n{SUBSPACE}[crpa]\necut_chi_ha=2.0\nband_block=4\n"),
    );
    let o = case.command().arg("-i").arg(&task).output().unwrap();
    ok(&o);
    let a = fs::read_to_string(out.join("crpa_U.csv")).unwrap();
    let b = fs::read_to_string(case.0.join("task/crpa_U.csv")).unwrap();
    assert_eq!(a, b, "static tensor of the grid run equals the static run");
    assert!(!case.0.join("task/crpa_U_iw.csv").exists());
}

#[test]
fn crpa_input_guards() {
    let case = Case::new("guards");
    for (label, extra, needle) in [
        (
            "scheme",
            "[crpa]\necut_chi_ha=2.0\nscheme='disentangled'\n",
            "must be 'weighted' or 'band'",
        ),
        ("q0", "[crpa]\necut_chi_ha=2.0\nq0='gygi'\n", "crpa.q0"),
        (
            "neighbors",
            "[crpa]\necut_chi_ha=2.0\nneighbors=1\n",
            "slice 2",
        ),
        (
            "unknown",
            "[crpa]\necut_chi_ha=2.0\nextra=1\n",
            "unknown field",
        ),
        ("bands", "[crpa]\necut_chi_ha=2.0\nbands=10\n", "differ"),
        (
            "static",
            "[crpa]\necut_chi_ha=2.0\nfrequency_points=4\n",
            "frequencies = 'grid'",
        ),
        ("chi", "[crpa]\necut_chi_ha=40.0\n", "ecut_chi"),
    ] {
        let input = case.input(label, &format!("{SUBSPACE}{extra}"));
        let o = case.run(&input, label);
        assert!(!o.status.success(), "{label} should fail");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(needle), "{label}: {e}");
    }
}
