//! C2: a cubic synthetic atom cuts through a nearly degenerate p shell.
use serde_json::Value;
use std::{fs, process::Command};

#[test]
fn near_gap_is_reported_without_changing_the_scf() {
    let dir = std::env::temp_dir().join(format!("c2-near-gap-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let generated = Command::new("python3")
        .args(["-I", "-c", include_str!("g4g_fixture.py")])
        .output()
        .unwrap();
    assert!(generated.status.success());
    fs::write(dir.join("syn.xml"), generated.stdout).unwrap();
    fs::write(
        dir.join("input.toml"),
        r#"
[system]
name='C2 synthetic near-degenerate Gamma atom'
lattice_unit='bohr'
lattice_vectors=[[6.0,0.0,0.0],[0.0,6.0,0.0],[0.0,0.0,6.0]]
[[system.atoms]]
species='O'
fractional=[0.0,0.0,0.0]
[pseudopotentials]
O='syn.xml'
[basis]
ecutwfc_ry=4.0
kpoints=[[0.0,0.0,0.0]]
[xc]
functional='pbe'
[scf]
threads=1
nbands=5
max_iterations=10
"#,
    )
    .unwrap();
    let mut results = Vec::new();
    for (out, silent, observed) in [
        ("stream", false, false),
        ("silent", true, false),
        ("observed", false, true),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_dft-cli"));
        command
            .current_dir(&dir)
            .args(["run", "input.toml", "--output-dir", out]);
        if silent {
            command.arg("--no-progress");
        }
        if observed {
            command.arg("--observe");
        }
        let output = command.output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(3),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value =
            serde_json::from_slice(&fs::read(dir.join(out).join("results.json")).unwrap()).unwrap();
        let warnings: Vec<_> = result["reference_scf"]["iterations"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r["near_gap_warnings"].as_array().into_iter().flatten())
            .collect();
        assert!(!warnings.is_empty(), "no unresolved band edges in ten maps");
        for w in &warnings {
            assert_eq!(w["homo_k_index"], 0);
            assert_eq!(w["lumo_k_index"], 0);
            assert_eq!(w["homo_band_index"], 2);
            assert_eq!(w["lumo_band_index"], 3);
            assert!(w["gap_ha"].as_f64().unwrap() <= w["threshold_ha"].as_f64().unwrap());
            assert!(
                w["recommendation"]
                    .as_str()
                    .unwrap()
                    .contains("Fermi-Dirac")
            );
        }
        assert!(String::from_utf8_lossy(&output.stderr).contains("SCF near-gap warning:"));
        if !silent {
            let events: Vec<Value> = fs::read_to_string(dir.join(out).join("progress.jsonl"))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            let live: Vec<_> = events
                .iter()
                .filter(|e| e["code"] == "fixed_occupation_near_gap")
                .collect();
            assert_eq!(live.len(), warnings.len());
            for (a, b) in live.iter().zip(&warnings) {
                for key in [
                    "iteration",
                    "spin_index",
                    "gap_ha",
                    "threshold_ha",
                    "homo_k_index",
                    "lumo_k_index",
                ] {
                    assert_eq!(a[key], b[key]);
                }
            }
            let end = events.iter().find(|e| e["event"] == "scf_end").unwrap();
            assert_eq!(end["error"], result["reference_scf"]["exit_reason"]);
        }
        if observed {
            let runtime: Value =
                serde_json::from_slice(&fs::read(dir.join(out).join("runtime.json")).unwrap())
                    .unwrap();
            assert_eq!(
                runtime["exit_reason"],
                result["reference_scf"]["exit_reason"]
            );
            let terminal: Value = serde_json::from_str(
                fs::read_to_string(dir.join(out).join("events.jsonl"))
                    .unwrap()
                    .lines()
                    .last()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                terminal["data"]["exit_reason"],
                result["reference_scf"]["exit_reason"]
            );
        }
        results.push(result);
    }
    assert_eq!(results[0]["energies"], results[1]["energies"]);
    assert_eq!(
        fs::read(dir.join("stream/density.bin")).unwrap(),
        fs::read(dir.join("silent/density.bin")).unwrap()
    );
    assert_eq!(results[0]["energies"], results[2]["energies"]);
    assert_eq!(
        fs::read(dir.join("stream/density.bin")).unwrap(),
        fs::read(dir.join("observed/density.bin")).unwrap()
    );
    fs::remove_dir_all(dir).unwrap();
}
