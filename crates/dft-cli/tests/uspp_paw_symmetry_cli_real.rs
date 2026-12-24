//! Spec `docs/roadmap/uspp-paw-symmetry-spec.md` section 11: the user-facing
//! path. `baandi run` with a TOML input, `symmetry.mode = "auto"`, forces and
//! stress, on real USPP (GBRV) and PAW (PSlibrary) files (never committed),
//! against the same input with `symmetry.mode = "off"`. Gates as the engine
//! gates of `dft-engine/tests/uspp_paw_symmetry_derivatives_real.rs`:
//! `|dE| <= 1e-10` Ha, `max |dF| <= 1e-6` Ha/Bohr,
//! `max |dsigma| <= 1e-8` Ha/Bohr^3. Both arms use the FFT grid chosen by
//! the symmetry run (written explicitly into both inputs).
//!
//! ```text
//! BAANDI_SYM_REAL_UPF_DIR=<dir> BAANDI_SYM_CLI_KINDS=uspp,paw \
//! cargo test --release -p dft-cli --test uspp_paw_symmetry_cli_real -- \
//!   --ignored --nocapture --test-threads=1
//! ```
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let base = std::env::var_os("BAANDI_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("uspp-paw-sym-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(d: &Path, text: &str) -> serde_json::Value {
    std::fs::write(d.join("input.toml"), text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dft-cli"))
        .current_dir(d)
        .args(["run", "input.toml"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(d.join("results").join("results.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// Diamond Si (a = 10.2612128567 Bohr), bond along [111] stretched, atoms
/// at +-0.131 (1, 1, 1) (D3d, symmorphic), ecutrho = 4 ecutwfc = 160 Ry,
/// unshifted 2x2x2 mesh, 8 bands, PBE from the file.
fn input(upf: &str, symmetry: &str, grid: Option<[u64; 3]>) -> String {
    let h = 10.2612128567 / 2.;
    let grid = grid.map_or(String::new(), |g| {
        format!("fft_grid = [{}, {}, {}]\n", g[0], g[1], g[2])
    });
    format!(
        "[system]\nname = \"si-distorted\"\nlattice_unit = \"bohr\"\nlattice_vectors = [[0.0, {h}, {h}], [{h}, 0.0, {h}], [{h}, {h}, 0.0]]\n\
[[system.atoms]]\nspecies = \"Si\"\nfractional = [-0.131, -0.131, -0.131]\n\
[[system.atoms]]\nspecies = \"Si\"\nfractional = [0.131, 0.131, 0.131]\n\
[pseudopotentials]\nSi = \"{upf}\"\n\
[basis]\necutwfc_ry = 40.0\nkgrid = [2, 2, 2]\n{grid}\
[xc]\nfunctional = \"pbe\"\n\
[scf]\nnbands = 8\nstandard_threshold_ha = 5e-14\n\
[output]\nforces = true\nstress = true\n\
[symmetry]\nmode = \"{symmetry}\"\n"
    )
}

fn matrix(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0., |m: f64, (x, y)| m.max((x - y).abs()))
}

#[test]
#[ignore = "real UPF files needed (spec section 11); release: see the module documentation"]
fn symmetry_auto_forces_and_stress_match_symmetry_off() {
    let upfs = std::env::var("BAANDI_SYM_REAL_UPF_DIR").expect("BAANDI_SYM_REAL_UPF_DIR");
    let kinds = std::env::var("BAANDI_SYM_CLI_KINDS").unwrap_or_else(|_| "uspp,paw".into());
    let mut failures = Vec::new();
    for kind in kinds.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let file = match kind {
            "uspp" => "si_pbe_v1.uspp.F.UPF",
            "paw" => "Si.pbe-n-kjpaw_psl.1.0.0.UPF",
            _ => panic!("unknown kind {kind}"),
        };
        let upf = format!("{upfs}/{file}");
        let d = dir(kind);
        // The symmetry run picks a symmetry-compatible grid; both arms then
        // use it explicitly.
        let probe = run(&d, &input(&upf, "auto", None));
        let g = &probe["basis"]["fft_grid"];
        let grid = [0, 1, 2].map(|i| g[i].as_u64().unwrap());
        let sym = run(&d, &input(&upf, "auto", Some(grid)));
        let off = run(&d, &input(&upf, "off", Some(grid)));
        let energy = |r: &serde_json::Value| r["energies"]["total"]["ha"].as_f64().unwrap();
        let de = (energy(&sym) - energy(&off)).abs();
        let df = max_diff(
            &matrix(&sym["forces"]["values"]),
            &matrix(&off["forces"]["values"]),
        );
        let ds = max_diff(
            &matrix(&sym["stress"]["values"]),
            &matrix(&off["stress"]["values"]),
        );
        let fmax = matrix(&off["forces"]["values"])
            .iter()
            .fold(0., |m: f64, v| m.max(v.abs()));
        let aug = sym["forces"]["per_term"]["augmentation"].is_array()
            && sym["stress"]["per_term"]["augmentation"].is_array();
        let ops = sym["symmetry"]["density_operations"]
            .as_array()
            .map_or(0, Vec::len);
        let k_count = |r: &serde_json::Value| r["kpoints"]["count"].as_u64().unwrap_or(0);
        let (k_sym, k_off) = (k_count(&sym), k_count(&off));
        println!(
            "{{\"case\":\"cli-{kind}-si-distorted\",\"grid\":{grid:?},\"density_operations\":{},\"k_sym\":{},\"k_off\":{},\"converged\":[{},{}],\"e_sym_ha\":{:.13},\"e_off_ha\":{:.13},\"abs_de_ha\":{de:.3e},\"max_df_ha_bohr\":{df:.3e},\"max_dsigma_ha_bohr3\":{ds:.3e},\"max_abs_force_off\":{fmax:.6e},\"augmentation_terms\":{aug},\"forces_sym\":{},\"stress_sym\":{}}}",
            ops,
            k_sym,
            k_off,
            sym["convergence"]["converged"],
            off["convergence"]["converged"],
            energy(&sym),
            energy(&off),
            sym["forces"]["values"],
            sym["stress"]["values"],
        );
        if !(sym["convergence"]["converged"] == true
            && off["convergence"]["converged"] == true
            && de <= 1e-10
            && df <= 1e-6
            && ds <= 1e-8
            && aug
            && fmax > 1e-4
            && ops > 1
            && k_sym < k_off)
        {
            failures.push(format!(
                "{kind}: |dE| {de:e}, dF {df:e}, dsigma {ds:e}, |G| {ops}, k {k_sym}/{k_off}"
            ));
        }
        std::fs::remove_dir_all(d).unwrap();
    }
    assert!(failures.is_empty(), "{failures:?}");
}
