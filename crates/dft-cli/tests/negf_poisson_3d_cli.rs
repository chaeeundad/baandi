//! Binary end-to-end tests for strictly model-only 3D self-consistent Poisson-NEGF
//! (`[task] type = "negf-poisson-3d-model"` + `[negf_poisson_3d_model]`).

use dft_cli::workflow::ProducerIdentity;
use dft_engine::negf_poisson_3d::{
    BasisGridMap, MODEL_TAG, NegfPoisson3dConfig, solve_poisson_negf_3d,
};
use dft_negf::{
    greens::adjoint,
    keldysh_scf::KeldyshSystem,
    two_terminal::{Lead, SolverSettings, TwoTerminalSystem},
};
use dft_physics::mixed_poisson::{
    ChargeDensityGrid, DirichletZBoundary, MixedPoissonGrid, solve_mixed_poisson,
};
use dft_units::{Bohr, ElectronPotentialEnergyHa, ElectrostaticPotentialHaPerE};
use faer::{Mat, Side};
use ndarray::Array3;
use num_complex::Complex64 as C64;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static SERIAL: AtomicUsize = AtomicUsize::new(0);

struct Workspace(PathBuf);

impl Workspace {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "baandi-negf3d-{tag}-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn baandi(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        cmd.current_dir(&self.0);
        for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("BAANDI_")) {
            if k != "BAANDI_TEST_TMP" {
                cmd.env_remove(k);
            }
        }
        cmd
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_code(out: &Output, expected: i32, ctx: &str) {
    assert_eq!(
        out.status.code(),
        Some(expected),
        "{ctx}: expected exit {expected}, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn mat_to_json(m: &Mat<C64>) -> Value {
    let rows: Vec<Vec<[f64; 2]>> = (0..m.nrows())
        .map(|r| {
            (0..m.ncols())
                .map(|c| [m[(r, c)].re, m[(r, c)].im])
                .collect()
        })
        .collect();
    json!(rows)
}

fn json_to_mat(v: &Value) -> Mat<C64> {
    let rows = v.as_array().expect("matrix rows");
    let nrows = rows.len();
    let ncols = rows[0].as_array().expect("matrix cols").len();
    Mat::from_fn(nrows, ncols, |r, c| {
        let pair = rows[r][c].as_array().expect("complex pair");
        C64::new(pair[0].as_f64().unwrap(), pair[1].as_f64().unwrap())
    })
}

fn array3_to_json(a: &Array3<f64>) -> Value {
    let shape = a.shape();
    let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
    let data: Vec<Vec<Vec<f64>>> = (0..nx)
        .map(|i| {
            (0..ny)
                .map(|j| (0..nz).map(|k| a[[i, j, k]]).collect())
                .collect()
        })
        .collect();
    json!(data)
}

fn json_to_array3(v: &Value) -> Array3<f64> {
    let xs = v.as_array().expect("nx");
    let nx = xs.len();
    let ny = xs[0].as_array().expect("ny").len();
    let nz = xs[0][0].as_array().expect("nz").len();
    let mut out = Array3::<f64>::zeros((nx, ny, nz));
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                out[[i, j, k]] = xs[i][j][k].as_f64().unwrap();
            }
        }
    }
    out
}

fn max_abs_mat_diff(a: &Mat<C64>, b: &Mat<C64>) -> f64 {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    let mut m = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            m = m.max((a[(r, c)] - b[(r, c)]).norm());
        }
    }
    m
}

fn max_abs_array3_diff(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn reflect_array3_z(a: &Array3<f64>) -> Array3<f64> {
    let [nx, ny, nz] = [a.shape()[0], a.shape()[1], a.shape()[2]];
    let mut out = Array3::<f64>::zeros((nx, ny, nz));
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                out[[i, j, nz - 1 - k]] = a[[i, j, k]];
            }
        }
    }
    out
}

/// Build an explicitly Löwdin-orthogonalized set of 3D interior-supported Gaussian
/// orbitals so tests can both pass them via `explicit_from_model_file` and reflect
/// them bit-for-bit in `z` without eigenvector sign ambiguity.
fn build_explicit_lowdin_orbitals(
    grid: MixedPoissonGrid,
    centers: &[[f64; 3]],
    sigmas: &[f64],
) -> Vec<Array3<f64>> {
    let [nx, ny, nz] = grid.dims();
    let lx = grid.periodic_transverse_lengths_bohr()[0].0;
    let ly = grid.periodic_transverse_lengths_bohr()[1].0;
    let dv = grid.voxel_volume_bohr3();
    let n = centers.len();

    let mut raw = Vec::with_capacity(n);
    for (&c, &sigma) in centers.iter().zip(sigmas.iter()) {
        let mut arr = Array3::<f64>::zeros((nx, ny, nz));
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        for i in 0..nx {
            let mut dx = grid.x_bohr(i).unwrap().0 - c[0];
            dx -= lx * (dx / lx).round();
            for j in 0..ny {
                let mut dy = grid.y_bohr(j).unwrap().0 - c[1];
                dy -= ly * (dy / ly).round();
                for k in 1..(nz - 1) {
                    let dz = grid.z_bohr(k).unwrap().0 - c[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    arr[[i, j, k]] = (-r2 * inv_2s2).exp();
                }
            }
        }
        raw.push(arr);
    }

    let mut gram = Mat::<f64>::zeros(n, n);
    for a in 0..n {
        for b in a..n {
            let mut sum = 0.0_f64;
            for i in 0..nx {
                for j in 0..ny {
                    for k in 1..(nz - 1) {
                        sum += raw[a][[i, j, k]] * raw[b][[i, j, k]];
                    }
                }
            }
            let val = sum * dv;
            gram[(a, b)] = val;
            gram[(b, a)] = val;
        }
    }
    let evd = gram.self_adjoint_eigen(Side::Lower).unwrap();
    let s_vec = evd.S().column_vector();
    let u = evd.U();
    let mut inv_sqrt = Mat::<f64>::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            let mut sum = 0.0_f64;
            for k in 0..n {
                sum += u[(a, k)] * s_vec[k].powf(-0.5) * u[(b, k)];
            }
            inv_sqrt[(a, b)] = sum;
        }
    }

    let mut ortho = Vec::with_capacity(n);
    for a in 0..n {
        let mut psi = Array3::<f64>::zeros((nx, ny, nz));
        for (b, raw_b) in raw.iter().enumerate() {
            let coeff = inv_sqrt[(a, b)];
            for i in 0..nx {
                for j in 0..ny {
                    for k in 1..(nz - 1) {
                        psi[[i, j, k]] += coeff * raw_b[[i, j, k]];
                    }
                }
            }
        }
        ortho.push(psi);
    }
    ortho
}

/// Fast, genuinely asymmetric 4-orbital two-terminal junction with strictly interior
/// sites `{1, 2}` (zero direct lead coupling), unequal leads, and off-center interior `rho_ext`.
fn asymmetric_4orb_system() -> TwoTerminalSystem {
    let mut device = Mat::<C64>::zeros(4, 4);
    for (i, &e) in [-0.25_f64, 0.35, -0.05, 0.20].iter().enumerate() {
        device[(i, i)] = C64::new(e, 0.0);
    }
    for &(i, j, t) in &[
        (0, 1, -0.45_f64),
        (1, 2, -0.35),
        (2, 3, -0.50),
        (0, 2, -0.15),
        (1, 3, -0.10),
    ] {
        device[(i, j)] = C64::new(t, 0.0);
        device[(j, i)] = C64::new(t, 0.0);
    }
    let mut left_h00 = Mat::<C64>::zeros(1, 1);
    left_h00[(0, 0)] = C64::new(0.10, 0.0);
    let mut left_h01 = Mat::<C64>::zeros(1, 1);
    left_h01[(0, 0)] = C64::new(-1.05, 0.0);

    let mut right_h00 = Mat::<C64>::zeros(1, 1);
    right_h00[(0, 0)] = C64::new(-0.15, 0.0);
    let mut right_h01 = Mat::<C64>::zeros(1, 1);
    right_h01[(0, 0)] = C64::new(-0.85, 0.0);

    let mut v_ld = Mat::<C64>::zeros(1, 4);
    v_ld[(0, 0)] = C64::new(-0.70, 0.0);
    let mut v_dr = Mat::<C64>::zeros(4, 1);
    v_dr[(3, 0)] = C64::new(-0.25, 0.0);

    TwoTerminalSystem {
        device,
        left: Lead {
            h00: left_h00,
            h01: left_h01,
        },
        v_left_device: v_ld,
        right: Lead {
            h00: right_h00,
            h01: right_h01,
        },
        v_device_right: v_dr,
        energy_unit: "Ha".to_owned(),
    }
}

fn mirror_two_terminal_z(sys: &TwoTerminalSystem) -> TwoTerminalSystem {
    TwoTerminalSystem {
        device: sys.device.clone(),
        left: Lead {
            h00: sys.right.h00.clone(),
            h01: adjoint(&sys.right.h01),
        },
        v_left_device: adjoint(&sys.v_device_right),
        right: Lead {
            h00: sys.left.h00.clone(),
            h01: adjoint(&sys.left.h01),
        },
        v_device_right: adjoint(&sys.v_left_device),
        energy_unit: sys.energy_unit.clone(),
    }
}

fn two_terminal_model_json(
    sys: &TwoTerminalSystem,
    ext_charge: Option<&Array3<f64>>,
    orbitals: Option<&[Array3<f64>]>,
) -> Value {
    let mut obj = json!({
        "schema_version": 1,
        "model_tag": MODEL_TAG,
        "energy_unit": "Ha",
        "orthogonality": "orthonormal",
        "model_kind": "two_terminal",
        "device": mat_to_json(&sys.device),
        "left_h00": mat_to_json(&sys.left.h00),
        "left_h01": mat_to_json(&sys.left.h01),
        "v_left_device": mat_to_json(&sys.v_left_device),
        "right_h00": mat_to_json(&sys.right.h00),
        "right_h01": mat_to_json(&sys.right.h01),
        "v_device_right": mat_to_json(&sys.v_device_right),
    });
    if let Some(ext) = ext_charge {
        obj["external_charge_e_per_bohr3"] = array3_to_json(ext);
    }
    if let Some(orbs) = orbitals {
        let list: Vec<Value> = orbs.iter().map(array3_to_json).collect();
        obj["basis_orthonormal_orbitals"] = Value::Array(list);
    }
    obj
}

fn write_json(path: &Path, val: &Value) {
    fs::write(path, serde_json::to_vec_pretty(val).unwrap()).unwrap();
}

/// 1. `baandi validate FILE.toml --json` and `baandi negf-poisson-3d-model FILE.toml --plan-only --json`
///    succeed with zero compute and zero output directory creation.
#[test]
fn validate_and_plan_only_zero_compute() {
    let ws = Workspace::new("validate-plan");
    let sys = asymmetric_4orb_system();
    let mut ext = Array3::<f64>::zeros((4, 4, 6));
    ext[[1, 2, 2]] = 0.03;
    write_json(
        &ws.0.join("model.json"),
        &two_terminal_model_json(&sys, Some(&ext), None),
    );
    let toml_text = r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "out_dir"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "model.json"
fermi_energy_ha = 0.0
bias_split = 0.35
kt_left_ha = 0.02
spin_degeneracy = 2
eta_ha = 1e-9

[negf_poisson_3d_model.grid]
dims = [4, 4, 6]
lengths_bohr = [8.0, 8.0, 12.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = 2.0

[negf_poisson_3d_model.basis]
kind = "orthonormal_orbitals"
construction = "lowdin_gaussian_orbitals"
centers_bohr = [
  [3.0, 3.2, 2.8],
  [4.8, 4.6, 5.0],
  [3.4, 4.9, 7.2],
  [4.7, 3.1, 9.2],
]
sigmas_bohr = [1.1, 1.1, 1.1, 1.1]

[[negf_poisson_3d_model.samples]]
name = "bias_pos"
bias_ha = 0.25

[[negf_poisson_3d_model.samples]]
name = "bias_neg"
bias_ha = -0.25
"#;
    let input = ws.0.join("input.toml");
    fs::write(&input, toml_text).unwrap();

    let val_out = ws
        .baandi()
        .args(["validate", "input.toml", "--json"])
        .output()
        .unwrap();
    assert_code(&val_out, 0, "baandi validate --json");
    let val_json: Value = serde_json::from_slice(&val_out.stdout).unwrap();
    assert_eq!(val_json["valid"], true);
    assert_eq!(val_json["task"], "negf-poisson-3d-model");
    assert_eq!(val_json["model"], MODEL_TAG);
    assert_eq!(val_json["overrides"], json!([]));
    assert_eq!(val_json["findings"], json!([]));
    assert_eq!(val_json["plan"]["samples"].as_array().unwrap().len(), 2);
    assert_eq!(
        val_json["plan"]["unique_rho_ref_ids"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(
        !ws.0.join("out_dir").exists(),
        "validate must not create output directory"
    );

    let plan_out = ws
        .baandi()
        .args([
            "negf-poisson-3d-model",
            "input.toml",
            "--plan-only",
            "--json",
        ])
        .output()
        .unwrap();
    assert_code(
        &plan_out,
        0,
        "baandi negf-poisson-3d-model --plan-only --json",
    );
    let plan_json: Value = serde_json::from_slice(&plan_out.stdout).unwrap();
    assert_eq!(plan_json["model_tag"], MODEL_TAG);
    assert!(
        plan_json["plan_id"]
            .as_str()
            .unwrap()
            .starts_with("negf3d_")
    );
    assert_eq!(plan_json["samples"].as_array().unwrap().len(), 2);
    assert_eq!(plan_json["plan_sha256"], val_json["plan"]["plan_sha256"]);
    assert!(
        !ws.0.join("out_dir").exists(),
        "--plan-only must not create output directory"
    );
}

/// 2. `baandi FILE.toml` == `baandi -i FILE.toml` == `baandi negf-poisson-3d-model FILE.toml`
///    == direct `dft_engine::negf_poisson_3d::solve_poisson_negf_3d` library call (`<= 1e-13`).
#[test]
fn entry_point_and_library_parity() {
    let ws = Workspace::new("parity");
    let sys = asymmetric_4orb_system();
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [4, 4, 6]).unwrap();
    let centers = [
        [3.0, 3.2, 2.8],
        [4.8, 4.6, 5.0],
        [3.4, 4.9, 7.2],
        [4.7, 3.1, 9.2],
    ];
    let sigmas = [1.1, 1.1, 1.1, 1.1];
    let mut ext = Array3::<f64>::zeros((4, 4, 6));
    ext[[1, 2, 2]] = 0.04;
    write_json(
        &ws.0.join("model.json"),
        &two_terminal_model_json(&sys, Some(&ext), None),
    );

    let make_toml = |out_dir: &str| {
        format!(
            r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "{out_dir}"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "model.json"
fermi_energy_ha = 0.02
bias_ha = 0.30
bias_split = 0.35
kt_left_ha = 0.025
spin_degeneracy = 2
eta_ha = 1e-10
cache = "off"

[negf_poisson_3d_model.grid]
dims = [4, 4, 6]
lengths_bohr = [8.0, 8.0, 12.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = 2.0

[negf_poisson_3d_model.basis]
kind = "orthonormal_orbitals"
construction = "lowdin_gaussian_orbitals"
centers_bohr = [
  [3.0, 3.2, 2.8],
  [4.8, 4.6, 5.0],
  [3.4, 4.9, 7.2],
  [4.7, 3.1, 9.2],
]
sigmas_bohr = [1.1, 1.1, 1.1, 1.1]
"#
        )
    };
    fs::write(ws.0.join("pos.toml"), make_toml("out_pos")).unwrap();
    fs::write(ws.0.join("dash_i.toml"), make_toml("out_dash_i")).unwrap();

    let out_pos = ws.baandi().arg("pos.toml").output().unwrap();
    assert_code(&out_pos, 0, "baandi FILE.toml");

    let out_dash_i = ws.baandi().args(["-i", "dash_i.toml"]).output().unwrap();
    assert_code(&out_dash_i, 0, "baandi -i FILE.toml");

    let out_sub = ws
        .baandi()
        .args([
            "negf-poisson-3d-model",
            "pos.toml",
            "--output-dir",
            "out_sub",
        ])
        .output()
        .unwrap();
    assert_code(&out_sub, 0, "baandi negf-poisson-3d-model FILE.toml");

    // Direct library oracle call.
    let basis_map = BasisGridMap::lowdin_gaussian_orbitals(grid, &centers, &sigmas).unwrap();
    let mut cfg = NegfPoisson3dConfig::symmetric(0.02, 0.30, 0.025, 2.0);
    cfg.bias_split = 0.35;
    cfg.external_charge_e_per_bohr3 = Some(ext);
    let settings = SolverSettings {
        eta: 1e-10,
        ..SolverSettings::default()
    };
    let lib_res = solve_poisson_negf_3d(
        KeldyshSystem::TwoTerminal(&sys),
        &basis_map,
        &cfg,
        &settings,
    )
    .unwrap();

    for label in ["out_pos", "out_dash_i", "out_sub"] {
        let s = read_json(&ws.0.join(label).join("samples/default/sample_result.json"));
        assert_eq!(s["model_tag"], MODEL_TAG);
        assert_eq!(s["converged"], true);
        assert_eq!(
            s["iterations"].as_u64().unwrap() as usize,
            lib_res.iterations
        );
        assert!(
            (s["current_au"].as_f64().unwrap() - lib_res.current_au).abs() <= 1e-13,
            "{label}: current_au mismatch"
        );
        assert!(
            (s["signed_terminal_window_left_au"].as_f64().unwrap()
                - lib_res.signed_terminal_window_left_au)
                .abs()
                <= 1e-13
        );
        assert!(
            (s["signed_terminal_window_right_au"].as_f64().unwrap()
                - lib_res.signed_terminal_window_right_au)
                .abs()
                <= 1e-13
        );
        assert!(
            max_abs_mat_diff(
                &json_to_mat(&s["projected_delta_h_ha"]),
                &lib_res.projected_delta_h_ha
            ) <= 1e-13
        );
        assert!(max_abs_mat_diff(&json_to_mat(&s["rho"]), &lib_res.rho) <= 1e-13);
        assert!(
            max_abs_array3_diff(
                &json_to_array3(&s["u_el_ha"]),
                &lib_res.electron_potential_energy_ha
            ) <= 1e-13
        );
        assert!(
            max_abs_array3_diff(
                &json_to_array3(&s["phi_ha_per_e"]),
                &lib_res.electrostatic_potential_ha_per_e
            ) <= 1e-13
        );
    }
}

/// 3. Asymmetric 4-orbital 3D two-terminal fixture at +V and -V (non-odd I),
///    full z-mirrored TOML fixture covariance, and independent 3D Poisson + basis
///    re-projection fixed-point verification directly from CLI output JSON.
#[test]
fn asymmetric_both_bias_signs_full_z_mirror_and_reprojection_through_toml() {
    let ws = Workspace::new("asym-zmirror");
    let grid = MixedPoissonGrid::new([Bohr(8.0), Bohr(8.0), Bohr(12.0)], [4, 4, 6]).unwrap();
    let centers = [
        [2.8, 3.0, 2.6],
        [4.9, 4.7, 4.8],
        [3.3, 5.1, 7.0],
        [4.8, 2.9, 9.4],
    ];
    let sigmas = [1.1, 1.1, 1.1, 1.1];
    let orig_orbs = build_explicit_lowdin_orbitals(grid, &centers, &sigmas);
    let mir_orbs: Vec<Array3<f64>> = orig_orbs.iter().map(reflect_array3_z).collect();

    let mut orig_ext = Array3::<f64>::zeros((4, 4, 6));
    orig_ext[[1, 2, 1]] = 0.25;
    orig_ext[[2, 1, 2]] = -0.05;
    let mir_ext = reflect_array3_z(&orig_ext);

    let orig_sys = asymmetric_4orb_system();
    let mir_sys = mirror_two_terminal_z(&orig_sys);

    write_json(
        &ws.0.join("orig_model.json"),
        &two_terminal_model_json(&orig_sys, Some(&orig_ext), Some(&orig_orbs)),
    );
    write_json(
        &ws.0.join("mir_model.json"),
        &two_terminal_model_json(&mir_sys, Some(&mir_ext), Some(&mir_orbs)),
    );

    let v_bias = 0.45_f64;
    let alpha = 0.35_f64;
    let eps_r = 1.5_f64;
    let orig_toml = format!(
        r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "out_orig"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "orig_model.json"
fermi_energy_ha = 0.0
bias_split = {alpha}
kt_left_ha = 0.025
spin_degeneracy = 2
eta_ha = 1e-10
cache = "off"

[negf_poisson_3d_model.grid]
dims = [4, 4, 6]
lengths_bohr = [8.0, 8.0, 12.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = {eps_r}

[negf_poisson_3d_model.basis]
kind = "orthonormal_orbitals"
construction = "explicit_from_model_file"

[[negf_poisson_3d_model.samples]]
name = "pos_v"
bias_ha = {v_bias}

[[negf_poisson_3d_model.samples]]
name = "neg_v"
bias_ha = -{v_bias}
"#
    );
    let mir_alpha = 1.0 - alpha;
    let mir_toml = format!(
        r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "out_mir"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "mir_model.json"
fermi_energy_ha = 0.0
bias_split = {mir_alpha}
kt_left_ha = 0.025
spin_degeneracy = 2
eta_ha = 1e-10
cache = "off"

[negf_poisson_3d_model.grid]
dims = [4, 4, 6]
lengths_bohr = [8.0, 8.0, 12.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = {eps_r}

[negf_poisson_3d_model.basis]
kind = "orthonormal_orbitals"
construction = "explicit_from_model_file"

[[negf_poisson_3d_model.samples]]
name = "mir_of_pos_v"
bias_ha = -{v_bias}
"#
    );

    fs::write(ws.0.join("orig.toml"), orig_toml).unwrap();
    fs::write(ws.0.join("mir.toml"), mir_toml).unwrap();

    assert_code(
        &ws.baandi().arg("orig.toml").output().unwrap(),
        0,
        "run orig asymmetric fixture",
    );
    assert_code(
        &ws.baandi().arg("mir.toml").output().unwrap(),
        0,
        "run z-mirrored fixture",
    );

    let pos = read_json(&ws.0.join("out_orig/samples/pos_v/sample_result.json"));
    let neg = read_json(&ws.0.join("out_orig/samples/neg_v/sample_result.json"));
    let mir = read_json(&ws.0.join("out_mir/samples/mir_of_pos_v/sample_result.json"));

    let i_pos = pos["current_au"].as_f64().unwrap();
    let i_neg = neg["current_au"].as_f64().unwrap();
    let i_mir = mir["current_au"].as_f64().unwrap();

    // 1. Both bias signs on asymmetric junction must be genuinely non-odd.
    assert!(
        i_pos > 1e-3 && i_neg < -1e-3,
        "I(+V)={i_pos}, I(-V)={i_neg}"
    );
    assert!(
        (i_pos + i_neg).abs() > 1e-3,
        "expected genuinely non-odd asymmetric I(V), got I(+V)={i_pos:.10e}, I(-V)={i_neg:.10e}, |sum|={:.3e}",
        (i_pos + i_neg).abs()
    );

    // 2. Full-junction z-mirror covariance assertions.
    let il_orig = pos["signed_terminal_window_left_au"].as_f64().unwrap();
    let ir_orig = pos["signed_terminal_window_right_au"].as_f64().unwrap();
    let il_mir = mir["signed_terminal_window_left_au"].as_f64().unwrap();
    let ir_mir = mir["signed_terminal_window_right_au"].as_f64().unwrap();
    let eta_leak = pos["signed_terminal_window_continuity_error_au"]
        .as_f64()
        .unwrap()
        .max(
            mir["signed_terminal_window_continuity_error_au"]
                .as_f64()
                .unwrap(),
        );
    let cov_tol = (1e-9_f64).max(10.0 * eta_leak);

    assert!(
        (il_mir - ir_orig).abs() <= cov_tol,
        "I_L^mir ({il_mir:.12e}) != I_R^orig ({ir_orig:.12e}), diff={:.3e}",
        (il_mir - ir_orig).abs()
    );
    assert!(
        (ir_mir - il_orig).abs() <= cov_tol,
        "I_R^mir ({ir_mir:.12e}) != I_L^orig ({il_orig:.12e}), diff={:.3e}",
        (ir_mir - il_orig).abs()
    );
    assert!(
        (i_mir + i_pos).abs() <= cov_tol,
        "I^mir ({i_mir:.12e}) != -I^orig ({:.12e}), diff={:.3e}",
        -i_pos,
        (i_mir + i_pos).abs()
    );

    let u_orig = json_to_array3(&pos["u_el_ha"]);
    let u_mir = json_to_array3(&mir["u_el_ha"]);
    let u_orig_reflected = reflect_array3_z(&u_orig);
    assert!(
        max_abs_array3_diff(&u_mir, &u_orig_reflected) <= 1e-10,
        "reflected U_el mismatch = {:.3e}",
        max_abs_array3_diff(&u_mir, &u_orig_reflected)
    );

    let rho_orig = json_to_mat(&pos["rho"]);
    let rho_mir = json_to_mat(&mir["rho"]);
    assert!(
        max_abs_mat_diff(&rho_mir, &rho_orig) <= 1e-10,
        "z-mirror rho mismatch = {:.3e}",
        max_abs_mat_diff(&rho_mir, &rho_orig)
    );

    // 3. Independent 3D Poisson + basis re-projection fixed-point check directly from CLI JSON.
    let basis_map = BasisGridMap::from_orthonormal_real_orbitals(grid, orig_orbs).unwrap();
    let rho_ref_orig = json_to_mat(&pos["reference_rho"]);
    let dh_cli = json_to_mat(&pos["projected_delta_h_ha"]);
    let delta_rho = &rho_orig - &rho_ref_orig;
    let delta_ne = basis_map
        .map_excess_electron_density(&delta_rho, 2)
        .unwrap();
    let net_charge = Array3::from_shape_fn(delta_ne.raw_dim(), |idx| orig_ext[idx] - delta_ne[idx]);
    let charge_grid = ChargeDensityGrid::from_net_charge_e_per_bohr3(net_charge).unwrap();
    let bc = DirichletZBoundary::uniform_electron_energies(
        ElectronPotentialEnergyHa(alpha * v_bias),
        ElectronPotentialEnergyHa(-(1.0 - alpha) * v_bias),
    )
    .unwrap();
    let psol = solve_mixed_poisson(grid, eps_r, &charge_grid, &bc).unwrap();
    let u_reproj = psol.electron_potential_energy_ha();
    let dh_reproj = basis_map.project_electron_potential(&u_reproj).unwrap();

    assert!(
        max_abs_array3_diff(&u_reproj, &u_orig) <= 1e-10,
        "independent Poisson U_el diff = {:.3e}",
        max_abs_array3_diff(&u_reproj, &u_orig)
    );
    assert!(
        max_abs_mat_diff(&dh_reproj, &dh_cli) <= 1e-10,
        "independent re-projected ||Delta H_reproj - Delta H*||_inf = {:.3e}",
        max_abs_mat_diff(&dh_reproj, &dh_cli)
    );
    assert!(pos["max_interior_bond_divergence_au"].as_f64().unwrap() <= 1e-8);
    assert!(pos["charge_deposition_error_e"].as_f64().unwrap() <= 1e-12);
    assert!(pos["gauss_flux_balance_error"].as_f64().unwrap() <= 1e-12);
}

/// 4. Independent Christen-Büttiker wide-band charging oracle through actual TOML dispatch
///    with unit-Poisson-derived `eps_r` (`U_eff = 0.20 Ha/e`).
#[test]
fn christen_buttiker_wide_band_oracle_through_toml() {
    let ws = Workspace::new("cb-oracle");
    let grid = MixedPoissonGrid::new([Bohr(6.0), Bohr(6.0), Bohr(8.0)], [4, 4, 5]).unwrap();
    let center = [3.0, 3.0, 4.0]; // Exact z = L_z / 2 symmetry -> v_ramp_proj == 0 at alpha = 0.5.
    let sigma = 1.0;
    let map = BasisGridMap::localized_gaussian_site_weights(grid, &[center], &[sigma]).unwrap();

    // Derive the exact fixture U_eff at eps_r = 1.0 directly from a unit 3D Poisson solve.
    let mut unit_rho = Mat::<C64>::zeros(1, 1);
    unit_rho[(0, 0)] = C64::new(1.0, 0.0);
    let unit_ne = map.map_excess_electron_density(&unit_rho, 1).unwrap();
    let grounded = DirichletZBoundary::uniform_potentials(
        ElectrostaticPotentialHaPerE(0.0),
        ElectrostaticPotentialHaPerE(0.0),
    )
    .unwrap();
    let vac_sol = solve_mixed_poisson(
        grid,
        1.0,
        &ChargeDensityGrid::from_electron_density_delta(&unit_ne).unwrap(),
        &grounded,
    )
    .unwrap();
    let u_eff_vac = map
        .project_electron_potential(&vac_sol.electron_potential_energy_ha())
        .unwrap()[(0, 0)]
        .re;
    let target_u_eff = 0.20_f64;
    let eps_r = u_eff_vac / target_u_eff;
    assert!(eps_r >= 1.0, "expected eps_r >= 1, got {eps_r}");

    // Independently verify U_eff == 0.20 Ha/e at the chosen eps_r.
    let check_sol = solve_mixed_poisson(
        grid,
        eps_r,
        &ChargeDensityGrid::from_electron_density_delta(&unit_ne).unwrap(),
        &grounded,
    )
    .unwrap();
    let u_eff_check = map
        .project_electron_potential(&check_sol.electron_potential_energy_ha())
        .unwrap()[(0, 0)]
        .re;
    assert!(
        (u_eff_check - target_u_eff).abs() <= 1e-13,
        "unit Poisson U_eff = {u_eff_check:.15e}"
    );

    let n_ref = 0.385_799_748_780_091_8_f64;
    let write_cb_model = |filename: &str, gamma_l: f64, gamma_r: f64| {
        let model = json!({
            "schema_version": 1,
            "model_tag": MODEL_TAG,
            "energy_unit": "Ha",
            "orthogonality": "orthonormal",
            "model_kind": "wide_band",
            "device": [[[0.03, 0.0]]],
            "gamma_left": [[[gamma_l, 0.0]]],
            "gamma_right": [[[gamma_r, 0.0]]],
            "reference_rho": [[[n_ref, 0.0]]],
        });
        write_json(&ws.0.join(filename), &model);
    };

    write_cb_model("cb_orig.json", 0.12, 0.04);
    write_cb_model("cb_swap.json", 0.04, 0.12);

    let orig_toml = format!(
        r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "out_cb_orig"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "cb_orig.json"
fermi_energy_ha = 0.0
bias_split = 0.5
kt_left_ha = 0.0
kt_right_ha = 0.0
spin_degeneracy = 1
eta_ha = 1e-11
cache = "off"

[negf_poisson_3d_model.grid]
dims = [4, 4, 5]
lengths_bohr = [6.0, 6.0, 8.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = {eps_r:.17}

[negf_poisson_3d_model.basis]
kind = "site_weights"
construction = "localized_gaussian_site_weights"
centers_bohr = [[3.0, 3.0, 4.0]]
sigmas_bohr = [1.0]

[negf_poisson_3d_model.solver]
reference_density = "explicit_from_model_file"
tol_scf_ha = 1e-12

[[negf_poisson_3d_model.samples]]
name = "v_pos"
bias_ha = 0.08

[[negf_poisson_3d_model.samples]]
name = "v_neg"
bias_ha = -0.08
"#
    );

    let swap_toml = format!(
        r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "out_cb_swap"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "cb_swap.json"
fermi_energy_ha = 0.0
bias_ha = -0.08
bias_split = 0.5
kt_left_ha = 0.0
kt_right_ha = 0.0
spin_degeneracy = 1
eta_ha = 1e-11
cache = "off"

[negf_poisson_3d_model.grid]
dims = [4, 4, 5]
lengths_bohr = [6.0, 6.0, 8.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = {eps_r:.17}

[negf_poisson_3d_model.basis]
kind = "site_weights"
construction = "localized_gaussian_site_weights"
centers_bohr = [[3.0, 3.0, 4.0]]
sigmas_bohr = [1.0]

[negf_poisson_3d_model.solver]
reference_density = "explicit_from_model_file"
tol_scf_ha = 1e-12
"#
    );

    fs::write(ws.0.join("cb_orig.toml"), orig_toml).unwrap();
    fs::write(ws.0.join("cb_swap.toml"), swap_toml).unwrap();

    assert_code(
        &ws.baandi().arg("cb_orig.toml").output().unwrap(),
        0,
        "Christen-Büttiker orig (+0.08, -0.08)",
    );
    assert_code(
        &ws.baandi().arg("cb_swap.toml").output().unwrap(),
        0,
        "Christen-Büttiker swapped (-0.08)",
    );

    let r_pos = read_json(&ws.0.join("out_cb_orig/samples/v_pos/sample_result.json"));
    let r_neg = read_json(&ws.0.join("out_cb_orig/samples/v_neg/sample_result.json"));
    let r_swap = read_json(&ws.0.join("out_cb_swap/samples/default/sample_result.json"));

    let i_pos = r_pos["current_au"].as_f64().unwrap();
    let i_neg = r_neg["current_au"].as_f64().unwrap();
    let i_swap = r_swap["current_au"].as_f64().unwrap();

    let ref_pos = 0.007_488_019_778_216_f64;
    let ref_neg = -0.008_334_612_478_072_f64;
    let ref_swap = -0.007_488_019_778_216_f64;

    assert!(
        (i_pos - ref_pos).abs() <= 1e-10,
        "I(+0.08) = {i_pos:.15} vs oracle {ref_pos:.15}"
    );
    assert!(
        (i_neg - ref_neg).abs() <= 1e-10,
        "I(-0.08) = {i_neg:.15} vs oracle {ref_neg:.15}"
    );
    assert!(
        (i_swap - ref_swap).abs() <= 1e-10,
        "I_swap(-0.08) = {i_swap:.15} vs oracle {ref_swap:.15}"
    );
    assert!(
        (i_pos + i_neg).abs() > 8e-4,
        "Christen-Büttiker asymmetric charging must be non-odd"
    );
}

/// 5. Multi-bias named samples share `rho_ref` in memory, reuse verified disk cache
///    across invocations, fail closed (exit 5) on tampered payload or producer identity,
///    and assign distinct `rho_ref_id` when `eta_ha` changes.
#[test]
fn named_samples_in_run_reuse_and_disk_cache_producer_identity() {
    let ws = Workspace::new("cache-reuse");
    let sys = asymmetric_4orb_system();
    write_json(
        &ws.0.join("model.json"),
        &two_terminal_model_json(&sys, None, None),
    );

    let toml_reuse = r#"
[task]
type = "negf-poisson-3d-model"

[output]
directory = "out_run1"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "model.json"
fermi_energy_ha = 0.0
bias_split = 0.5
kt_left_ha = 0.025
spin_degeneracy = 2
eta_ha = 1e-9
cache = "reuse"
cache_dir = "rho_cache"

[negf_poisson_3d_model.grid]
dims = [4, 4, 6]
lengths_bohr = [8.0, 8.0, 12.0]

[negf_poisson_3d_model.poisson]
relative_permittivity = 2.0

[negf_poisson_3d_model.basis]
kind = "orthonormal_orbitals"
construction = "lowdin_gaussian_orbitals"
centers_bohr = [
  [3.0, 3.2, 2.8],
  [4.8, 4.6, 5.0],
  [3.4, 4.9, 7.2],
  [4.7, 3.1, 9.2],
]
sigmas_bohr = [1.1, 1.1, 1.1, 1.1]

[[negf_poisson_3d_model.samples]]
name = "b_pos"
bias_ha = 0.20

[[negf_poisson_3d_model.samples]]
name = "b_neg"
bias_ha = -0.20
"#;
    fs::write(ws.0.join("reuse.toml"), toml_reuse).unwrap();

    // Run 1: in-run sharing computes rho_ref once and reuses it in memory for the 2nd sample.
    let run1 = ws.baandi().arg("reuse.toml").output().unwrap();
    assert_code(&run1, 0, "first reuse run");
    let res1 = read_json(&ws.0.join("out_run1/results.json"));
    assert_eq!(res1["rho_ref_computations"], 1);
    assert_eq!(res1["rho_ref_in_memory_reuses"], 1);
    assert_eq!(res1["rho_ref_disk_cache_hits"], 0);
    let rho_ref_id = res1["unique_rho_ref_ids"][0].as_str().unwrap().to_owned();
    assert!(rho_ref_id.starts_with("rhoref_"));

    if res1["persistent_cache_disabled_reason"].is_null() {
        // Pure-Rust verified build: disk cache must hit on second invocation.
        let run2 = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                "reuse.toml",
                "--output-dir",
                "out_run2",
            ])
            .output()
            .unwrap();
        assert_code(&run2, 0, "second invocation disk cache hit");
        let res2 = read_json(&ws.0.join("out_run2/results.json"));
        assert_eq!(res2["rho_ref_computations"], 0);
        assert_eq!(res2["rho_ref_disk_cache_hits"], 1);
        assert_eq!(res2["rho_ref_in_memory_reuses"], 1);

        let entry_dir = ws.0.join("rho_cache").join(&rho_ref_id);
        let bin_path = entry_dir.join("rho_ref.bin");
        let state_path = entry_dir.join("rho_ref_state.json");
        let orig_bin = fs::read(&bin_path).unwrap();
        let orig_state = fs::read(&state_path).unwrap();

        // Tampered payload fails closed (exit 5).
        let mut bad_bin = orig_bin.clone();
        bad_bin[0] ^= 0xff;
        fs::write(&bin_path, &bad_bin).unwrap();
        let out_bad_bin = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                "reuse.toml",
                "--output-dir",
                "out_bad_bin",
            ])
            .output()
            .unwrap();
        assert_code(&out_bad_bin, 5, "tampered rho_ref.bin");
        fs::write(&bin_path, &orig_bin).unwrap();

        // Tampered producer_fingerprint_sha256 fails closed (exit 5).
        let mut bad_fp: Value = serde_json::from_slice(&orig_state).unwrap();
        bad_fp["producer_fingerprint_sha256"] = json!("0".repeat(64));
        fs::write(&state_path, serde_json::to_vec_pretty(&bad_fp).unwrap()).unwrap();
        let out_bad_fp = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                "reuse.toml",
                "--output-dir",
                "out_bad_fp",
            ])
            .output()
            .unwrap();
        assert_code(&out_bad_fp, 5, "tampered producer_fingerprint_sha256");

        // Mismatched executable_sha256 with recomputed producer_fingerprint_sha256 fails closed (exit 5).
        let mut bad_prod: Value = serde_json::from_slice(&orig_state).unwrap();
        let mut prod: ProducerIdentity =
            serde_json::from_value(bad_prod["producer"].clone()).unwrap();
        prod.executable_sha256 = "f".repeat(64);
        bad_prod["producer"] = serde_json::to_value(&prod).unwrap();
        bad_prod["producer_fingerprint_sha256"] = json!(prod.fingerprint_sha256().unwrap());
        fs::write(&state_path, serde_json::to_vec_pretty(&bad_prod).unwrap()).unwrap();
        let out_bad_prod = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                "reuse.toml",
                "--output-dir",
                "out_bad_prod",
            ])
            .output()
            .unwrap();
        assert_code(&out_bad_prod, 5, "mismatched producer executable_sha256");

        // Restore valid state -> cache hit succeeds again.
        fs::write(&state_path, &orig_state).unwrap();
        let out_ok = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                "reuse.toml",
                "--output-dir",
                "out_restored",
            ])
            .output()
            .unwrap();
        assert_code(&out_ok, 0, "restored valid cache");
    } else {
        // Under unverified external runtime (MKL/MPI), pre-existing entry must fail closed (exit 5).
        fs::create_dir_all(ws.0.join("rho_cache").join(&rho_ref_id)).unwrap();
        let out_pre = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                "reuse.toml",
                "--output-dir",
                "out_preexisting",
            ])
            .output()
            .unwrap();
        assert_code(
            &out_pre,
            5,
            "pre-existing cache entry under unverified dynamic runtime",
        );
    }

    // Distinct eta_ha must yield a distinct rho_ref_id.
    let toml_diff_eta = format!(
        "{toml_reuse}\n[[negf_poisson_3d_model.samples]]\nname = \"b_eta_alt\"\nbias_ha = 0.20\neta_ha = 1e-8\n"
    );
    fs::write(ws.0.join("diff_eta.toml"), toml_diff_eta).unwrap();
    let plan_eta = ws
        .baandi()
        .args([
            "negf-poisson-3d-model",
            "diff_eta.toml",
            "--plan-only",
            "--json",
        ])
        .output()
        .unwrap();
    assert_code(&plan_eta, 0, "plan with distinct eta_ha");
    let pj: Value = serde_json::from_slice(&plan_eta.stdout).unwrap();
    let unique = pj["unique_rho_ref_ids"].as_array().unwrap();
    assert_eq!(
        unique.len(),
        2,
        "changed eta_ha must yield distinct rho_ref_id"
    );
    assert_ne!(
        pj["samples"][0]["rho_ref_id"],
        pj["samples"][2]["rho_ref_id"]
    );
}

/// 6. Fail-closed rejection of all forbidden DFT/workflow/[negf] tables,
///    non-orthogonal keys, non-Hartree units, wrong model_tag, task.resume = true,
///    and SCF non-convergence (exit 3).
#[test]
fn fail_closed_rejects_dft_nonorthogonal_and_unsupported_inputs() {
    let ws = Workspace::new("fail-closed");
    let sys = asymmetric_4orb_system();
    write_json(
        &ws.0.join("model.json"),
        &two_terminal_model_json(&sys, None, None),
    );

    let base_toml = r#"
[task]
type = "negf-poisson-3d-model"

[negf_poisson_3d_model]
model_tag = "tight_binding_poisson_negf_3d_model"
units = "Ha"
orthogonality = "orthonormal"
model_file = "model.json"
fermi_energy_ha = 0.0
bias_ha = 0.20
kt_left_ha = 0.025

[negf_poisson_3d_model.grid]
dims = [4, 4, 6]
lengths_bohr = [8.0, 8.0, 12.0]

[negf_poisson_3d_model.basis]
kind = "orthonormal_orbitals"
construction = "lowdin_gaussian_orbitals"
centers_bohr = [
  [3.0, 3.2, 2.8],
  [4.8, 4.6, 5.0],
  [3.4, 4.9, 7.2],
  [4.7, 3.1, 9.2],
]
sigmas_bohr = [1.1, 1.1, 1.1, 1.1]
"#;

    // Forbidden DFT, workflow, and [negf] top-level tables.
    for (idx, table_snippet) in [
        "[structure]\nname = \"Si\"\n",
        "[pseudopotentials]\nSi = \"Si.upf\"\n",
        "[kpoints]\ngrid = [2, 2, 2]\n",
        "[scf]\nmax_iterations = 20\n",
        "[xc]\nfunctional = \"pbe\"\n",
        "[spin]\nmode = \"collinear\"\n",
        "[hubbard]\nmode = \"atomic\"\n",
        "[mixed_basis]\nenabled = true\n",
        "[workflow]\nstages = []\n",
        "[negf]\nmode = \"bulk\"\n",
        "[system]\nname = \"bad\"\n",
        "[performance]\nxc_negative = \"screen\"\n",
        "[profile]\ntimings = true\n",
    ]
    .iter()
    .enumerate()
    {
        let path = ws.0.join(format!("forbid_{idx}.toml"));
        fs::write(&path, format!("{base_toml}\n{table_snippet}")).unwrap();
        let out = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                path.to_str().unwrap(),
                "--plan-only",
            ])
            .output()
            .unwrap();
        assert_code(&out, 1, table_snippet);
        let val = ws
            .baandi()
            .args(["validate", path.to_str().unwrap(), "--json"])
            .output()
            .unwrap();
        assert_code(&val, 1, &format!("validate {table_snippet}"));
        let vj: Value = serde_json::from_slice(&val.stdout).unwrap();
        assert_eq!(vj["valid"], false);
    }

    // Forbidden non-orthogonal keys in TOML.
    for (name, extra) in [
        ("overlap_matrix", "overlap_matrix = [[1.0]]\n"),
        ("non_orthogonal", "non_orthogonal = true\n"),
    ] {
        let path = ws.0.join(format!("nonortho_{name}.toml"));
        let content = base_toml.replace(
            "kt_left_ha = 0.025\n",
            &format!("kt_left_ha = 0.025\n{extra}"),
        );
        fs::write(&path, content).unwrap();
        let out = ws
            .baandi()
            .args([
                "negf-poisson-3d-model",
                path.to_str().unwrap(),
                "--plan-only",
            ])
            .output()
            .unwrap();
        assert_code(&out, 1, name);
    }

    // Forbidden non-orthogonal key in model_file JSON.
    let mut bad_json = two_terminal_model_json(&sys, None, None);
    bad_json["overlap_matrix"] = json!([[[1.0, 0.0]]]);
    write_json(&ws.0.join("bad_overlap_model.json"), &bad_json);
    let p_ov = ws.0.join("bad_overlap.toml");
    fs::write(
        &p_ov,
        base_toml.replace("model.json", "bad_overlap_model.json"),
    )
    .unwrap();
    assert_code(
        &ws.baandi()
            .args([
                "negf-poisson-3d-model",
                p_ov.to_str().unwrap(),
                "--plan-only",
            ])
            .output()
            .unwrap(),
        1,
        "model_file overlap_matrix",
    );

    // Non-Hartree units ("eV"), wrong model_tag, non-orthonormal orthogonality, task.resume = true.
    for (label, content) in [
        (
            "ev_units",
            base_toml.replace("units = \"Ha\"", "units = \"eV\""),
        ),
        (
            "wrong_model_tag",
            base_toml.replace(
                "tight_binding_poisson_negf_3d_model",
                "full_3d_dft_negf_fake",
            ),
        ),
        (
            "bad_orthogonality",
            base_toml.replace(
                "orthogonality = \"orthonormal\"",
                "orthogonality = \"non_orthogonal\"",
            ),
        ),
        (
            "task_resume",
            base_toml.replace(
                "type = \"negf-poisson-3d-model\"",
                "type = \"negf-poisson-3d-model\"\nresume = true",
            ),
        ),
        (
            "task_checkpoint_dir",
            base_toml.replace(
                "type = \"negf-poisson-3d-model\"",
                "type = \"negf-poisson-3d-model\"\ncheckpoint_dir = \"ck\"",
            ),
        ),
    ] {
        let p = ws.0.join(format!("{label}.toml"));
        fs::write(&p, content).unwrap();
        assert_code(
            &ws.baandi()
                .args(["negf-poisson-3d-model", p.to_str().unwrap(), "--plan-only"])
                .output()
                .unwrap(),
            1,
            label,
        );
    }

    // SCF non-convergence (`max_iterations = 1`, ultra-tight tol) -> exit 3.
    let nonconv_toml = format!(
        "{base_toml}\n[output]\ndirectory = \"out_nonconv\"\n[negf_poisson_3d_model.solver]\nmax_iterations = 1\ntol_scf_ha = 1e-15\n"
    );
    let p_nc = ws.0.join("nonconv.toml");
    fs::write(&p_nc, nonconv_toml).unwrap();
    let out_nc = ws
        .baandi()
        .args(["negf-poisson-3d-model", p_nc.to_str().unwrap()])
        .output()
        .unwrap();
    assert_code(&out_nc, 3, "max_iterations = 1 SCF non-convergence");
}
