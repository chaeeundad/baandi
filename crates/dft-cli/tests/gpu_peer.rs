//! Independent VDD & H200 hardware acceptance tests for BAANDI GPU P1
//! (FP64 norm-conserving PBE complex SCF).
//!
//! - Non-ignored tests are safe on non-GPU CI hosts (CPU-only and driverless
//!   CUDA builds): they verify fail-closed negative controls, zero artifacts on
//!   rejection, P1 allowlist enforcement, portable manifest integrity, and the
//!   `scripts/gpu_peer.py` anti-fraud self-test suite.
//! - `#[ignore]` tests target an NVIDIA H200 host (`--features cuda --release
//!   -- --ignored --test-threads=1`) and execute paired CPU vs GPU acceptance
//!   across synthetic edge cases and PseudoDojo NC-SR v0.4 PBE Cases 1–4.

#[allow(dead_code)]
mod common;

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "baandi-gpu-peer-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn baandi_bin() -> &'static str {
    env!("CARGO_BIN_EXE_baandi")
}

/// Build a synthetic NC PBE UPF with smooth local potential, optional multi-projector
/// nonlocal channels (including off-diagonal D_ij), atomic density, and one s-wave
/// pseudo-wavefunction so atomic start works cleanly without external UPF files.
fn synthetic_pbe_upf(element: &str, z_val: f64, rc: f64, nonlocal: bool) -> String {
    let mut xml = common::gaussian_with(z_val, rc, nonlocal, 161)
        .replace("element=\"Xx\"", &format!("element=\"{element}\""))
        .replace("functional=\"SLA PZ\"", "functional=\"PBE\"");
    let parsed = dft_upf::parse_upf(&xml).expect("parse synthetic base UPF");
    let fmt_arr = |f: &dyn Fn(f64) -> f64| -> String {
        parsed
            .mesh()
            .r()
            .iter()
            .map(|&r| format!("{:.17e}", f(r)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let norm = 4.0 * z_val / (std::f64::consts::PI.sqrt() * rc.powi(3));
    let start = xml.find("<PP_RHOATOM>").unwrap() + "<PP_RHOATOM>".len();
    let end = xml.find("</PP_RHOATOM>").unwrap();
    xml.replace_range(
        start..end,
        &fmt_arr(&|r| norm * r * r * (-(r / rc).powi(2)).exp()),
    );
    xml = xml
        .replace("number_of_wfc=\"0\"", "number_of_wfc=\"1\"")
        .replace(
            "</UPF>",
            &format!(
                "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"{z_val}\">{}</PP_CHI.1></PP_PSWFC></UPF>",
                fmt_arr(&|r| r * (-0.5 * r * r).exp())
            ),
        );
    xml
}

fn minimal_pbe_complex_toml(upf_name: &str, extra: &str) -> String {
    format!(
        r#"[system]
name = "gpu-peer synthetic"
lattice_unit = "bohr"
lattice_vectors = [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]
[[system.atoms]]
species = "He"
fractional = [0.13, 0.21, 0.32]

[pseudopotentials]
He = "{upf_name}"

[basis]
ecutwfc_ry = 6.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "pbe"

[scf]
gamma_real = "off"
nbands = 4
threads = 1
seed = 2026
verify = "fixed_point"
standard_threshold_ha = 1e-10

[symmetry]
mode = "off"
{extra}
"#
    )
}

fn run_cli(dir: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(baandi_bin());
    cmd.current_dir(dir)
        .env("BAANDI_REFERENCE_STRICT", "off")
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "1")
        .env_remove("BAANDI_BACKEND")
        .env_remove("BAANDI_GPU_DEVICE")
        .args(args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn baandi")
}

fn assert_rejected_no_artifacts(out: &Output, out_dir: &Path, context: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success(),
        "{context}: expected nonzero exit, got success.\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        !out_dir.join("results.json").exists(),
        "{context}: rejected run must not produce results.json"
    );
    assert!(
        !out_dir.join("density.bin").exists(),
        "{context}: rejected run must not produce density.bin"
    );
}

fn invoke_gpu_peer_compare(
    cpu_dir: &Path,
    gpu_dir: &Path,
    mode: &str,
    oracle_dir: Option<&Path>,
    manifest: Option<&Path>,
) {
    let script = repo_root().join("scripts/gpu_peer.py");
    let mut cmd = Command::new("python3");
    cmd.args(["-I", script.to_str().unwrap(), "compare"])
        .args(["--cpu-dir", cpu_dir.to_str().unwrap()])
        .args(["--gpu-dir", gpu_dir.to_str().unwrap()])
        .args(["--mode", mode]);
    if let Some(o) = oracle_dir {
        cmd.args(["--oracle-dir", o.to_str().unwrap()]);
    }
    if let Some(m) = manifest {
        cmd.args(["--manifest", m.to_str().unwrap()]);
    }
    let out = cmd.output().expect("spawn python3 scripts/gpu_peer.py");
    assert!(
        out.status.success(),
        "scripts/gpu_peer.py compare failed (exit={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

// ============================================================================
// Always-run (non-GPU CI safe!) negative & integrity tests
// ============================================================================

#[test]
fn rejects_cuda_backend_when_unavailable_or_hidden() {
    let tmp = TempDir::new("reject-cuda");
    fs::write(
        tmp.path().join("he.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();
    let toml = minimal_pbe_complex_toml(
        "he.upf",
        "\n[performance]\nbackend = \"cuda\"\ngpu_device = 0\n",
    );
    fs::write(tmp.path().join("in.toml"), toml).unwrap();

    let out_dir = tmp.path().join("out");
    let out = run_cli(
        tmp.path(),
        &["run", "in.toml", "--output-dir", out_dir.to_str().unwrap()],
        &[("CUDA_VISIBLE_DEVICES", "")],
    );
    assert_rejected_no_artifacts(&out, &out_dir, "cuda backend with hidden/absent GPU");
}

#[test]
fn rejects_unknown_backend_without_cpu_fallback() {
    let tmp = TempDir::new("reject-unknown");
    fs::write(
        tmp.path().join("he.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();

    for bad in ["rocm", "metal", "unknown_gpu", "CUDA"] {
        let toml =
            minimal_pbe_complex_toml("he.upf", &format!("\n[performance]\nbackend = \"{bad}\"\n"));
        let in_path = tmp.path().join(format!("in_{bad}.toml"));
        let out_dir = tmp.path().join(format!("out_{bad}"));
        fs::write(&in_path, toml).unwrap();
        let out = run_cli(
            tmp.path(),
            &[
                "run",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ],
            &[("CUDA_VISIBLE_DEVICES", "")],
        );
        assert_rejected_no_artifacts(&out, &out_dir, &format!("unknown backend={bad}"));
    }

    // Env override must also fail closed rather than silently falling back to cpu.
    let clean = minimal_pbe_complex_toml("he.upf", "");
    fs::write(tmp.path().join("clean.toml"), clean).unwrap();
    let out_dir = tmp.path().join("out_env_bad");
    let out = run_cli(
        tmp.path(),
        &[
            "run",
            "clean.toml",
            "--output-dir",
            out_dir.to_str().unwrap(),
        ],
        &[
            ("BAANDI_BACKEND", "not_a_backend"),
            ("CUDA_VISIBLE_DEVICES", ""),
        ],
    );
    assert_rejected_no_artifacts(&out, &out_dir, "invalid BAANDI_BACKEND env");
}

#[test]
fn rejects_gpu_device_on_cpu_backend() {
    let tmp = TempDir::new("reject-gpu-dev-cpu");
    fs::write(
        tmp.path().join("he.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();

    for (label, perf) in [
        (
            "explicit_cpu",
            "\n[performance]\nbackend = \"cpu\"\ngpu_device = 0\n",
        ),
        ("implicit_cpu", "\n[performance]\ngpu_device = 0\n"),
    ] {
        let toml = minimal_pbe_complex_toml("he.upf", perf);
        let in_path = tmp.path().join(format!("{label}.toml"));
        let out_dir = tmp.path().join(format!("out_{label}"));
        fs::write(&in_path, toml).unwrap();
        let out = run_cli(
            tmp.path(),
            &[
                "run",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ],
            &[("CUDA_VISIBLE_DEVICES", "")],
        );
        assert_rejected_no_artifacts(&out, &out_dir, label);
    }
}

#[test]
fn rejects_cuda_unsupported_p1_allowlist_combinations() {
    let tmp = TempDir::new("reject-allowlist");
    fs::write(
        tmp.path().join("he.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();

    let base = minimal_pbe_complex_toml(
        "he.upf",
        "\n[performance]\nbackend = \"cuda\"\ngpu_device = 0\n",
    );

    type AllowlistCase = (
        &'static str,
        String,
        &'static [(&'static str, &'static str)],
    );
    let cases: Vec<AllowlistCase> = vec![
        (
            "gamma_real_on",
            base.replace("gamma_real = \"off\"", "gamma_real = \"on\""),
            &[],
        ),
        (
            "symmetry_auto",
            base.replace("mode = \"off\"", "mode = \"auto\""),
            &[],
        ),
        (
            "strict_oracle",
            base.replace("standard_threshold_ha = 1e-10", "")
                .replace("verify = \"fixed_point\"", ""),
            &[("BAANDI_REFERENCE_STRICT", "on")],
        ),
        (
            "lda_functional",
            base.replace("functional = \"pbe\"", "functional = \"lda-pz\""),
            &[],
        ),
        (
            "verify_off",
            base.replace("verify = \"fixed_point\"", "verify = \"off\""),
            &[],
        ),
        (
            "forces_enabled",
            format!("{base}\n[output]\nforces = true\n"),
            &[],
        ),
        (
            "stress_enabled",
            format!("{base}\n[output]\nstress = true\n"),
            &[],
        ),
        (
            "spin_polarized",
            format!("{base}\n[spin]\npolarized = true\n"),
            &[],
        ),
    ];

    for (name, toml, extra_env) in cases {
        let in_path = tmp.path().join(format!("{name}.toml"));
        let out_dir = tmp.path().join(format!("out_{name}"));
        fs::write(&in_path, toml).unwrap();
        let mut envs = vec![("CUDA_VISIBLE_DEVICES", "")];
        envs.extend_from_slice(extra_env);
        let out = run_cli(
            tmp.path(),
            &[
                "run",
                in_path.to_str().unwrap(),
                "--output-dir",
                out_dir.to_str().unwrap(),
            ],
            &envs,
        );
        assert_rejected_no_artifacts(&out, &out_dir, name);
    }
}

#[test]
fn cpu_synthetic_pbe_complex_succeeds_driverless_and_manifest_valid() {
    let tmp = TempDir::new("cpu-driverless");
    fs::write(
        tmp.path().join("he.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();
    let toml = minimal_pbe_complex_toml("he.upf", "");
    fs::write(tmp.path().join("in.toml"), toml).unwrap();

    let out_dir = tmp.path().join("out_cpu");
    let out = run_cli(
        tmp.path(),
        &["run", "in.toml", "--output-dir", out_dir.to_str().unwrap()],
        &[("CUDA_VISIBLE_DEVICES", "")],
    );
    assert!(
        out.status.success(),
        "driverless CPU run failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&fs::read(out_dir.join("results.json")).unwrap())
        .expect("parse results.json");
    assert_eq!(doc["run"]["completed"], true);
    assert_eq!(doc["convergence"]["converged"], true);
    assert_eq!(doc["verified"], true);
    assert_eq!(doc["gamma_real_used"], false);
    assert!(
        doc["execution"].get("gpu").is_none(),
        "CPU run must not emit execution.gpu"
    );

    // Verify portable P1 manifest and templates exist and are valid.
    let p1_dir = repo_root().join("tests/reference/gpu/p1");
    let manifest: Value = serde_json::from_slice(&fs::read(p1_dir.join("manifest.json")).unwrap())
        .expect("parse P1 manifest.json");
    let cases = manifest["cases"]
        .as_object()
        .expect("manifest cases object");
    assert!(cases.len() >= 5, "expected >= 5 frozen P1 cases");
    for (name, entry) in cases {
        let tpl = entry["template_toml"].as_str().expect("template_toml");
        assert!(
            p1_dir.join(tpl).is_file(),
            "missing template TOML for {name}: {tpl}"
        );
    }
}

#[test]
fn gpu_peer_python_comparator_selftest_passes() {
    let script = repo_root().join("scripts/gpu_peer.py");
    assert!(script.is_file(), "scripts/gpu_peer.py missing");
    let out = Command::new("python3")
        .args(["-I", script.to_str().unwrap(), "self-test"])
        .output()
        .expect("spawn python3 scripts/gpu_peer.py self-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("0 failed"),
        "gpu_peer.py self-test failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
}

type SignedMode5x7x9Fixture = (Vec<f64>, Vec<u32>, [(f64, f64); 4], [(f64, f64); 4]);

/// Helper for the 5x7x9 signed-mode local-potential fixture:
/// - `q = (1, -1, 2)`, `g = (-1, 2, -1)`
/// - `V(r) = 0.23 + 0.7 * cos(2*pi*q.r) - 0.4 * sin(2*pi*q.r)` Ha
/// - Sole PW coefficient `0.6 + 0.8i` at `g`
/// - Deliberately unsorted gather Millers `[g - q, (2, -2, 0), g + q, g]`
///   `= [(-2, 3, -3), (2, -2, 0), (0, 1, 1), (-1, 2, -1)]`
///
/// Returns `(v_r, g_to_fft_linear, direct_discrete_sum_re_im, expected_analytic_re_im)`.
fn signed_mode_5x7x9_fixture() -> SignedMode5x7x9Fixture {
    let (nx, ny, nz) = (5_usize, 7_usize, 9_usize);
    let n_grid = nx * ny * nz;
    let q = [1_i32, -1, 2];
    let g = [-1_i32, 2, -1];
    let a = (0.6_f64, 0.8_f64);
    let gather_millers = [[-2_i32, 3, -3], [2, -2, 0], [0, 1, 1], [-1, 2, -1]];
    let two_pi = 2.0 * std::f64::consts::PI;

    let wrap = |m: i32, dim: usize| -> usize { m.rem_euclid(dim as i32) as usize };
    let g_to_fft: Vec<u32> = gather_millers
        .iter()
        .map(|&[mx, my, mz]| {
            let ix = wrap(mx, nx);
            let iy = wrap(my, ny);
            let iz = wrap(mz, nz);
            ((ix * ny + iy) * nz + iz) as u32
        })
        .collect();

    let mut v_r = Vec::with_capacity(n_grid);
    let mut direct = [(0.0_f64, 0.0_f64); 4];
    for ix in 0..nx {
        let rx = ix as f64 / nx as f64;
        for iy in 0..ny {
            let ry = iy as f64 / ny as f64;
            for iz in 0..nz {
                let rz = iz as f64 / nz as f64;
                let qr = two_pi * (q[0] as f64 * rx + q[1] as f64 * ry + q[2] as f64 * rz);
                let v = 0.23 + 0.7 * qr.cos() - 0.4 * qr.sin();
                v_r.push(v);

                // u(r) = a * exp(+2*pi*i * g.r)
                let gr = two_pi * (g[0] as f64 * rx + g[1] as f64 * ry + g[2] as f64 * rz);
                let (sg, cg) = gr.sin_cos();
                let u_re = a.0 * cg - a.1 * sg;
                let u_im = a.0 * sg + a.1 * cg;
                let vu_re = v * u_re;
                let vu_im = v * u_im;

                // Forward DFT at each gather Miller: (1/N) * sum_r V(r)*u(r)*exp(-2*pi*i * G.r)
                for (slot, &[mx, my, mz]) in direct.iter_mut().zip(&gather_millers) {
                    let mr = two_pi * (mx as f64 * rx + my as f64 * ry + mz as f64 * rz);
                    let (sm, cm) = mr.sin_cos();
                    // exp(-i*mr) = cm - i*sm
                    slot.0 += vu_re * cm + vu_im * sm;
                    slot.1 += vu_im * cm - vu_re * sm;
                }
            }
        }
    }
    let inv_n = 1.0 / (n_grid as f64);
    for slot in &mut direct {
        slot.0 *= inv_n;
        slot.1 *= inv_n;
    }

    let analytic = [
        (0.37, 0.16),   // g - q
        (0.0, 0.0),     // (2, -2, 0)
        (0.05, 0.40),   // g + q
        (0.138, 0.184), // g
    ];
    (v_r, g_to_fft, direct, analytic)
}

#[test]
fn signed_mode_local_potential_discrete_sum_oracle() {
    let (_, g_to_fft, direct, analytic) = signed_mode_5x7x9_fixture();
    // Confirm the gather map is deliberately unsorted and injective.
    assert!(!g_to_fft.windows(2).all(|w| w[0] < w[1]));
    for (idx, (&(dr, di), &(er, ei))) in direct.iter().zip(&analytic).enumerate() {
        let err = (dr - er).hypot(di - ei);
        assert!(
            err <= 1e-13,
            "row {idx}: discrete sum ({dr:.15}, {di:.15}) != analytic ({er}, {ei}), err={err:.3e}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "H200 CUDA hardware test; run with --features cuda --release -- --ignored --test-threads=1"]
fn h200_signed_mode_local_potential_unsorted_gather_and_resident_shift() {
    use dft_numerics::cuda_backend::Session;
    use dft_numerics::linalg::ComplexMatrix;

    let dims = [5_usize, 7, 9];
    let n_grid = dims[0] * dims[1] * dims[2];
    let (v_r, g_to_fft, direct, analytic) = signed_mode_5x7x9_fixture();

    let mut x_host = ComplexMatrix::zeros(4, 1).expect("alloc host x");
    x_host[(3, 0)].re = 0.6;
    x_host[(3, 0)].im = 0.8;

    let mut session = Session::new(0, None).expect("open H200 CUDA session");
    let mut d_v = session.upload_f64(&v_r).expect("upload V(r)");
    let d_map = session.upload_u32(&g_to_fft).expect("upload unsorted map");
    let d_kin = session.upload_f64(&[0.0; 4]).expect("upload zero kinetic");
    let d_x = session.upload_matrix(&x_host, 1).expect("upload x");
    let mut d_out = session.alloc_matrix(4, 1, 1).expect("alloc out");
    let mut d_box = session.alloc_c64(n_grid).expect("alloc FFT box");

    // Apply #1: local-only operator (kinetic = 0, no nonlocal) on 5x7x9 grid.
    let inv_n = 1.0 / (n_grid as f64);
    session
        .scatter_pw_to_fft_batch(d_x.view(), &d_map, &mut d_box, n_grid)
        .expect("scatter #1");
    session
        .fft_3d_z2z_backward(dims, 1, &mut d_box)
        .expect("ifft #1");
    session
        .mul_real_potential_batch(&mut d_box, 1, &d_v)
        .expect("mul V #1");
    session
        .fft_3d_z2z_forward(dims, 1, &mut d_box)
        .expect("fft #1");
    session
        .gather_fft_scale_add_kinetic_batch(
            &d_box,
            &d_map,
            n_grid,
            inv_n,
            &d_kin,
            d_x.view(),
            d_out.view_mut(),
        )
        .expect("gather #1");
    let hx1 = session.download_matrix(&d_out).expect("download hx1");

    for idx in 0..4 {
        let got = hx1[(idx, 0)];
        let (dr, di) = direct[idx];
        let (er, ei) = analytic[idx];
        let err_direct = (got.re - dr).hypot(got.im - di);
        let err_analytic = (got.re - er).hypot(got.im - ei);
        assert!(
            err_direct <= 1e-12 && err_analytic <= 1e-12,
            "row {idx}: GPU ({:.15}, {:.15}) vs direct ({dr:.15}, {di:.15}) / analytic ({er}, {ei})",
            got.re,
            got.im
        );
    }

    // Resident constant-shift check: shift V(r) -> V(r) + c in place with ZERO new allocations.
    let allocs_before = session.budget().allocation_count;
    let c_shift = 0.375_f64;
    let v_shifted: Vec<f64> = v_r.iter().map(|&v| v + c_shift).collect();
    session
        .write_f64(&mut d_v, &v_shifted)
        .expect("in-place resident V update");

    session
        .scatter_pw_to_fft_batch(d_x.view(), &d_map, &mut d_box, n_grid)
        .expect("scatter #2");
    session
        .fft_3d_z2z_backward(dims, 1, &mut d_box)
        .expect("ifft #2");
    session
        .mul_real_potential_batch(&mut d_box, 1, &d_v)
        .expect("mul V #2");
    session
        .fft_3d_z2z_forward(dims, 1, &mut d_box)
        .expect("fft #2");
    session
        .gather_fft_scale_add_kinetic_batch(
            &d_box,
            &d_map,
            n_grid,
            inv_n,
            &d_kin,
            d_x.view(),
            d_out.view_mut(),
        )
        .expect("gather #2");
    let hx2 = session.download_matrix(&d_out).expect("download hx2");

    let allocs_after = session.budget().allocation_count;
    assert_eq!(
        allocs_after, allocs_before,
        "resident potential shift + reapply must not allocate new device buffers (before={allocs_before}, after={allocs_after})"
    );

    for idx in 0..4 {
        let delta_re = hx2[(idx, 0)].re - hx1[(idx, 0)].re;
        let delta_im = hx2[(idx, 0)].im - hx1[(idx, 0)].im;
        let exp_re = c_shift * x_host[(idx, 0)].re;
        let exp_im = c_shift * x_host[(idx, 0)].im;
        let err = (delta_re - exp_re).hypot(delta_im - exp_im);
        assert!(
            err <= 1e-12,
            "row {idx}: shift delta ({delta_re:.15}, {delta_im:.15}) != c*x ({exp_re:.15}, {exp_im:.15}), err={err:.3e}"
        );
    }
}

// ============================================================================
// H200 Hardware Acceptance Tests (`#[ignore]` on non-GPU CI)
// Run with:
//   CUDA_VISIBLE_DEVICES=0 PSEUDO_DIR=/path/to/dojo \
//     cargo test --offline --locked --release -p dft-cli --features cuda \
//     --test gpu_peer -- --ignored --test-threads=1
// ============================================================================

#[test]
#[ignore = "H200 CUDA hardware test; run with --features cuda --release -- --ignored --test-threads=1"]
fn h200_driverless_cpu_from_cuda_build_and_hidden_device_reject() {
    let tmp = TempDir::new("h200-driverless");
    fs::write(
        tmp.path().join("he.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();

    // 1. CPU run from CUDA-enabled binary with CUDA_VISIBLE_DEVICES="" MUST succeed.
    let cpu_toml = minimal_pbe_complex_toml("he.upf", "");
    fs::write(tmp.path().join("cpu.toml"), cpu_toml).unwrap();
    let cpu_out = tmp.path().join("out_cpu");
    let res = run_cli(
        tmp.path(),
        &["run", "cpu.toml", "--output-dir", cpu_out.to_str().unwrap()],
        &[("CUDA_VISIBLE_DEVICES", "")],
    );
    assert!(
        res.status.success(),
        "driverless CPU run from CUDA build failed:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let doc: Value = serde_json::from_slice(&fs::read(cpu_out.join("results.json")).unwrap())
        .expect("parse cpu results.json");
    assert_eq!(doc["verified"], true);
    assert!(doc["execution"].get("gpu").is_none());

    // 2. CUDA run with CUDA_VISIBLE_DEVICES="" MUST fail cleanly with zero artifacts.
    let gpu_toml = minimal_pbe_complex_toml(
        "he.upf",
        "\n[performance]\nbackend = \"cuda\"\ngpu_device = 0\n",
    );
    fs::write(tmp.path().join("gpu.toml"), gpu_toml).unwrap();
    let gpu_out = tmp.path().join("out_hidden_gpu");
    let rej = run_cli(
        tmp.path(),
        &["run", "gpu.toml", "--output-dir", gpu_out.to_str().unwrap()],
        &[("CUDA_VISIBLE_DEVICES", "")],
    );
    assert_rejected_no_artifacts(&rej, &gpu_out, "hidden-device CUDA request");
}

#[test]
#[ignore = "H200 CUDA hardware test; run with --features cuda --release -- --ignored --test-threads=1"]
fn h200_synthetic_edge_fixtures_cpu_vs_gpu_parity() {
    let tmp = TempDir::new("h200-syn-edges");
    fs::write(
        tmp.path().join("he_nocore_noproj.upf"),
        synthetic_pbe_upf("He", 2.0, 1.8, false),
    )
    .unwrap();
    fs::write(
        tmp.path().join("he_multiproj.upf"),
        synthetic_pbe_upf("He", 2.0, 1.4, true),
    )
    .unwrap();

    let edge_cases: Vec<(&str, String)> = vec![
        (
            "syn_no_core_no_proj",
            r#"[system]
name = "syn_no_core_no_proj"
lattice_unit = "bohr"
lattice_vectors = [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]
[[system.atoms]]
species = "He"
fractional = [0.11, 0.23, 0.37]
[pseudopotentials]
He = "he_nocore_noproj.upf"
[basis]
ecutwfc_ry = 8.0
fft_grid = [14, 14, 14]
kpoints = [[0.0, 0.0, 0.0]]
[xc]
functional = "pbe"
[scf]
gamma_real = "off"
nbands = 5
threads = 1
seed = 2026
verify = "fixed_point"
standard_threshold_ha = 1e-10
[symmetry]
mode = "off"
"#
            .to_owned(),
        ),
        (
            "syn_multi_proj_noncubic",
            r#"[system]
name = "syn_multi_proj_noncubic"
lattice_unit = "bohr"
lattice_vectors = [[7.2, 0.4, 0.0], [0.3, 6.8, 0.2], [0.0, 0.5, 7.5]]
[[system.atoms]]
species = "He"
fractional = [0.15, 0.25, 0.35]
[pseudopotentials]
He = "he_multiproj.upf"
[basis]
ecutwfc_ry = 8.0
fft_grid = [15, 15, 16]
kpoints = [[0.0, 0.0, 0.0]]
[xc]
functional = "pbe"
[scf]
gamma_real = "off"
nbands = 6
threads = 1
seed = 2026
verify = "fixed_point"
standard_threshold_ha = 1e-10
[symmetry]
mode = "off"
"#
            .to_owned(),
        ),
        (
            "syn_rect_odd_even_grid",
            r#"[system]
name = "syn_rect_odd_even_grid"
lattice_unit = "bohr"
lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 7.5, 0.0], [0.0, 0.0, 9.0]]
[[system.atoms]]
species = "He"
fractional = [0.10, 0.20, 0.30]
[pseudopotentials]
He = "he_multiproj.upf"
[basis]
ecutwfc_ry = 8.0
fft_grid = [15, 16, 18]
kpoints = [[0.0, 0.0, 0.0]]
[xc]
functional = "pbe"
[scf]
gamma_real = "off"
nbands = 2
threads = 1
seed = 2026
verify = "fixed_point"
standard_threshold_ha = 1e-10
[symmetry]
mode = "off"
"#
            .to_owned(),
        ),
        (
            "syn_tile_boundary",
            r#"[system]
name = "syn_tile_boundary"
lattice_unit = "bohr"
lattice_vectors = [[6.5, 0.0, 0.0], [0.0, 6.5, 0.0], [0.0, 0.0, 6.5]]
[[system.atoms]]
species = "He"
fractional = [0.0, 0.0, 0.0]
[pseudopotentials]
He = "he_multiproj.upf"
[basis]
ecutwfc_ry = 10.0
fft_grid = [18, 18, 18]
kpoints = [[0.0, 0.0, 0.0]]
[xc]
functional = "pbe"
[scf]
gamma_real = "off"
nbands = 9
threads = 1
seed = 2026
verify = "fixed_point"
standard_threshold_ha = 1e-10
[symmetry]
mode = "off"
"#
            .to_owned(),
        ),
    ];

    for (name, cpu_toml) in edge_cases {
        let gpu_toml = format!("{cpu_toml}\n[performance]\nbackend = \"cuda\"\ngpu_device = 0\n");
        let cpu_in = tmp.path().join(format!("{name}_cpu.toml"));
        let gpu_in = tmp.path().join(format!("{name}_gpu.toml"));
        let cpu_out = tmp.path().join(format!("out_{name}_cpu"));
        let gpu_out = tmp.path().join(format!("out_{name}_gpu"));
        fs::write(&cpu_in, cpu_toml).unwrap();
        fs::write(&gpu_in, gpu_toml).unwrap();

        let c_res = run_cli(
            tmp.path(),
            &[
                "run",
                cpu_in.to_str().unwrap(),
                "--output-dir",
                cpu_out.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            c_res.status.success(),
            "{name} CPU failed:\n{}",
            String::from_utf8_lossy(&c_res.stderr)
        );
        let g_res = run_cli(
            tmp.path(),
            &[
                "run",
                gpu_in.to_str().unwrap(),
                "--output-dir",
                gpu_out.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            g_res.status.success(),
            "{name} GPU failed:\n{}",
            String::from_utf8_lossy(&g_res.stderr)
        );
        invoke_gpu_peer_compare(&cpu_out, &gpu_out, "strict", None, None);
    }
}

#[test]
#[ignore = "H200 CUDA hardware test; requires PSEUDO_DIR with PseudoDojo NC-SR v0.4 PBE {Si,Mg,O}.upf"]
fn h200_real_upf_paired_acceptance_cases_1_to_4() {
    let pseudo_dir = std::env::var("PSEUDO_DIR").expect(
        "PSEUDO_DIR must be set to a directory containing PseudoDojo NC-SR v0.4 PBE {Si,Mg,O}.upf",
    );
    for upf in ["Si.upf", "Mg.upf", "O.upf"] {
        let p = Path::new(&pseudo_dir).join(upf);
        assert!(
            p.is_file(),
            "missing required external UPF {}; set PSEUDO_DIR",
            p.display()
        );
    }

    let tmp = TempDir::new("h200-p1-cases");
    let p1_dir = repo_root().join("tests/reference/gpu/p1");
    let manifest: Value = serde_json::from_slice(&fs::read(p1_dir.join("manifest.json")).unwrap())
        .expect("parse P1 manifest.json");

    for (case_id, mode) in [
        ("case1_si2_gamma_complex", "strict"),
        ("case1b_si2_gamma_complex_std", "standard"),
        ("case2_si2_k222_shifted", "strict"),
        ("case3_mgo_k222_nlcc", "strict"),
        ("case4_si8_disp_gamma_complex", "strict"),
    ] {
        let tpl_name = manifest["cases"][case_id]["template_toml"]
            .as_str()
            .expect("template_toml");
        let tpl = fs::read_to_string(p1_dir.join(tpl_name))
            .expect("read template toml")
            .replace("/absolute/path/to/pseudo", &pseudo_dir);
        let gpu_toml = format!("{tpl}\n[performance]\nbackend = \"cuda\"\ngpu_device = 0\n");

        let cpu_in = tmp.path().join(format!("{case_id}_cpu.toml"));
        let gpu_in = tmp.path().join(format!("{case_id}_gpu.toml"));
        let cpu_out = tmp.path().join(format!("out_{case_id}_cpu"));
        let gpu_out = tmp.path().join(format!("out_{case_id}_gpu"));
        fs::write(&cpu_in, &tpl).unwrap();
        fs::write(&gpu_in, &gpu_toml).unwrap();

        let case_manifest_path = tmp.path().join(format!("{case_id}_manifest.json"));
        fs::write(
            &case_manifest_path,
            serde_json::to_string_pretty(&manifest["cases"][case_id]).unwrap(),
        )
        .unwrap();

        let c_res = run_cli(
            tmp.path(),
            &[
                "run",
                cpu_in.to_str().unwrap(),
                "--output-dir",
                cpu_out.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            c_res.status.success(),
            "{case_id} CPU failed:\n{}",
            String::from_utf8_lossy(&c_res.stderr)
        );
        let g_res = run_cli(
            tmp.path(),
            &[
                "run",
                gpu_in.to_str().unwrap(),
                "--output-dir",
                gpu_out.to_str().unwrap(),
            ],
            &[],
        );
        assert!(
            g_res.status.success(),
            "{case_id} GPU failed:\n{}",
            String::from_utf8_lossy(&g_res.stderr)
        );
        invoke_gpu_peer_compare(&cpu_out, &gpu_out, mode, None, Some(&case_manifest_path));

        // Repeatability check on Case 1: second GPU run must be bit-identical in density & energy.
        if case_id == "case1_si2_gamma_complex" {
            let gpu_out2 = tmp.path().join("out_case1_gpu_repeat");
            let g_res2 = run_cli(
                tmp.path(),
                &[
                    "run",
                    gpu_in.to_str().unwrap(),
                    "--output-dir",
                    gpu_out2.to_str().unwrap(),
                ],
                &[],
            );
            assert!(
                g_res2.status.success(),
                "case1 GPU repeat failed:\n{}",
                String::from_utf8_lossy(&g_res2.stderr)
            );
            let r1: Value =
                serde_json::from_slice(&fs::read(gpu_out.join("results.json")).unwrap()).unwrap();
            let r2: Value =
                serde_json::from_slice(&fs::read(gpu_out2.join("results.json")).unwrap()).unwrap();
            assert_eq!(
                r1["total_energy"]["ha"], r2["total_energy"]["ha"],
                "repeated H200 GPU total_energy must be deterministic"
            );
            assert_eq!(
                fs::read(gpu_out.join("density.bin")).unwrap(),
                fs::read(gpu_out2.join("density.bin")).unwrap(),
                "repeated H200 GPU density.bin must be bitwise deterministic"
            );
        }
    }
}

#[test]
#[ignore = "H200 CUDA hardware test; proves fresh-H shadow and GPU verification counters"]
fn h200_fresh_h_and_verification_gpu_counter_proof() {
    let pseudo_dir = std::env::var("PSEUDO_DIR").expect(
        "PSEUDO_DIR must be set to a directory containing PseudoDojo NC-SR v0.4 PBE {Si,Mg,O}.upf",
    );
    let si_upf = Path::new(&pseudo_dir).join("Si.upf");
    assert!(si_upf.is_file(), "missing {}", si_upf.display());

    let tmp = TempDir::new("h200-fresh-h");
    let p1_dir = repo_root().join("tests/reference/gpu/p1");
    let tpl = fs::read_to_string(p1_dir.join("case1_si2_gamma_complex.toml"))
        .unwrap()
        .replace("/absolute/path/to/pseudo", &pseudo_dir);
    let gpu_toml = format!("{tpl}\n[performance]\nbackend = \"cuda\"\ngpu_device = 0\n");

    let cpu_in = tmp.path().join("cpu.toml");
    let gpu_in = tmp.path().join("gpu.toml");
    let cpu_out = tmp.path().join("out_cpu");
    let gpu_out_reused = tmp.path().join("out_gpu_reused");
    let gpu_out_fresh = tmp.path().join("out_gpu_fresh");
    fs::write(&cpu_in, &tpl).unwrap();
    fs::write(&gpu_in, &gpu_toml).unwrap();

    let c_res = run_cli(
        tmp.path(),
        &[
            "run",
            cpu_in.to_str().unwrap(),
            "--output-dir",
            cpu_out.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        c_res.status.success(),
        "CPU failed: {}",
        String::from_utf8_lossy(&c_res.stderr)
    );

    let g_res1 = run_cli(
        tmp.path(),
        &[
            "run",
            gpu_in.to_str().unwrap(),
            "--output-dir",
            gpu_out_reused.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        g_res1.status.success(),
        "GPU reused failed: {}",
        String::from_utf8_lossy(&g_res1.stderr)
    );

    // Fresh-H shadow (disable kept-HX reuse if switch applies, verifying fresh GPU H agrees).
    let g_res2 = run_cli(
        tmp.path(),
        &[
            "run",
            gpu_in.to_str().unwrap(),
            "--output-dir",
            gpu_out_fresh.to_str().unwrap(),
        ],
        &[("BAANDI_REUSE_PSI", "off")],
    );
    assert!(
        g_res2.status.success(),
        "GPU fresh-H failed: {}",
        String::from_utf8_lossy(&g_res2.stderr)
    );

    invoke_gpu_peer_compare(&cpu_out, &gpu_out_reused, "strict", None, None);
    invoke_gpu_peer_compare(&cpu_out, &gpu_out_fresh, "strict", None, None);

    for (label, dir) in [("reused", &gpu_out_reused), ("fresh", &gpu_out_fresh)] {
        let doc: Value =
            serde_json::from_slice(&fs::read(dir.join("results.json")).unwrap()).unwrap();
        let gpu = &doc["execution"]["gpu"];
        assert_eq!(gpu["actual_backend"], "cuda", "{label}");
        assert!(
            gpu["primary_solves"].as_u64().unwrap() > 0,
            "{label} primary_solves"
        );
        assert!(
            gpu["verification_solves"].as_u64().unwrap() > 0,
            "{label} verification_solves"
        );
        assert!(gpu["fft_calls"].as_u64().unwrap() > 0, "{label} fft_calls");
        assert!(
            gpu["h_apply_calls"].as_u64().unwrap() > 0,
            "{label} h_apply_calls"
        );
        assert!(
            gpu["gemm_calls"].as_u64().unwrap() > 0,
            "{label} gemm_calls"
        );
        assert!(
            gpu["density_calls"].as_u64().unwrap() > 0,
            "{label} density_calls"
        );
        assert!(
            gpu["pbe_spectral_calls"].as_u64().unwrap() > 0,
            "{label} pbe_spectral_calls"
        );
    }
}
