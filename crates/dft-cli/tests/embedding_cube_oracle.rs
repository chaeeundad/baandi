//! Independent oracle for the strict Gaussian `.cube` reader used by DFT-CES(2) (ADR 0064).
//!
//! The files below are written by hand in the layout of the public Gaussian cube
//! specification (two comment lines; `natoms ox oy oz`; three `n_i vx vy vz` voxel lines,
//! positive `n_i` meaning Bohr; `natoms` atom lines `Z q x y z`; then the scalar values with
//! the x index slowest and z fastest, each (x, y) row of `n_z` values broken into lines of
//! at most six `%13.5E` fields). They are NOT produced by BAANDI's own writer, so units,
//! origin and ordering are checked against the format, not against the implementation.

use dft_cli::run::volumetric_out::read_cube;
use dft_geometry::Cell;
use std::fmt::Write as _;
use std::path::PathBuf;

const DIMS: [usize; 3] = [3, 4, 8];

/// Lattice vectors (rows, Bohr) whose voxel vectors a_i / n_i are exact in six decimals.
const ROWS: [[f64; 3]; 3] = [[9.0, 0.0, 0.0], [1.5, 7.5, 0.0], [0.75, -0.5, 10.0]];

fn value(i: usize, j: usize, k: usize) -> f64 {
    // Distinct per index so any transposition or offset is detected; sign varies too.
    let base = (100 * i + 10 * j + k) as f64 * 1e-3 + 1e-5;
    if (i + j + k).is_multiple_of(3) {
        -base
    } else {
        base
    }
}

/// Fortran `E13.5`-style mantissa and signed two-digit exponent, e.g. `-1.23010E-01`
/// (Rust's `{:E}` prints `E-1`, which is not the layout Gaussian writes).
fn fortran_e(x: f64) -> String {
    let r = format!("{x:.5E}");
    let (mant, exp) = r.split_once('E').unwrap();
    let e: i32 = exp.parse().unwrap();
    format!("{mant}E{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

struct CubeText {
    natoms_field: String,
    origin: [f64; 3],
    counts: [i64; 3],
    voxels: [[f64; 3]; 3],
    nval_field: Option<&'static str>,
    drop_last_value: bool,
}

impl CubeText {
    fn standard() -> Self {
        Self {
            natoms_field: "2".into(),
            origin: [0.0; 3],
            counts: DIMS.map(|n| n as i64),
            voxels: std::array::from_fn(|i| std::array::from_fn(|c| ROWS[i][c] / DIMS[i] as f64)),
            nval_field: None,
            drop_last_value: false,
        }
    }

    fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(" Hand-written Gaussian cube oracle\n");
        s.push_str(" SCF Total Density (test)\n");
        write!(
            s,
            "{:>5}{:12.6}{:12.6}{:12.6}",
            self.natoms_field, self.origin[0], self.origin[1], self.origin[2]
        )
        .unwrap();
        if let Some(n) = self.nval_field {
            write!(s, "{n:>5}").unwrap();
        }
        s.push('\n');
        for i in 0..3 {
            writeln!(
                s,
                "{:5}{:12.6}{:12.6}{:12.6}",
                self.counts[i], self.voxels[i][0], self.voxels[i][1], self.voxels[i][2]
            )
            .unwrap();
        }
        // Atom lines: Z, nuclear charge, Cartesian Bohr position.
        s.push_str("    8    6.000000    1.000000    2.000000    3.000000\n");
        s.push_str("    1    1.000000    4.500000    0.250000    7.125000\n");
        let total = DIMS[0] * DIMS[1] * DIMS[2];
        let mut written = 0usize;
        for i in 0..DIMS[0] {
            for j in 0..DIMS[1] {
                let mut col = 0;
                for k in 0..DIMS[2] {
                    if self.drop_last_value && written + 1 == total {
                        break;
                    }
                    write!(s, "{:>13}", fortran_e(value(i, j, k))).unwrap();
                    written += 1;
                    col += 1;
                    if col == 6 {
                        s.push('\n');
                        col = 0;
                    }
                }
                if col != 0 {
                    s.push('\n');
                }
            }
        }
        s
    }
}

fn write_tmp(tag: &str, text: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("embedding_cube_oracle");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{tag}-{}.cube", std::process::id()));
    std::fs::write(&path, text).unwrap();
    path
}

fn cell() -> Cell {
    Cell::from_user_rows_bohr(ROWS).unwrap()
}

#[test]
fn hand_written_gaussian_cube_values_order_and_units() {
    let text = CubeText::standard().render();
    // Sanity of the hand-written layout: an (x, y) row of 8 values spans two lines (6 + 2).
    assert!(text.lines().nth(8).unwrap().split_whitespace().count() == 6);
    assert!(text.lines().nth(9).unwrap().split_whitespace().count() == 2);
    let path = write_tmp("standard", &text);
    let v = read_cube(&path, &cell(), DIMS).expect("standard Bohr cube must be accepted");
    assert_eq!(v.len(), DIMS.iter().product::<usize>());
    let mut max_err = 0.0_f64;
    for i in 0..DIMS[0] {
        for j in 0..DIMS[1] {
            for k in 0..DIMS[2] {
                let flat = (i * DIMS[1] + j) * DIMS[2] + k;
                max_err = max_err.max((v[flat] - value(i, j, k)).abs());
            }
        }
    }
    eprintln!("cube oracle: max |value - expected| = {max_err:.3e}");
    assert!(max_err < 1e-15, "C-order z-fastest ordering: {max_err:e}");

    // Optional fifth header field nval = 1 is part of the format.
    let mut with_nval = CubeText::standard();
    with_nval.nval_field = Some("1");
    let path = write_tmp("nval1", &with_nval.render());
    assert!(read_cube(&path, &cell(), DIMS).is_ok());
}

#[test]
fn cube_reader_rejects_unit_origin_shape_and_payload_errors() {
    let reject = |tag: &str, c: &CubeText, dims: [usize; 3]| {
        let path = write_tmp(tag, &c.render());
        let err = read_cube(&path, &cell(), dims).expect_err(tag);
        eprintln!("{tag}: {err}");
        err
    };
    // Negative voxel counts mean Angstrom in the Gaussian convention.
    let mut ang = CubeText::standard();
    ang.counts[1] = -ang.counts[1];
    reject("angstrom_count", &ang, DIMS);

    // Voxel vectors written in Angstrom under positive (Bohr) counts: cell mismatch.
    let mut ang_vec = CubeText::standard();
    for row in &mut ang_vec.voxels {
        for x in row.iter_mut() {
            *x /= 1.889_726_124_565_062;
        }
    }
    reject("angstrom_vectors", &ang_vec, DIMS);

    // Nonzero origin: BAANDI's grid starts at the cell origin.
    let mut shifted = CubeText::standard();
    shifted.origin = [0.125, 0.0, 0.0];
    reject("origin", &shifted, DIMS);

    // Orbital cube (negative atom count) and multi-value voxels.
    let mut orbital = CubeText::standard();
    orbital.natoms_field = "-2".into();
    reject("orbital", &orbital, DIMS);
    let mut nval2 = CubeText::standard();
    nval2.nval_field = Some("2");
    reject("nval2", &nval2, DIMS);

    // Transposed grid (x and z swapped) relative to the FFT grid.
    reject("transposed", &CubeText::standard(), [8, 4, 3]);

    // Truncated payload.
    let mut short = CubeText::standard();
    short.drop_last_value = true;
    reject("truncated", &short, DIMS);
}

/// Characterization (review finding): standard cube writers print voxel vectors with six
/// decimals. When a_i / n_i is not a six-decimal number, |n_i v_i - a_i| ~ 1e-6 Bohr exceeds
/// the reader's 1e-10 Bohr tolerance and an otherwise valid file is rejected. This test
/// records the present strict contract; relaxing it is a design decision, not a bug fix.
#[test]
fn six_decimal_voxels_of_a_non_terminating_cell_are_rejected() {
    let rows = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let cell = Cell::from_user_rows_bohr(rows).unwrap();
    let mut c = CubeText::standard();
    // a / n = 10/3, 10/4, 10/8: only the first is non-terminating.
    c.voxels = [[10.0 / 3.0, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 1.25]];
    let path = write_tmp("six_decimals", &c.render());
    let err = read_cube(&path, &cell, DIMS).expect_err("strict 1e-10 Bohr voxel tolerance");
    eprintln!("six-decimal voxel: {err}");
    assert!(err.contains("mismatch"));
}
