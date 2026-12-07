//! Post-SCF visualization I/O; cube is Bohr/z-fastest, XSF Angstrom/x-fastest.
use crate::config::{Config, PreparedInput, Volumetric};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_engine::{ScfResult, SpeciesPotential};
use dft_geometry::Cell;
use dft_physics::{data::*, hamiltonian, volumetric};
use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const SYMBOLS: &str = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og";

/// IUPAC symbols in atomic-number order (all 118); exact case, no label guessing.
/// Source: https://iupac.org/what-we-do/periodic-table-of-elements/
pub fn atomic_number(symbol: &str) -> Result<usize> {
    SYMBOLS
        .split_whitespace()
        .position(|s| s == symbol)
        .map(|i| i + 1)
        .ok_or_else(|| format!("unknown element symbol {symbol:?}").into())
}

pub struct OutputAtom {
    pub atomic_number: usize,
    pub valence_charge: f64,
    pub position_bohr: [f64; 3],
}
fn validate(data: &Array3<f64>, atoms: &[OutputAtom]) -> Result<()> {
    if data.is_empty()
        || data.iter().any(|x| !x.is_finite())
        || atoms.iter().any(|a| {
            !(1..=118).contains(&a.atomic_number)
                || !a.valence_charge.is_finite()
                || a.position_bohr.iter().any(|x| !x.is_finite())
        })
    {
        return Err("invalid volumetric samples or atoms".into());
    }
    Ok(())
}

/// 17 significant decimal digits retain f64 samples on a decimal round trip.
pub fn write_cube(
    mut w: impl Write,
    cell: &Cell,
    atoms: &[OutputAtom],
    data: &Array3<f64>,
    label: &str,
) -> Result<()> {
    validate(data, atoms)?;
    if label.contains(['\n', '\r']) {
        return Err("multiline label".into());
    }
    writeln!(
        w,
        "rust-dft {label}\nBohr coordinates; scalar atomic units; z fastest"
    )?;
    writeln!(w, "{} 0.0 0.0 0.0", atoms.len())?;
    let a = cell.lattice_columns_bohr();
    for (axis, &n) in data.shape().iter().enumerate() {
        writeln!(
            w,
            "{n} {:.16e} {:.16e} {:.16e}",
            a[0][axis] / n as f64,
            a[1][axis] / n as f64,
            a[2][axis] / n as f64
        )?;
    }
    for atom in atoms {
        writeln!(
            w,
            "{} {:.16e} {:.16e} {:.16e} {:.16e}",
            atom.atomic_number,
            atom.valence_charge,
            atom.position_bohr[0],
            atom.position_bohr[1],
            atom.position_bohr[2]
        )?;
    }
    for (i, v) in data.iter().enumerate() {
        write!(w, " {v:.16e}")?;
        if (i + 1) % 6 == 0 {
            writeln!(w)?;
        }
    }
    writeln!(w)?;
    Ok(())
}

/// Strict Gaussian `.cube` reader for 3D periodic scalar grids on the exact QM
/// FFT mesh (Track C / DFT-CES(2), ADR 0064).
///
/// Validates:
/// - 2 comment lines,
/// - header line 3 (`natoms origin_x origin_y origin_z`, optional 5th field `1`;
///   rejects `natoms < 0` orbital cubes and `|origin[a]| > 1e-10`),
/// - header lines 4–6 (`n_a vx_a vy_a vz_a`; rejects `n_a <= 0` Angstrom/invalid
///   counts, requires `[n0, n1, n2] == expected_dims`, and checks
///   `|n_a * v_a[c] - a_col[c][a]| <= 1e-10` against `expected_cell`),
/// - `natoms` atom lines skipped,
/// - exact `n0 * n1 * n2` finite scalar samples in C-order (z-fastest).
pub fn read_cube(
    path: &Path,
    expected_cell: &Cell,
    expected_dims: [usize; 3],
) -> std::result::Result<Vec<f64>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read cube file {}: {e}", path.display()))?;
    let mut lines = text.lines();
    for idx in 1..=2 {
        lines.next().ok_or_else(|| {
            format!(
                "cube file {} truncated before comment line {idx}",
                path.display()
            )
        })?;
    }

    let atom_line = lines.next().ok_or_else(|| {
        format!(
            "cube file {} truncated before atom/origin header line",
            path.display()
        )
    })?;
    let atom_fields: Vec<&str> = atom_line.split_whitespace().collect();
    if atom_fields.len() != 4 && atom_fields.len() != 5 {
        return Err(format!(
            "cube file {} line 3: expected 4 (or 5 with nval=1) fields, found {}",
            path.display(),
            atom_fields.len()
        ));
    }
    if atom_fields.len() == 5 {
        let nval: i64 = atom_fields[4].parse().map_err(|_| {
            format!(
                "cube file {} line 3: invalid nval {:?}",
                path.display(),
                atom_fields[4]
            )
        })?;
        if nval != 1 {
            return Err(format!(
                "cube file {} line 3: multi-value voxels (nval={nval}) are unsupported",
                path.display()
            ));
        }
    }
    let natoms_raw: i64 = atom_fields[0].parse().map_err(|_| {
        format!(
            "cube file {} line 3: invalid atom count {:?}",
            path.display(),
            atom_fields[0]
        )
    })?;
    if natoms_raw < 0 {
        return Err(format!(
            "cube file {} line 3: orbital cubes (natoms={natoms_raw} < 0) are unsupported",
            path.display()
        ));
    }
    let natoms = usize::try_from(natoms_raw).map_err(|_| {
        format!(
            "cube file {} line 3: atom count {natoms_raw} out of range",
            path.display()
        )
    })?;
    for (axis, field) in atom_fields[1..4].iter().enumerate() {
        let origin_coord: f64 = field.parse().map_err(|_| {
            format!(
                "cube file {} line 3: invalid origin coordinate {axis} ({field:?})",
                path.display()
            )
        })?;
        if !origin_coord.is_finite() || origin_coord.abs() > 1.0e-10 {
            return Err(format!(
                "cube file {} line 3: nonzero/nonfinite origin[{axis}] = {origin_coord:e} (must be |origin| <= 1e-10 Bohr)",
                path.display()
            ));
        }
    }

    let mut dims = [0usize; 3];
    let mut voxels = [[0.0_f64; 3]; 3];
    for axis in 0..3 {
        let line = lines.next().ok_or_else(|| {
            format!(
                "cube file {} truncated before voxel axis line {}",
                path.display(),
                axis + 4
            )
        })?;
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 4 {
            return Err(format!(
                "cube file {} line {}: expected 4 fields, found {}",
                path.display(),
                axis + 4,
                fields.len()
            ));
        }
        let n_raw: i64 = fields[0].parse().map_err(|_| {
            format!(
                "cube file {} line {}: invalid voxel count {:?}",
                path.display(),
                axis + 4,
                fields[0]
            )
        })?;
        if n_raw <= 0 {
            return Err(format!(
                "cube file {} line {}: non-positive/Angstrom voxel count n_{axis} = {n_raw} is unsupported (positive Bohr counts required)",
                path.display(),
                axis + 4
            ));
        }
        dims[axis] = usize::try_from(n_raw).map_err(|_| {
            format!(
                "cube file {} line {}: voxel count {n_raw} out of range",
                path.display(),
                axis + 4
            )
        })?;
        for c in 0..3 {
            let v: f64 = fields[c + 1].parse().map_err(|_| {
                format!(
                    "cube file {} line {}: invalid voxel component {c} ({:?})",
                    path.display(),
                    axis + 4,
                    fields[c + 1]
                )
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "cube file {} line {}: nonfinite voxel vector component {c}",
                    path.display(),
                    axis + 4
                ));
            }
            voxels[axis][c] = v;
        }
    }

    if dims != expected_dims {
        return Err(format!(
            "cube file {} grid dimensions {dims:?} do not match expected FFT grid {expected_dims:?}",
            path.display()
        ));
    }

    let a_col = expected_cell.lattice_columns_bohr();
    for axis in 0..3 {
        let n_f = dims[axis] as f64;
        for c in 0..3 {
            let actual = n_f * voxels[axis][c];
            let expected = a_col[c][axis];
            if (actual - expected).abs() > 1.0e-10 {
                return Err(format!(
                    "cube file {} cell vector {axis} component {c} mismatch: cube gives {actual:.12e} Bohr, expected {expected:.12e} Bohr (tol 1e-10)",
                    path.display()
                ));
            }
        }
    }

    for idx in 0..natoms {
        lines.next().ok_or_else(|| {
            format!(
                "cube file {} truncated while skipping atom line {} of {natoms}",
                path.display(),
                idx + 1
            )
        })?;
    }

    let expected_len = expected_dims[0]
        .checked_mul(expected_dims[1])
        .and_then(|v| v.checked_mul(expected_dims[2]))
        .ok_or_else(|| format!("cube file {} grid size overflow", path.display()))?;

    let mut values = Vec::with_capacity(expected_len);
    for line in lines {
        for tok in line.split_whitespace() {
            let v: f64 = tok.parse().map_err(|_| {
                format!(
                    "cube file {}: invalid scalar float token {tok:?} at index {}",
                    path.display(),
                    values.len()
                )
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "cube file {}: nonfinite scalar value {tok:?} at index {}",
                    path.display(),
                    values.len()
                ));
            }
            values.push(v);
        }
    }

    if values.len() != expected_len {
        return Err(format!(
            "cube file {}: scalar sample count {} does not match expected {expected_len}",
            path.display(),
            values.len()
        ));
    }

    Ok(values)
}

/// XSF general grid: N+1 nodes along each axis, duplicated periodic endpoints.
/// Geometry is Angstrom; field values retain atomic units (no density rescale).
pub fn write_xsf(
    mut w: impl Write,
    cell: &Cell,
    atoms: &[OutputAtom],
    data: &Array3<f64>,
    label: &str,
) -> Result<()> {
    validate(data, atoms)?;
    if label.is_empty() || !label.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err("invalid XSF label".into());
    }
    let a = cell.lattice_columns_bohr();
    let ang = dft_units::BOHR_IN_ANGSTROM;
    writeln!(w, "# {label}: scalar atomic units\nCRYSTAL\nPRIMVEC")?;
    for ((x, y), z) in a[0].iter().zip(&a[1]).zip(&a[2]) {
        writeln!(w, "{:.16e} {:.16e} {:.16e}", x * ang, y * ang, z * ang)?;
    }
    writeln!(w, "PRIMCOORD\n{} 1", atoms.len())?;
    for atom in atoms {
        writeln!(
            w,
            "{} {:.16e} {:.16e} {:.16e}",
            atom.atomic_number,
            atom.position_bohr[0] * ang,
            atom.position_bohr[1] * ang,
            atom.position_bohr[2] * ang
        )?;
    }
    let d = data.shape();
    writeln!(
        w,
        "BEGIN_BLOCK_DATAGRID_3D\n{label}\nBEGIN_DATAGRID_3D_{label}\n{} {} {}\n0.0 0.0 0.0",
        d[0] + 1,
        d[1] + 1,
        d[2] + 1
    )?;
    for ((x, y), z) in a[0].iter().zip(&a[1]).zip(&a[2]) {
        writeln!(w, "{:.16e} {:.16e} {:.16e}", x * ang, y * ang, z * ang)?;
    }
    for k in 0..=d[2] {
        for j in 0..=d[1] {
            for i in 0..=d[0] {
                writeln!(w, "{:.16e}", data[[i % d[0], j % d[1], k % d[2]]])?;
            }
        }
    }
    writeln!(w, "END_DATAGRID_3D\nEND_BLOCK_DATAGRID_3D")?;
    Ok(())
}

fn selection(config: &Config) -> Option<&Volumetric> {
    config.output.as_ref()?.volumetric.as_ref()
}

/// LAZY-RESULT: whether a requested volumetric quantity reads the delivered
/// orbitals (anything but the density-only fields `density`,
/// `electrostatic_potential`, `hartree`, `local_potential`; an unknown name
/// counts as reading them).
pub fn reads_orbitals(config: &Config) -> bool {
    selection(config).is_some_and(|v| {
        v.quantities.iter().any(|q| {
            !matches!(
                q.as_str(),
                "density" | "electrostatic_potential" | "hartree" | "local_potential"
            )
        })
    })
}

/// Reject existing files/symlinks before SCF and never overwrite them at write.
pub fn preflight(config: &Config, out: &Path) -> Result<()> {
    if let Some(v) = selection(config) {
        v.validate()?;
        for q in &v.quantities {
            for f in &v.formats {
                let path = out.join(output_name(q, f));
                match path.symlink_metadata() {
                    Ok(_) => return Err(format!("refusing to overwrite {}", path.display()).into()),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
    }
    Ok(())
}

/// Compute the zero-mean QM electrostatic potential `phi_QM(r) = -(V_H + V_ion^loc - mean(V_ion^loc))`
/// in `Ha / +1e` on the exact density FFT grid (C-order, z-fastest), strictly excluding `V_xc`
/// (ADRs 0017, 0064 & 0068). Shared by both CUBE export and in-memory DFT-CES exchange so both
/// paths produce bit-identical `phi_QM` values.
pub fn compute_electrostatic_potential(
    config: &Config,
    prepared: &PreparedInput,
    potentials: &[SpeciesPotential<'_>],
    density: &Array3<f64>,
) -> Result<Array3<f64>> {
    let cell = &prepared.cell;
    let dims = [density.shape()[0], density.shape()[1], density.shape()[2]];
    let positions: Vec<Vec<_>> = potentials
        .iter()
        .map(|p| {
            config
                .system
                .atoms
                .iter()
                .filter(|a| a.species == p.label)
                .map(|a| cell.fractional_to_cartesian_bohr(a.fractional))
                .collect()
        })
        .collect();
    let species: Vec<_> = potentials
        .iter()
        .zip(&positions)
        .map(|(p, r)| hamiltonian::Species {
            potential: p.potential,
            positions_bohr: r,
        })
        .collect();
    let density_basis_override = if let Some(mb) = &config.mixed_basis {
        Some(PlaneWaveBasis::new(
            cell,
            Hartree(4.0 * mb.ecutaug_ry / 2.0),
        )?)
    } else {
        None
    };
    let density_basis = density_basis_override.as_ref().unwrap_or(&prepared.density);
    let grid = FftGridSpec::new(density_basis, density_basis, Some(dims))?;
    let reciprocal = grid.scatter(&hamiltonian::ionic_local_with_conventions(
        density_basis,
        cell.volume_bohr3(),
        &species,
        config.pseudo.local_mesh()?,
        config.pseudo.radial_even_rule()?,
    )?)?;
    let mut fft = FftPlan3d::new(dims)?;
    let mut ionic = Array3::zeros(dims);
    fft.to_real(&reciprocal, &mut ionic)?;
    let v_ion = ionic.mapv(|z| z.re);
    let v_ion_mean = v_ion.iter().sum::<f64>() / v_ion.len() as f64;
    let v_h = volumetric::hartree_potential(density, cell)?;
    let mut phi = Array3::zeros(dims);
    for ((dst, &vh), &vi) in phi.iter_mut().zip(&v_h).zip(&v_ion) {
        *dst = dft_units::ElectronPotentialEnergyHa(vh + vi - v_ion_mean)
            .to_electrostatic_potential()
            .0;
    }
    if phi.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite electrostatic_potential".into());
    }
    Ok(phi)
}

pub fn write_outputs(
    config: &Config,
    prepared: &PreparedInput,
    potentials: &[SpeciesPotential<'_>],
    result: &ScfResult,
    out: &Path,
) -> Result<()> {
    let Some(v) = selection(config) else {
        return Ok(());
    };
    v.validate()?;
    let cell = &prepared.cell;
    let dims = [
        result.density.shape()[0],
        result.density.shape()[1],
        result.density.shape()[2],
    ];
    let atoms = config
        .system
        .atoms
        .iter()
        .map(|a| {
            let p = potentials
                .iter()
                .find(|p| p.label == a.species)
                .ok_or("missing species")?
                .potential;
            Ok(OutputAtom {
                atomic_number: atomic_number(p.element().trim())?,
                valence_charge: p.z_valence(),
                position_bohr: cell.fractional_to_cartesian_bohr(a.fractional),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let density_basis_override = if let Some(mb) = &config.mixed_basis {
        Some(PlaneWaveBasis::new(
            cell,
            Hartree(4.0 * mb.ecutaug_ry / 2.0),
        )?)
    } else {
        None
    };
    let density_basis = density_basis_override.as_ref().unwrap_or(&prepared.density);
    let wf_cutoff = config.mixed_basis.as_ref().map_or_else(
        || prepared.wavefunctions.cutoff(),
        |mb| Hartree(mb.ecutaug_ry / 2.0),
    );
    let mut fields = Vec::new();
    for q in &v.quantities {
        let data = match q.as_str() {
            "density" => result.density.clone(),
            "hartree" => volumetric::hartree_potential(&result.density, cell)?,
            "electrostatic_potential" => {
                compute_electrostatic_potential(config, prepared, potentials, &result.density)?
            }
            "local_potential" => {
                let positions: Vec<Vec<_>> = potentials
                    .iter()
                    .map(|p| {
                        config
                            .system
                            .atoms
                            .iter()
                            .filter(|a| a.species == p.label)
                            .map(|a| cell.fractional_to_cartesian_bohr(a.fractional))
                            .collect()
                    })
                    .collect();
                let species: Vec<_> = potentials
                    .iter()
                    .zip(&positions)
                    .map(|(p, r)| hamiltonian::Species {
                        potential: p.potential,
                        positions_bohr: r,
                    })
                    .collect();
                let grid = FftGridSpec::new(density_basis, density_basis, Some(dims))?;
                let reciprocal = grid.scatter(&hamiltonian::ionic_local(
                    density_basis,
                    cell.volume_bohr3(),
                    &species,
                )?)?;
                let mut fft = FftPlan3d::new(dims)?;
                let mut ionic = Array3::zeros(dims);
                fft.to_real(&reciprocal, &mut ionic)?;
                let core = dft_physics::density::core_density(
                    density_basis,
                    &grid,
                    cell.volume_bohr3(),
                    &species,
                    &mut fft,
                )?;
                let mut xc_density = Array3::zeros(dims);
                let xc = config.xc.functional.engine().evaluate_with_core(
                    &result.density,
                    core.as_ref(),
                    &mut xc_density,
                    cell,
                    &mut fft,
                )?;
                volumetric::total_local(
                    &ionic.mapv(|z| z.re),
                    &volumetric::hartree_potential(&result.density, cell)?,
                    &xc.potential,
                )?
            }
            "elf" => {
                let bases = result
                    .k_points
                    .iter()
                    .map(|k| PlaneWaveBasis::at_k(cell, wf_cutoff, k.point.fractional))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let coefficients: Vec<Vec<Vec<_>>> = result
                    .k_points
                    .iter()
                    .map(|k| {
                        let m = &k.solution.eigenvectors;
                        (0..m.cols())
                            .map(|j| (0..m.rows()).map(|i| m[(i, j)]).collect())
                            .collect()
                    })
                    .collect();
                let blocks: Vec<_> = bases
                    .iter()
                    .zip(&coefficients)
                    .zip(&result.k_points)
                    .map(|((b, c), k)| volumetric::OrbitalBlock {
                        basis: b,
                        coefficients: c,
                        occupations: &result.occupations,
                        weight: k.point.weight,
                    })
                    .collect();
                volumetric::elf_from_orbitals(&result.density, &blocks, cell)?
            }
            "partial_charge" => {
                let k = result
                    .k_points
                    .get(v.kpoint.unwrap_or(1) - 1)
                    .ok_or("selected k point out of range")?;
                let m = &k.solution.eigenvectors;
                let [first, last] = v.bands.unwrap_or([1, 1]);
                if last > m.cols() {
                    return Err("selected band out of range".into());
                }
                let coefficients: Vec<Vec<_>> = (first - 1..last)
                    .map(|j| (0..m.rows()).map(|i| m[(i, j)]).collect())
                    .collect();
                let basis = PlaneWaveBasis::at_k(cell, wf_cutoff, k.point.fractional)?;
                let grid = FftGridSpec::new(&basis, density_basis, Some(dims))?;
                volumetric::partial_charge(&coefficients, &grid, cell.volume_bohr3())?
            }
            _ => return Err("unknown volumetric quantity".into()),
        };
        fields.push((q, data));
    }
    for (q, data) in fields {
        for f in &v.formats {
            let mut file = BufWriter::new(
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(out.join(output_name(q, f)))?,
            );
            match f.as_str() {
                "cube" => write_cube(&mut file, cell, &atoms, &data, q)?,
                "xsf" => write_xsf(&mut file, cell, &atoms, &data, q)?,
                "vasp" => write_vasp(&mut file, cell, &atoms, &data, q)?,
                "vti" => write_vti(&mut file, cell, &data, q)?,
                _ => return Err("unknown volumetric format".into()),
            }
            file.flush()?;
        }
    }
    Ok(())
}

/// Write density-only volumetric outputs (`"density"`, `"hartree"`, `"electrostatic_potential"`)
/// for finite-temperature and/or collinear-spin runs, where orbital-resolved fields (`elf`,
/// `partial_charge`) are not requested.
///
/// Returns `Ok(Some(phi_qm))` if `"electrostatic_potential"` was computed so callers such as
/// in-memory DFT-CES can reuse it without recomputing the Poisson FFT.
pub fn write_density_only_outputs(
    config: &Config,
    prepared: &PreparedInput,
    potentials: &[SpeciesPotential<'_>],
    total_density: &Array3<f64>,
    out: &Path,
) -> Result<Option<Array3<f64>>> {
    let Some(v) = selection(config) else {
        return Ok(None);
    };
    v.validate()?;
    let cell = &prepared.cell;
    let atoms_opt: Option<Vec<OutputAtom>> = config
        .system
        .atoms
        .iter()
        .map(|a| {
            let p = potentials.iter().find(|p| p.label == a.species)?.potential;
            atomic_number(p.element().trim())
                .ok()
                .map(|atomic_number| OutputAtom {
                    atomic_number,
                    valence_charge: p.z_valence(),
                    position_bohr: cell.fractional_to_cartesian_bohr(a.fractional),
                })
        })
        .collect();
    let atoms = atoms_opt.as_deref().unwrap_or(&[]);
    let mut cached_phi: Option<Array3<f64>> = None;
    let mut fields = Vec::new();
    for q in &v.quantities {
        let data = match q.as_str() {
            "density" => total_density.clone(),
            "hartree" => volumetric::hartree_potential(total_density, cell)?,
            "electrostatic_potential" => {
                let phi =
                    compute_electrostatic_potential(config, prepared, potentials, total_density)?;
                cached_phi = Some(phi.clone());
                phi
            }
            _ => {
                return Err(format!(
                    "volumetric quantity {q:?} is unsupported for finite-temperature/spin runs"
                )
                .into());
            }
        };
        fields.push((q, data));
    }
    for (q, data) in fields {
        for f in &v.formats {
            let mut file = BufWriter::new(
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(out.join(output_name(q, f)))?,
            );
            match f.as_str() {
                "cube" => write_cube(&mut file, cell, atoms, &data, q)?,
                "xsf" => write_xsf(&mut file, cell, atoms, &data, q)?,
                "vasp" => write_vasp(&mut file, cell, atoms, &data, q)?,
                "vti" => write_vti(&mut file, cell, &data, q)?,
                _ => return Err("unknown volumetric format".into()),
            }
            file.flush()?;
        }
    }
    Ok(cached_phi)
}

/// Viewer filename; VASP suffix records the different scalar normalization.
pub fn output_name(quantity: &str, format: &str) -> String {
    let extension = if format == "vasp" {
        match quantity {
            "density" | "partial_charge" => "CHGCAR",
            "elf" => "ELFCAR",
            _ => "LOCPOT",
        }
    } else {
        format
    };
    format!("{quantity}.{extension}")
}

/// VASP visualization layout, from public POSCAR/CHGCAR/LOCPOT/ELFCAR docs.
/// No VASP implementation was consulted. No PAW augmentation/restart payload.
/// Density samples are n[Bohr^-3]*Omega[Bohr^3], potentials eV, ELF dimensionless.
pub fn write_vasp(
    mut w: impl Write,
    cell: &Cell,
    atoms: &[OutputAtom],
    data: &Array3<f64>,
    quantity: &str,
) -> Result<()> {
    validate(data, atoms)?;
    let (scale, units) = match quantity {
        "density" | "partial_charge" => (cell.volume_bohr3(), "density times cell volume"),
        "hartree" | "local_potential" | "electrostatic_potential" => (
            dft_units::from_hartree(1.0, dft_units::EnergyUnit::ElectronVolt),
            "eV",
        ),
        "elf" => (1.0, "dimensionless"),
        _ => return Err("unknown VASP scalar quantity".into()),
    };
    if atoms.is_empty() || data.iter().any(|x| !(x * scale).is_finite()) {
        return Err("VASP output requires atoms and representable scaled values".into());
    }
    writeln!(
        w,
        "rust-dft {quantity}; {units}; valence-only visualization\n1.0"
    )?;
    let a = cell.lattice_columns_bohr();
    let ang = dft_units::BOHR_IN_ANGSTROM;
    for ((x, y), z) in a[0].iter().zip(&a[1]).zip(&a[2]) {
        writeln!(w, "{:.16e} {:.16e} {:.16e}", x * ang, y * ang, z * ang)?;
    }
    // Group atoms by element in first-appearance order, retaining order per group.
    let mut elements = Vec::new();
    for atom in atoms {
        if !elements.contains(&atom.atomic_number) {
            elements.push(atom.atomic_number);
        }
    }
    for &z in &elements {
        write!(w, "{} ", SYMBOLS.split_whitespace().nth(z - 1).unwrap())?;
    }
    writeln!(w)?;
    for &z in &elements {
        write!(
            w,
            "{} ",
            atoms.iter().filter(|a| a.atomic_number == z).count()
        )?;
    }
    writeln!(w, "\nDirect")?;
    for &z in &elements {
        for atom in atoms.iter().filter(|a| a.atomic_number == z) {
            let r = cell.cartesian_bohr_to_fractional(atom.position_bohr);
            writeln!(w, "{:.16e} {:.16e} {:.16e}", r[0], r[1], r[2])?;
        }
    }
    let d = data.shape();
    writeln!(w, "\n{} {} {}", d[0], d[1], d[2])?;
    let mut count = 0;
    for k in 0..d[2] {
        for j in 0..d[1] {
            for i in 0..d[0] {
                write!(w, " {:.16e}", data[[i, j, k]] * scale)?;
                count += 1;
                if count % 5 == 0 {
                    writeln!(w)?;
                }
            }
        }
    }
    writeln!(w)?;
    Ok(())
}

/// ASCII VTK ImageData, point samples with periodic endpoints (N+1 nodes).
/// r = Origin + Direction * diag(Spacing) * index, in Angstrom. Direction is
/// row-major, with columns a_i/|a_i| (not orthogonalized, even for skew cells).
/// Scalar values stay atomic units; no atom geometry in this image-only file.
pub fn write_vti(mut w: impl Write, cell: &Cell, data: &Array3<f64>, quantity: &str) -> Result<()> {
    validate(data, &[])?;
    let units = match quantity {
        "density" => "electrons_per_bohr3",
        "partial_charge" => "per_bohr3",
        "hartree" | "local_potential" => "hartree",
        "electrostatic_potential" => "hartree_per_e",
        "elf" => "dimensionless",
        _ => return Err("unknown VTI scalar quantity".into()),
    };
    let d = data.shape();
    let a = cell.lattice_columns_bohr();
    let lengths: [f64; 3] =
        std::array::from_fn(|axis| a[0][axis].hypot(a[1][axis]).hypot(a[2][axis]));
    let spacing: [f64; 3] =
        std::array::from_fn(|i| lengths[i] * dft_units::BOHR_IN_ANGSTROM / d[i] as f64);
    if lengths
        .iter()
        .chain(&spacing)
        .any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err("unrepresentable VTI spacing".into());
    }
    let extent = format!("0 {} 0 {} 0 {}", d[0], d[1], d[2]);
    writeln!(
        w,
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\">"
    )?;
    write!(
        w,
        "<ImageData WholeExtent=\"{extent}\" Origin=\"0 0 0\" Spacing=\"{:.16e} {:.16e} {:.16e}\" Direction=\"",
        spacing[0], spacing[1], spacing[2]
    )?;
    for row in a {
        for (value, length) in row.iter().zip(lengths) {
            write!(w, "{:.16e} ", value / length)?;
        }
    }
    let name = format!("{quantity}_{units}");
    writeln!(
        w,
        "\">\n<Piece Extent=\"{extent}\">\n<PointData Scalars=\"{name}\">\n<DataArray type=\"Float64\" Name=\"{name}\" NumberOfComponents=\"1\" format=\"ascii\">"
    )?;
    for k in 0..=d[2] {
        for j in 0..=d[1] {
            for i in 0..=d[0] {
                writeln!(w, "{:.16e}", data[[i % d[0], j % d[1], k % d[2]]])?;
            }
        }
    }
    writeln!(
        w,
        "</DataArray>\n</PointData>\n<CellData/>\n</Piece>\n</ImageData>\n</VTKFile>"
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn skew_cell() -> Cell {
        Cell::from_user_rows_bohr([[5.1, 0.3, -0.2], [0.7, 4.8, 0.4], [-0.1, 0.6, 5.5]]).unwrap()
    }

    fn temp_cube_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "baandi-cube-test-{}-{tag}.cube",
            std::process::id()
        ))
    }

    #[test]
    fn read_cube_round_trip_on_skew_triclinic_cell() {
        let cell = skew_cell();
        let dims = [3, 4, 5];
        let atoms = vec![
            OutputAtom {
                atomic_number: 14,
                valence_charge: 4.0,
                position_bohr: cell.fractional_to_cartesian_bohr([0.1, 0.2, 0.3]),
            },
            OutputAtom {
                atomic_number: 8,
                valence_charge: 6.0,
                position_bohr: cell.fractional_to_cartesian_bohr([0.6, 0.4, 0.7]),
            },
        ];
        let data = Array3::from_shape_fn(dims, |(i, j, k)| {
            ((i as f64 + 0.25) * 1.7 - (j as f64) * 0.8 + (k as f64) * 0.31) * 0.123_456_789_012_3
        });

        let mut buf = Vec::new();
        write_cube(&mut buf, &cell, &atoms, &data, "skew_roundtrip").unwrap();
        let path = temp_cube_path("skew_roundtrip");
        fs::write(&path, &buf).unwrap();

        let parsed = read_cube(&path, &cell, dims).unwrap();
        fs::remove_file(&path).unwrap();

        assert_eq!(parsed.len(), data.len());
        let max_err = parsed
            .iter()
            .zip(data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1.0e-15,
            "skew triclinic cube round-trip error {max_err:e} >= 1e-15"
        );
    }

    #[test]
    fn read_cube_rejects_invalid_headers_and_payloads() {
        let cell = skew_cell();
        let dims = [2, 3, 2];
        let atoms = vec![OutputAtom {
            atomic_number: 1,
            valence_charge: 1.0,
            position_bohr: [0.5, 0.5, 0.5],
        }];
        let data = Array3::from_shape_fn(dims, |(i, j, k)| (i * 6 + j * 2 + k) as f64 * 0.1);
        let mut valid_buf = Vec::new();
        write_cube(&mut valid_buf, &cell, &atoms, &data, "valid").unwrap();
        let valid = String::from_utf8(valid_buf).unwrap();

        let write_and_read =
            |tag: &str, content: &str, check_cell: &Cell, check_dims: [usize; 3]| {
                let path = temp_cube_path(tag);
                fs::write(&path, content).unwrap();
                let res = read_cube(&path, check_cell, check_dims);
                let _ = fs::remove_file(&path);
                res
            };

        // 1. Wrong dims.
        let err = write_and_read("wrong_dims", &valid, &cell, [2, 3, 3]).unwrap_err();
        assert!(err.contains("grid dimensions"), "unexpected err: {err}");

        // 2. Wrong cell.
        let other_cell =
            Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
        let err = write_and_read("wrong_cell", &valid, &other_cell, dims).unwrap_err();
        assert!(err.contains("cell vector"), "unexpected err: {err}");

        // 3. Nonzero origin (> 1e-10).
        let bad_origin = valid.replacen("1 0.0 0.0 0.0", "1 1.0e-8 0.0 0.0", 1);
        let err = write_and_read("bad_origin", &bad_origin, &cell, dims).unwrap_err();
        assert!(err.contains("origin"), "unexpected err: {err}");

        // 4. Orbital cube (natoms < 0).
        let orbital = valid.replacen("1 0.0 0.0 0.0", "-1 0.0 0.0 0.0", 1);
        let err = write_and_read("orbital", &orbital, &cell, dims).unwrap_err();
        assert!(err.contains("orbital"), "unexpected err: {err}");

        // 5. Angstrom / negative voxel count.
        let mut lines: Vec<String> = valid.lines().map(ToOwned::to_owned).collect();
        lines[3] = format!("-{}", lines[3]);
        let angstrom = lines.join("\n") + "\n";
        let err = write_and_read("angstrom", &angstrom, &cell, dims).unwrap_err();
        assert!(err.contains("Angstrom"), "unexpected err: {err}");

        // 6. Non-finite sample value.
        let nonfinite = valid.replacen("0.0000000000000000e0", "NaN", 1);
        let err = write_and_read("nonfinite", &nonfinite, &cell, dims).unwrap_err();
        assert!(err.contains("nonfinite"), "unexpected err: {err}");

        // 7. Truncated payload.
        let mut trunc_lines: Vec<String> = valid
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(ToOwned::to_owned)
            .collect();
        trunc_lines.pop();
        let truncated = trunc_lines.join("\n") + "\n";
        let err = write_and_read("truncated", &truncated, &cell, dims).unwrap_err();
        assert!(err.contains("sample count"), "unexpected err: {err}");

        // 8. Extra trailing scalar sample.
        let extra = format!("{valid} 1.0\n");
        let err = write_and_read("extra", &extra, &cell, dims).unwrap_err();
        assert!(err.contains("sample count"), "unexpected err: {err}");
    }
}
