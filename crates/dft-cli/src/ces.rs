//! DFT-CES and DFT-CES2 outer-loop driver (`baandi ces`,
//! ADRs 0064 & 0068).
//!
//! # Method references
//! Reproduces the published mean-field QM↔MD grid coupling order, Cloud-In-Cell (CIC) charge
//! gridding, DFT-CES2 induced-dipole polarization (`alpha_b`, `rho_bound = -div P`), Pauli
//! repulsion (`a_b`, `sigma_b = ((2/pi)^(1/2) * alpha_b / 3)^(1/3)`), TIP4P virtual M-site
//! electrostatics with exact variational chain-rule force redistribution, slab dipole correction
//! (`dipc2`), QM–MM Becke–Johnson damped `C6` dispersion (`bjdisp`), sign/unit conversions, and
//! double-counting-free energy accounting of:
//! - H.-K. Lim, H. Lee, H. Kim, *J. Chem. Theory Comput.* **2016**, 12(10), 5088–5099
//!   (`doi:10.1021/acs.jctc.6b00469`; repo `SeungJay/DFT-CES` `main` @ `08f2242106c0eb4af90c40228c1c986b27353b3e`).
//! - T. Jang, S.-J. Shin, H.-K. Lim, W. A. Goddard III, H. Kim, *JACS Au* **2025**, 5(4),
//!   2047–2058 (`doi:10.1021/jacsau.5c00176`; repo `dft-ces/dft-ces2` `main` @ `71b163934b0ba4218f7425fb406e86652504e76d`).
//!
//! The MD backend uses `fix external pf/callback` from upstream `liblammps`,
//! loaded at runtime by [`dft_lammps::LoadedLammps`].

use crate::{
    config::{
        CesConfig, CesModeInput, Config, LammpsMdConfig, LammpsSessionModeInput,
        LammpsWorkingDirInput,
    },
    run::{
        CesInMemoryRunOptions,
        volumetric_out::{self, OutputAtom},
    },
};
use dft_geometry::Cell;
use dft_lammps::{
    LammpsMpiMode, LammpsSession, LammpsUnitSystem, LoadedLammps, LoadedLammpsInfo, MpiContext,
    ResolveRequest, detect_mpi_launcher_world_size, validate_script_safe_for_clear_reuse,
};
use dft_physics::{
    ces::{
        BjDispersionPair, CesEnergyLedger, CesGridUnit, CesMode, CesScalarGrid, MmGridExchange,
        PauliSpeciesParams, QmGridExchange, Tip4pGeometry, accumulate_cic_in_place,
        apply_slab_dipole_correction, bound_charge_from_polarization,
        build_ces2_mm_pauli_potential, compute_electric_field_fd_grids,
        evaluate_bj_dispersion_qm_mm, gaussian_convolve_grid, mix_grid_linear,
        sample_grid_trilinear_and_gradient,
    },
    data::Array3,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
    time::Instant,
};

/// Transport used to pass 3D scalar grids (`phi_QM`, `n_QM`, `<rho_MM>`, `V_Pauli`) across the
/// QM↔MM boundary inside `baandi ces`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CesGridExchangeMode {
    /// Default: pass typed, metadata-validated grids directly in memory (`QmGridExchange` /
    /// `MmGridExchange`, zero CUBE reads during the loop); CUBE files remain written strictly as
    /// verification and visualization outputs.
    #[default]
    InMemory,
    /// Control group (`#106` path): stage and read back `.cube` files across every QM↔MM boundary.
    CubeFile,
}

impl CesGridExchangeMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InMemory => "in_memory",
            Self::CubeFile => "cube_file",
        }
    }

    fn resolve(override_mode: Option<Self>) -> Result<Self, Box<dyn std::error::Error>> {
        if let Some(m) = override_mode {
            return Ok(m);
        }
        match dft_numerics::switches::os(dft_numerics::switches::Id::CES_EXCHANGE) {
            Some(raw) => match raw
                .to_str()
                .ok_or_else(|| {
                    format!(
                        "failed to read BAANDI_CES_EXCHANGE: {}",
                        std::env::VarError::NotUnicode(raw.to_owned())
                    )
                })?
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "memory" | "in_memory" | "in-memory" => Ok(Self::InMemory),
                "cube" | "cube_file" | "cube-file" | "file" => Ok(Self::CubeFile),
                other => Err(format!(
                    "invalid BAANDI_CES_EXCHANGE='{other}' (expected 'memory' or 'cube')"
                )
                .into()),
            },
            None => Ok(Self::InMemory),
        }
    }
}

/// Lifecycle policy for `LammpsSession` across outer DFT-CES iterations.
///
/// Opening a fresh `LammpsSession` on every outer iteration (`FreshPerIteration`) is the safe
/// default because upstream LAMMPS `clear` preserves script-level `variable` definitions.
/// Deterministic session reuse (`ReuseResetInitialState`) is an explicit opt-in guarded by BOTH
/// static lexical/nested-command auditing (`validate_script_safe_for_clear_reuse`) AND live
/// runtime `info variables` auditing (`LammpsSession::assert_no_live_variables`), and never mixes
/// warm MD continuation into the reset path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CesLammpsSessionMode {
    /// Default: open and close a fresh `LammpsSession` on every outer iteration.
    #[default]
    FreshPerIteration,
    /// Explicit opt-in: reuse one `LammpsSession` via LAMMPS `clear` + validated script replay.
    ReuseResetInitialState,
}

impl CesLammpsSessionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FreshPerIteration => "fresh_per_iteration",
            Self::ReuseResetInitialState => "reuse_reset_initial_state",
        }
    }

    fn resolve(override_mode: Option<Self>, config_mode: LammpsSessionModeInput) -> Self {
        if let Some(m) = override_mode {
            return m;
        }
        match config_mode {
            LammpsSessionModeInput::Fresh => Self::FreshPerIteration,
            LammpsSessionModeInput::ReuseReset => Self::ReuseResetInitialState,
        }
    }
}

/// Separated walltime components (seconds) for a single CES iteration or full run.
#[derive(Debug, Clone, Copy, Default)]
pub struct CesWalltimeBreakdown {
    pub session_setup_s: f64,
    pub file_io_s: f64,
    pub qm_s: f64,
    pub md_s: f64,
    pub total_walltime_s: f64,
}

/// Options controlling a `baandi ces` invocation.
#[derive(Debug, Clone)]
pub struct CesRunOptions<'a> {
    pub input: &'a Path,
    pub external_config: Option<&'a Path>,
    pub output_dir_override: Option<&'a Path>,
    /// Override `~/.baandi.conf` (used by tests; `None` uses default `HOME/.baandi.conf`).
    pub user_config_override: Option<&'a Path>,
    /// Override BAANDI managed cache directory (used by tests; `None` uses default cache).
    pub cache_dir_override: Option<&'a Path>,
    /// Optional explicit grid exchange mode override (falls back to `BAANDI_CES_EXCHANGE` / default `InMemory`).
    pub exchange_mode_override: Option<CesGridExchangeMode>,
    /// Optional explicit LAMMPS session lifecycle override (falls back to `[md.lammps].session_mode` / default `FreshPerIteration`).
    pub session_mode_override: Option<CesLammpsSessionMode>,
}

/// Summary returned by [`execute`] after writing `results.json` and `ces_results.json`.
#[derive(Debug, Clone)]
pub struct CesRunSummary {
    pub output_dir: PathBuf,
    pub converged: bool,
    pub iterations: usize,
    pub mode: CesModeInput,
    pub lammps: LoadedLammpsInfo,
    pub final_energies: CesEnergyLedger,
    pub e_disp_qm_mm_ha: f64,
    pub exchange_mode: CesGridExchangeMode,
    pub session_mode: CesLammpsSessionMode,
    pub mpi_rank: i32,
    pub mpi_ranks: i32,
    pub session_opens: usize,
    pub session_resets: usize,
    pub cube_reads: usize,
    pub timings: CesWalltimeBreakdown,
}

/// RAII guard that switches the process working directory to the LAMMPS script's parent directory
/// during LAMMPS script setup and MD execution, so relative paths inside the script (such as
/// `read_data water_tip4p.data` or `include ...`) resolve next to `input_script` regardless of
/// where `baandi ces` was invoked. Unconditionally restores the caller's working directory on drop.
struct CurrentDirGuard {
    prev: PathBuf,
}

impl CurrentDirGuard {
    fn enter(dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let prev = std::env::current_dir()?;
        std::env::set_current_dir(dir).map_err(|e| {
            format!(
                "cannot switch working directory to LAMMPS script directory '{}': {e}",
                dir.display()
            )
        })?;
        Ok(Self { prev })
    }
}

impl Drop for CurrentDirGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.prev);
    }
}

fn base_dir_of(path: &Path) -> PathBuf {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    abs.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn rebase_path_str(raw: &str, base: &Path) -> String {
    let p = Path::new(raw);
    if p.is_absolute() {
        raw.to_owned()
    } else {
        base.join(p).to_string_lossy().into_owned()
    }
}

/// Build a self-contained iteration QM TOML from the user's original input TOML, rebasing
/// relative paths (`pseudopotentials`, `structure.file`) against `orig_base_dir`, stripping
/// `[md]`/`[ces]`, enabling `density` + `electrostatic_potential` cube exports, and optionally
/// injecting `[embedding]` `rho_mm_cube` / `v_pauli_cube` and updated QM fractional coordinates.
fn write_iteration_qm_toml(
    orig_toml_text: &str,
    orig_base_dir: &Path,
    qm_toml_path: &Path,
    rho_mm_cube: Option<&Path>,
    v_pauli_cube: Option<&Path>,
    updated_qm_frac: Option<&[[f64; 3]]>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut doc: toml::Value = toml::from_str(orig_toml_text)?;
    let root = doc
        .as_table_mut()
        .ok_or("input TOML root must be a table")?;

    root.remove("md");
    root.remove("ces");
    root.remove("task");

    if let Some(pp) = root
        .get_mut("pseudopotentials")
        .and_then(toml::Value::as_table_mut)
    {
        for (k, v) in pp.iter_mut() {
            if let Some(s) = v.as_str()
                && (k == "dir" || !s.is_empty())
            {
                *v = toml::Value::String(rebase_path_str(s, orig_base_dir));
            }
        }
    }
    if let Some(st) = root
        .get_mut("structure")
        .and_then(toml::Value::as_table_mut)
        && let Some(file_val) = st.get_mut("file")
        && let Some(s) = file_val.as_str()
    {
        *file_val = toml::Value::String(rebase_path_str(s, orig_base_dir));
    }

    if let Some(fracs) = updated_qm_frac {
        if let Some(atoms) = root
            .get_mut("system")
            .and_then(toml::Value::as_table_mut)
            .and_then(|s| s.get_mut("atoms"))
            .and_then(toml::Value::as_array_mut)
            && atoms.len() == fracs.len()
        {
            for (atom_val, frac) in atoms.iter_mut().zip(fracs.iter()) {
                if let Some(tbl) = atom_val.as_table_mut() {
                    tbl.insert(
                        "fractional".into(),
                        toml::Value::Array(vec![
                            toml::Value::Float(frac[0]),
                            toml::Value::Float(frac[1]),
                            toml::Value::Float(frac[2]),
                        ]),
                    );
                }
            }
        } else if let Some(st) = root
            .get_mut("structure")
            .and_then(toml::Value::as_table_mut)
            && let Some(atoms_str) = st.get("atoms").and_then(toml::Value::as_str)
        {
            let non_empty: Vec<&str> = atoms_str
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .collect();
            if non_empty.len() == fracs.len() {
                let mut rebuilt = String::new();
                for (line, frac) in non_empty.iter().zip(fracs.iter()) {
                    let mut parts = line.split_whitespace();
                    if let Some(species) = parts.next() {
                        let tail: Vec<&str> = parts.skip(3).collect();
                        rebuilt.push_str(&format!(
                            "{species} {:.16} {:.16} {:.16}",
                            frac[0], frac[1], frac[2]
                        ));
                        for extra in tail {
                            rebuilt.push(' ');
                            rebuilt.push_str(extra);
                        }
                        rebuilt.push('\n');
                    }
                }
                st.insert(
                    "coordinates".into(),
                    toml::Value::String("fractional".into()),
                );
                st.insert("atoms".into(), toml::Value::String(rebuilt));
            }
        }
    }

    let output_tbl = root
        .entry("output")
        .or_insert_with(|| toml::Value::Table(toml::map::Map::new()))
        .as_table_mut()
        .ok_or("[output] must be a table")?;
    output_tbl.remove("directory");
    let vol_tbl = output_tbl
        .entry("volumetric")
        .or_insert_with(|| toml::Value::Table(toml::map::Map::new()))
        .as_table_mut()
        .ok_or("[output.volumetric] must be a table")?;
    vol_tbl.insert(
        "quantities".into(),
        toml::Value::Array(vec![
            toml::Value::String("density".into()),
            toml::Value::String("electrostatic_potential".into()),
        ]),
    );
    vol_tbl.insert(
        "formats".into(),
        toml::Value::Array(vec![toml::Value::String("cube".into())]),
    );

    if rho_mm_cube.is_some() || v_pauli_cube.is_some() {
        let emb_tbl = root
            .entry("embedding")
            .or_insert_with(|| toml::Value::Table(toml::map::Map::new()))
            .as_table_mut()
            .ok_or("[embedding] must be a table")?;
        if let Some(p) = rho_mm_cube {
            emb_tbl.insert(
                "rho_mm_cube".into(),
                toml::Value::String(p.to_string_lossy().into_owned()),
            );
        }
        if let Some(p) = v_pauli_cube {
            emb_tbl.insert(
                "v_pauli_cube".into(),
                toml::Value::String(p.to_string_lossy().into_owned()),
            );
        }
    } else {
        root.remove("embedding");
    }

    if let Some(parent) = qm_toml_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(qm_toml_path, toml::to_string_pretty(&doc)?)?;
    Ok(())
}

fn write_flat_cube(
    path: &Path,
    cell: &Cell,
    atoms: &[OutputAtom],
    dims: [usize; 3],
    values: &[f64],
    label: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let arr = Array3::from_shape_vec((dims[0], dims[1], dims[2]), values.to_vec())?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = fs::File::create(path)?;
    volumetric_out::write_cube(BufWriter::new(f), cell, atoms, &arr, label)?;
    Ok(())
}

fn resolve_pauli_species(
    lmp_cfg: &LammpsMdConfig,
    ces_cfg: &CesConfig,
) -> Result<BTreeMap<i32, PauliSpeciesParams>, Box<dyn std::error::Error>> {
    let mut custom: BTreeMap<String, PauliSpeciesParams> = BTreeMap::new();
    for sp in &ces_cfg.pauli_species {
        let params = PauliSpeciesParams {
            symbol: sp.symbol.clone(),
            repulsion_a_ha_bohr3: sp.repulsion_a_au,
            polarizability_alpha_bohr3: sp.polarizability_alpha_bohr3,
        };
        params.validate()?;
        custom.insert(sp.symbol.clone(), params);
    }

    let mut by_type = BTreeMap::new();
    for (type_str, symbol) in &lmp_cfg.species_types {
        let type_id: i32 = type_str.parse()?;
        let params = if let Some(c) = custom.get(symbol) {
            c.clone()
        } else if let Some(d) = PauliSpeciesParams::published_ces2_defaults(symbol) {
            d
        } else {
            return Err(format!(
                "no published DFT-CES2 Pauli/polarizability parameters for species '{symbol}' \
                 (LAMMPS type {type_id}); provide an entry in [ces].pauli_species"
            )
            .into());
        };
        by_type.insert(type_id, params);
    }
    Ok(by_type)
}

#[derive(Debug, Clone)]
struct SampledForceSummary {
    atom_count: usize,
    max_norm_ha_bohr: f64,
    sum_ha_bohr: [f64; 3],
    sha256: String,
}

fn sha256_f64_slice(values: &[f64]) -> String {
    let mut hasher = Sha256::new();
    for &v in values {
        hasher.update(v.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn summarize_forces_by_atom_id(ids: &[i64], forces_ha_bohr: &[[f64; 3]]) -> SampledForceSummary {
    let mut rows: Vec<(i64, [f64; 3])> = ids
        .iter()
        .copied()
        .zip(forces_ha_bohr.iter().copied())
        .collect();
    rows.sort_unstable_by_key(|(id, _)| *id);
    let mut hasher = Sha256::new();
    let mut max_norm = 0.0_f64;
    let mut sum = [0.0_f64; 3];
    for (id, f) in &rows {
        hasher.update(id.to_le_bytes());
        for (a, &comp) in f.iter().enumerate() {
            hasher.update(comp.to_le_bytes());
            sum[a] += comp;
        }
        let norm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        if norm > max_norm {
            max_norm = norm;
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    SampledForceSummary {
        atom_count: rows.len(),
        max_norm_ha_bohr: max_norm,
        sum_ha_bohr: sum,
        sha256: hex,
    }
}

struct MdSampleOutput {
    mm_grids: MmGridExchange,
    e_mm_total_ha: f64,
    e_mm_grid_ha: f64,
    e_disp_qm_mm_ha: f64,
    f_disp_qm_ha_bohr: Vec<[f64; 3]>,
    raw_slab_dipole: Option<f64>,
    samples_collected: usize,
    sampled_timesteps: Vec<i64>,
    first_sample_forces: Option<SampledForceSummary>,
    last_sample_forces: Option<SampledForceSummary>,
    session_setup_s: f64,
    md_s: f64,
    session_opened: bool,
    session_reset: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_lammps_md_step(
    lammps: &LoadedLammps,
    mpi: MpiContext,
    persistent_session: &mut Option<LammpsSession>,
    session_mode: CesLammpsSessionMode,
    cached_script: Option<(&Path, &str)>,
    lmp_cfg: &LammpsMdConfig,
    ces_cfg: &CesConfig,
    cell: &Cell,
    dims: [usize; 3],
    qm_species: &[String],
    qm_positions_bohr: &[[f64; 3]],
    qm_grids: &QmGridExchange,
    species_map: &BTreeMap<i32, PauliSpeciesParams>,
) -> Result<MdSampleOutput, Box<dyn std::error::Error>> {
    // Fail closed if QM→MM grid metadata (unit, cell, origin, dims, axis order) does not match.
    qm_grids.validate(cell, dims)?;
    let phi_qm_ha_per_e = qm_grids.phi_qm.values.as_slice();
    let n_qm_bohr3 = qm_grids.n_qm.values.as_slice();

    let md_pre_clock = Instant::now();
    let mode = ces_cfg.mode.to_physics_mode();
    let units: LammpsUnitSystem = lmp_cfg.units.to_lammps_units();
    let inv_len_to_bohr = 1.0 / units.bohr_to_length();
    let ha_to_e = units.hartree_to_energy();
    let e_to_ha = 1.0 / ha_to_e;
    let ha_bohr_to_f = units.hartree_per_bohr_to_force();

    let n_total = dims[0] * dims[1] * dims[2];
    let voxel_vol = cell.volume_bohr3() / (n_total as f64);

    let tip4p_setup = lmp_cfg.tip4p.as_ref().map(|t| {
        (
            t.oxygen_type,
            t.hydrogen_type,
            Tip4pGeometry {
                bond_length_bohr: t.bond_length_bohr,
                angle_deg: t.angle_deg,
                om_distance_bohr: t.om_distance_bohr,
            },
        )
    });

    // Build `(qm_species, mm_type) -> BjDispersionPair` lookup for fast MD callback evaluation.
    let mut bj_map: HashMap<(String, i32), BjDispersionPair> = HashMap::new();
    for bj in &ces_cfg.bj_dispersion {
        bj_map.insert(
            (bj.qm_species.clone(), bj.mm_type),
            BjDispersionPair {
                c6_ha_bohr6: bj.c6_au,
                r0_bohr: bj.r0_bohr,
                cutoff_bohr: bj.cutoff_bohr,
                shift_cutoff: bj.shift_cutoff,
            },
        );
    }

    // Precompute DFT-CES2 QM grids once before launching MD steps.
    let mut blurred_qm_by_type: BTreeMap<i32, (PauliSpeciesParams, Vec<f64>)> = BTreeMap::new();
    let mut e_field_fd_qm_grid: Option<[Vec<f64>; 3]> = None;
    if mode == CesMode::DftCes2 {
        for (&type_id, params) in species_map {
            let blurred =
                gaussian_convolve_grid(n_qm_bohr3, dims, cell, params.pauli_radius_bohr())?;
            blurred_qm_by_type.insert(type_id, (params.clone(), blurred));
        }
        if ces_cfg.enable_induction && !species_map.is_empty() {
            // Central-FD electric field `E_FD = -grad_FD(phi_QM)` is the exact discrete adjoint
            // of central-FD `bound_charge_from_polarization` (`-div_FD(P)`), ensuring machine-
            // precision equality between `int phi_QM * rho_bound dV` and `U_ind` at fixed `phi_QM`
            // when `charge_smearing_bohr == 0.0` (post-hoc smearing on `rho_mm` alone introduces a
            // smearing-dependent difference).
            e_field_fd_qm_grid = Some(compute_electric_field_fd_grids(
                phi_qm_ha_per_e,
                dims,
                cell,
            )?);
        }
    }
    let mut md_s = md_pre_clock.elapsed().as_secs_f64();

    // Acquire a fresh LAMMPS session (default, serial + multi-rank MPI) or deterministically reset
    // a reused session (opt-in `reuse_reset`, restricted to serial `liblammps`, guarded by static
    // nested-command auditing + live runtime `info variables` audit). Respect
    // `[md.lammps].working_dir` (`"cwd"` default vs `"script_dir"`).
    //
    // Under multi-rank MPI, agree on `chdir` success/failure BEFORE any rank enters collective
    // `lammps.open_session(...)`, and agree on `open_session`, `commands_string`, and `get_natoms`
    // separately so a single-rank preparation failure can never leave peer ranks waiting inside
    // LAMMPS initialization.
    let setup_clock = Instant::now();
    let cwd_res = match (lmp_cfg.working_dir, cached_script) {
        (LammpsWorkingDirInput::ScriptDir, Some((script_dir, _))) => {
            CurrentDirGuard::enter(script_dir).map(Some)
        }
        _ => Ok(None),
    };
    let _cwd_guard = sync_all_ranks_result(mpi, "LAMMPS working directory setup", cwd_res)?;

    let can_reuse = session_mode == CesLammpsSessionMode::ReuseResetInitialState
        && cached_script.is_some()
        && !mpi.is_parallel();
    let mut session_opened = false;
    let mut session_reset = false;
    let mut owned_fresh_session: Option<LammpsSession> = None;

    let session: &mut LammpsSession = if can_reuse {
        let (_, script) = cached_script.expect("checked Some");
        if let Some(existing) = persistent_session.as_mut() {
            existing.reset_to_initial_state(&lmp_cfg.fix_id, script)?;
            session_reset = true;
            existing
        } else {
            let mut fresh = lammps.open_session(&["-log", "none", "-screen", "none"])?;
            session_opened = true;
            fresh.commands_string(script)?;
            fresh.assert_no_live_variables()?;
            persistent_session.insert(fresh)
        }
    } else {
        let session_res = lammps
            .open_session(&["-log", "none", "-screen", "none"])
            .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) });
        let mut fresh = sync_all_ranks_result(mpi, "LAMMPS session open", session_res)?;
        session_opened = true;
        if let Some((_, script)) = cached_script {
            let script_res = fresh
                .commands_string(script)
                .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) });
            sync_all_ranks_result(mpi, "LAMMPS input script execution", script_res)?;
        }
        owned_fresh_session.insert(fresh)
    };
    let natoms_res = if mpi.is_parallel() {
        session
            .get_natoms()
            .map(Some)
            .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) })
    } else {
        Ok(None)
    };
    let expected_natoms = sync_all_ranks_result(mpi, "LAMMPS atom count query", natoms_res)?;
    let mut session_setup_s = setup_clock.elapsed().as_secs_f64();

    struct AccumState {
        rho_perm: Vec<f64>,
        pol: [Vec<f64>; 3],
        species: BTreeMap<i32, Vec<f64>>,
        f_disp_qm: Vec<[f64; 3]>,
        sum_e_grid_ha: f64,
        sum_e_disp_ha: f64,
        samples: usize,
        first_sample_forces: Option<SampledForceSummary>,
        last_sample_forces: Option<SampledForceSummary>,
        mpi_error: Option<String>,
    }
    let mut accum = AccumState {
        rho_perm: vec![0.0_f64; n_total],
        pol: [
            vec![0.0_f64; n_total],
            vec![0.0_f64; n_total],
            vec![0.0_f64; n_total],
        ],
        species: species_map
            .keys()
            .map(|&tid| (tid, vec![0.0_f64; n_total]))
            .collect(),
        f_disp_qm: vec![[0.0_f64; 3]; qm_positions_bohr.len()],
        sum_e_grid_ha: 0.0,
        sum_e_disp_ha: 0.0,
        samples: 0,
        first_sample_forces: None,
        last_sample_forces: None,
        mpi_error: None,
    };

    let inv_voxel_super = 1.0 / (voxel_vol * (lmp_cfg.supercell_factor as f64));
    let mut id_to_local: HashMap<i64, usize> = HashMap::new();
    let mut global_tip4p_pos: HashMap<i64, [f64; 3]> = HashMap::new();
    let mut global_tip4p_type: HashMap<i64, i32> = HashMap::new();
    let mut mm_pos_bohr_buf: Vec<[f64; 3]> = Vec::new();
    let mut f_step_ha_bohr: Vec<[f64; 3]> = Vec::new();
    let mut remote_tip4p_h_ids: Vec<i64> = Vec::new();
    let mut remote_tip4p_h_forces: Vec<f64> = Vec::new();

    let mut evaluate_step = |view: &mut dft_lammps::StepCallbackView<'_>,
                             do_sample: bool,
                             acc: &mut AccumState|
     -> f64 {
        if let Some(err_msg) = view.input_error
            && acc.mpi_error.is_none()
        {
            acc.mpi_error = Some(format!(
                "MPI rank {} LAMMPS callback input error at timestep {}: {err_msg}",
                mpi.rank(),
                view.timestep
            ));
        }

        // Collective error check on EVERY callback step: if ANY rank encountered an FFI callback
        // input error or prior callback failure, ALL ranks decide to abort together before
        // entering any per-step TIP4P/energy/force collective.
        if mpi.is_parallel() {
            let local_err = i64::from(acc.mpi_error.is_some());
            match mpi.allreduce_max_i64(local_err) {
                Ok(any_err) if any_err != 0 => {
                    if acc.mpi_error.is_none() {
                        acc.mpi_error = Some(format!(
                            "another MPI rank encountered an MD callback error at timestep {}; terminating rank {} cleanly",
                            view.timestep,
                            mpi.rank()
                        ));
                    }
                    *view.callback_error = acc.mpi_error.clone();
                    return 0.0;
                }
                Err(e) => {
                    if acc.mpi_error.is_none() {
                        acc.mpi_error =
                            Some(format!("MPI callback error-sync allreduce failed: {e}"));
                    }
                    *view.callback_error = acc.mpi_error.clone();
                    return 0.0;
                }
                Ok(_) => {}
            }
        } else if acc.mpi_error.is_some() {
            *view.callback_error = acc.mpi_error.clone();
            return 0.0;
        }

        let n = view.positions.len();
        mm_pos_bohr_buf.clear();
        mm_pos_bohr_buf.reserve(n);
        for p in view.positions {
            mm_pos_bohr_buf.push([
                p[0] * inv_len_to_bohr,
                p[1] * inv_len_to_bohr,
                p[2] * inv_len_to_bohr,
            ]);
        }
        f_step_ha_bohr.clear();
        f_step_ha_bohr.resize(n, [0.0; 3]);

        if tip4p_setup.is_some() {
            id_to_local.clear();
            for (idx, &id) in view.ids.iter().enumerate() {
                id_to_local.insert(id, idx);
            }
            // Under multi-rank MPI, a TIP4P water molecule (O, H1=O+1, H2=O+2) can straddle
            // subdomain boundaries. Gather TIP4P atom positions/types once per step so every
            // O-owning rank computes exact M-site geometry and routes H forces back by atom ID.
            if mpi.is_parallel()
                && let Some((o_type, h_type, _)) = tip4p_setup
            {
                let mut local_ids = Vec::new();
                let mut local_types = Vec::new();
                let mut local_pos = Vec::new();
                for ((&id, &t), pos) in view
                    .ids
                    .iter()
                    .zip(view.types.iter())
                    .zip(mm_pos_bohr_buf.iter())
                {
                    if t == o_type || t == h_type {
                        local_ids.push(id);
                        local_types.push(i64::from(t));
                        local_pos.extend_from_slice(pos);
                    }
                }
                match (
                    mpi.allgatherv_i64(&local_ids),
                    mpi.allgatherv_i64(&local_types),
                    mpi.allgatherv_f64(&local_pos),
                ) {
                    (Ok(all_ids), Ok(all_types), Ok(all_pos)) => {
                        global_tip4p_pos.clear();
                        global_tip4p_type.clear();
                        for (idx, &id) in all_ids.iter().enumerate() {
                            global_tip4p_type.insert(id, all_types[idx] as i32);
                            global_tip4p_pos.insert(
                                id,
                                [all_pos[3 * idx], all_pos[3 * idx + 1], all_pos[3 * idx + 2]],
                            );
                        }
                    }
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        if acc.mpi_error.is_none() {
                            acc.mpi_error = Some(format!("MPI TIP4P position gather failed: {e}"));
                        }
                    }
                }
                remote_tip4p_h_ids.clear();
                remote_tip4p_h_forces.clear();
            }
        }

        let mut total_u_ha = 0.0_f64;
        for i in 0..n {
            let pos_o = mm_pos_bohr_buf[i];
            let frac_o = cell.cartesian_bohr_to_fractional(pos_o);
            let q = view.charges[i];
            let atom_type = view.types[i];

            // Check whether atom `i` is a TIP4P oxygen with bonded H1 = id+1, H2 = id+2.
            let tip4p_match = tip4p_setup.and_then(|(o_type, h_type, geom)| {
                if atom_type != o_type {
                    return None;
                }
                let id_o = *view.ids.get(i)?;
                let h1_id = id_o + 1;
                let h2_id = id_o + 2;
                let h1_local = id_to_local.get(&h1_id).copied();
                let h2_local = id_to_local.get(&h2_id).copied();
                let (h1_type, h1_pos) = if let Some(idx) = h1_local {
                    (view.types[idx], mm_pos_bohr_buf[idx])
                } else if mpi.is_parallel() {
                    (
                        *global_tip4p_type.get(&h1_id)?,
                        *global_tip4p_pos.get(&h1_id)?,
                    )
                } else {
                    return None;
                };
                let (h2_type, h2_pos) = if let Some(idx) = h2_local {
                    (view.types[idx], mm_pos_bohr_buf[idx])
                } else if mpi.is_parallel() {
                    (
                        *global_tip4p_type.get(&h2_id)?,
                        *global_tip4p_pos.get(&h2_id)?,
                    )
                } else {
                    return None;
                };
                if h1_type == h_type && h2_type == h_type {
                    let r_m = geom.compute_m_site_bohr(cell, pos_o, h1_pos, h2_pos);
                    Some((h1_id, h1_local, h2_id, h2_local, geom, r_m))
                } else {
                    None
                }
            });

            let (frac_elec, pos_elec_is_m) = if let Some((_, _, _, _, _, r_m)) = tip4p_match {
                (cell.cartesian_bohr_to_fractional(r_m), true)
            } else {
                (frac_o, false)
            };

            let mut f_elec_ind = [0.0_f64; 3];
            let mut f_pauli = [0.0_f64; 3];

            if let Ok((phi_val, grad_phi)) =
                sample_grid_trilinear_and_gradient(phi_qm_ha_per_e, dims, cell, frac_elec)
            {
                total_u_ha += q * phi_val;
                for a in 0..3 {
                    f_elec_ind[a] += -q * grad_phi[a];
                }
            }

            if mode == CesMode::DftCes2
                && let Some((params, blurred_rho)) = blurred_qm_by_type.get(&atom_type)
            {
                // Pauli repulsion acts at the physical atomic nucleus `frac_o`.
                if params.repulsion_a_ha_bohr3 > 0.0
                    && let Ok((rho_hat, grad_rho_hat)) =
                        sample_grid_trilinear_and_gradient(blurred_rho, dims, cell, frac_o)
                {
                    let rho_pos = rho_hat.max(0.0);
                    total_u_ha += params.repulsion_a_ha_bohr3 * rho_pos;
                    for a in 0..3 {
                        f_pauli[a] += -params.repulsion_a_ha_bohr3 * grad_rho_hat[a];
                    }
                }
                // 2nd-order induction acts at `frac_elec` (M-site for TIP4P O, atom site otherwise).
                // Uses trilinearly sampled `E_FD = -grad_FD(phi_QM)` for energy, analytic chain-rule
                // force `F_k = +alpha * sum_a E_a * dE_a/dr_k`, and CIC polarization `P_eff = 0.5 * alpha * E_FD`
                // so the unsmeared (`charge_smearing_bohr == 0.0`) inner product
                // `int phi_QM * (-div_FD P_eff) dV == -0.5 * alpha * |E_FD|^2` holds identically.
                if ces_cfg.enable_induction
                    && params.polarizability_alpha_bohr3 > 0.0
                    && let Some(e_fd_grids) = &e_field_fd_qm_grid
                    && let (Ok((ex, gex)), Ok((ey, gey)), Ok((ez, gez))) = (
                        sample_grid_trilinear_and_gradient(&e_fd_grids[0], dims, cell, frac_elec),
                        sample_grid_trilinear_and_gradient(&e_fd_grids[1], dims, cell, frac_elec),
                        sample_grid_trilinear_and_gradient(&e_fd_grids[2], dims, cell, frac_elec),
                    )
                {
                    let e_fd = [ex, ey, ez];
                    let alpha = params.polarizability_alpha_bohr3;
                    let half_alpha = 0.5 * alpha;
                    let esq_val = ex * ex + ey * ey + ez * ez;
                    total_u_ha += -half_alpha * esq_val;
                    for k in 0..3 {
                        f_elec_ind[k] += alpha * (ex * gex[k] + ey * gey[k] + ez * gez[k]);
                    }
                    if do_sample {
                        // Scale by 1/2 (effective linear-response polarization P_eff = 0.5 * alpha * E_QM,
                        // matching DFT-CES2 `Polar2 = Polar / 2` in `fix_gridforce.cpp`) so the QM
                        // embedding energy int(phi_QM * rho_bound) = -0.5 * alpha * |E_QM|^2 includes
                        // the MM solvent self-polarization energy cost.
                        for (a, &ef) in e_fd.iter().enumerate() {
                            let p_a = half_alpha * ef;
                            accumulate_cic_in_place(
                                &mut acc.pol[a],
                                dims,
                                frac_elec,
                                p_a * inv_voxel_super,
                            );
                        }
                    }
                }
                if do_sample && let Some(sp_grid) = acc.species.get_mut(&atom_type) {
                    accumulate_cic_in_place(sp_grid, dims, frac_o, inv_voxel_super);
                }
            }

            if do_sample && q != 0.0 {
                accumulate_cic_in_place(&mut acc.rho_perm, dims, frac_elec, q * inv_voxel_super);
            }

            if pos_elec_is_m && let Some((h1_id, h1_local, h2_id, h2_local, geom, _)) = tip4p_match
            {
                let (f_o, f_h1, f_h2) = geom.distribute_forces(f_elec_ind, f_pauli);
                for a in 0..3 {
                    f_step_ha_bohr[i][a] += f_o[a];
                }
                if let Some(h1_idx) = h1_local {
                    for a in 0..3 {
                        f_step_ha_bohr[h1_idx][a] += f_h1[a];
                    }
                } else {
                    remote_tip4p_h_ids.push(h1_id);
                    remote_tip4p_h_forces.extend_from_slice(&f_h1);
                }
                if let Some(h2_idx) = h2_local {
                    for a in 0..3 {
                        f_step_ha_bohr[h2_idx][a] += f_h2[a];
                    }
                } else {
                    remote_tip4p_h_ids.push(h2_id);
                    remote_tip4p_h_forces.extend_from_slice(&f_h2);
                }
            } else {
                for a in 0..3 {
                    f_step_ha_bohr[i][a] += f_elec_ind[a] + f_pauli[a];
                }
            }
        }

        // Route any cross-rank TIP4P H-atom forces to their owning MPI rank by atom ID.
        if mpi.is_parallel() && tip4p_setup.is_some() {
            match (
                mpi.allgatherv_i64(&remote_tip4p_h_ids),
                mpi.allgatherv_f64(&remote_tip4p_h_forces),
            ) {
                (Ok(all_h_ids), Ok(all_h_f)) => {
                    for (idx, &hid) in all_h_ids.iter().enumerate() {
                        if let Some(&local_idx) = id_to_local.get(&hid) {
                            f_step_ha_bohr[local_idx][0] += all_h_f[3 * idx];
                            f_step_ha_bohr[local_idx][1] += all_h_f[3 * idx + 1];
                            f_step_ha_bohr[local_idx][2] += all_h_f[3 * idx + 2];
                        }
                    }
                }
                (Err(e), _) | (_, Err(e)) => {
                    if acc.mpi_error.is_none() {
                        acc.mpi_error =
                            Some(format!("MPI TIP4P remote force exchange failed: {e}"));
                    }
                }
            }
        }

        // Optional QM-MM Becke-Johnson damped C6 dispersion (`bjdisp`) in pure Rust.
        let mut step_disp_ha = 0.0_f64;
        if !bj_map.is_empty()
            && let Ok((e_disp, f_qm_disp, f_mm_disp)) =
                evaluate_bj_dispersion_qm_mm(cell, qm_positions_bohr, &mm_pos_bohr_buf, |qi, mi| {
                    bj_map
                        .get(&(qm_species[qi].clone(), view.types[mi]))
                        .copied()
                })
        {
            step_disp_ha = e_disp;
            total_u_ha += e_disp;
            for (dst, f_mm) in f_step_ha_bohr.iter_mut().zip(f_mm_disp.iter()) {
                dst[0] += f_mm[0];
                dst[1] += f_mm[1];
                dst[2] += f_mm[2];
            }
            if do_sample {
                for (dst, f_qm) in acc.f_disp_qm.iter_mut().zip(f_qm_disp.iter()) {
                    dst[0] += f_qm[0];
                    dst[1] += f_qm[1];
                    dst[2] += f_qm[2];
                }
            }
        }

        for (out, f_ha) in view.forces_out.iter_mut().zip(f_step_ha_bohr.iter()) {
            *out = [
                f_ha[0] * ha_bohr_to_f,
                f_ha[1] * ha_bohr_to_f,
                f_ha[2] * ha_bohr_to_f,
            ];
        }

        // `lammps_fix_external_set_energy_global` expects the GLOBAL external energy across all
        // MPI ranks (LAMMPS does NOT sum `user_energy` across ranks).
        let global_u_ha = match mpi.allreduce_sum_f64(total_u_ha) {
            Ok(v) => v,
            Err(e) => {
                if acc.mpi_error.is_none() {
                    acc.mpi_error = Some(format!("MPI external energy allreduce failed: {e}"));
                }
                total_u_ha
            }
        };

        if do_sample {
            acc.samples += 1;
            acc.sum_e_grid_ha += global_u_ha;
            let global_disp_ha = match mpi.allreduce_sum_f64(step_disp_ha) {
                Ok(v) => v,
                Err(e) => {
                    if acc.mpi_error.is_none() {
                        acc.mpi_error =
                            Some(format!("MPI dispersion energy allreduce failed: {e}"));
                    }
                    step_disp_ha
                }
            };
            acc.sum_e_disp_ha += global_disp_ha;

            let force_summary = if mpi.is_parallel() {
                let mut local_f_flat = Vec::with_capacity(3 * f_step_ha_bohr.len());
                for f in &f_step_ha_bohr {
                    local_f_flat.extend_from_slice(f);
                }
                match (
                    mpi.allgatherv_i64(view.ids),
                    mpi.allgatherv_f64(&local_f_flat),
                ) {
                    (Ok(all_ids), Ok(all_f_flat)) => {
                        if let Some(exp) = expected_natoms
                            && all_ids.len() as i64 != exp
                            && acc.mpi_error.is_none()
                        {
                            acc.mpi_error = Some(format!(
                                "MPI callback atom count mismatch at timestep {}: gathered {} atoms across {} ranks, expected natoms={exp}",
                                view.timestep,
                                all_ids.len(),
                                mpi.size()
                            ));
                        }
                        let mut sorted_ids = all_ids.clone();
                        sorted_ids.sort_unstable();
                        if sorted_ids.windows(2).any(|w| w[0] == w[1]) && acc.mpi_error.is_none() {
                            acc.mpi_error = Some(format!(
                                "MPI callback detected duplicate atom IDs across {} ranks at timestep {}",
                                mpi.size(),
                                view.timestep
                            ));
                        }
                        let mut all_forces = Vec::with_capacity(all_ids.len());
                        for idx in 0..all_ids.len() {
                            all_forces.push([
                                all_f_flat[3 * idx],
                                all_f_flat[3 * idx + 1],
                                all_f_flat[3 * idx + 2],
                            ]);
                        }
                        summarize_forces_by_atom_id(&all_ids, &all_forces)
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        if acc.mpi_error.is_none() {
                            acc.mpi_error = Some(format!("MPI force gather failed: {e}"));
                        }
                        summarize_forces_by_atom_id(view.ids, &f_step_ha_bohr)
                    }
                }
            } else {
                summarize_forces_by_atom_id(view.ids, &f_step_ha_bohr)
            };
            if acc.first_sample_forces.is_none() {
                acc.first_sample_forces = Some(force_summary.clone());
            }
            acc.last_sample_forces = Some(force_summary);
        }

        // Propagate any mid-step callback error across all MPI ranks before leaving the callback so
        // every rank reports the same failure status when `run` returns.
        if mpi.is_parallel() {
            let local_err = i64::from(acc.mpi_error.is_some());
            match mpi.allreduce_max_i64(local_err) {
                Ok(any_err) if any_err != 0 => {
                    if acc.mpi_error.is_none() {
                        acc.mpi_error = Some(format!(
                            "another MPI rank encountered an MD callback error at timestep {}; terminating rank {} cleanly",
                            view.timestep,
                            mpi.rank()
                        ));
                    }
                    *view.callback_error = acc.mpi_error.clone();
                }
                Err(e) => {
                    if acc.mpi_error.is_none() {
                        acc.mpi_error =
                            Some(format!("MPI callback post-step error sync failed: {e}"));
                    }
                    *view.callback_error = acc.mpi_error.clone();
                }
                Ok(_) => {}
            }
        } else if acc.mpi_error.is_some() {
            *view.callback_error = acc.mpi_error.clone();
        }
        global_u_ha
    };

    // Phase 0: Fail-closed verification that `fix_modify <fix_id> energy yes` is active so
    // `pe(t) - E_grid(t)` subtracts the exact external energy tallied into `pe(t)`.
    let probe_clock = Instant::now();
    let probe_res = session
        .verify_fix_external_energy_included(&lmp_cfg.fix_id, |mut view| {
            evaluate_step(&mut view, false, &mut accum) * ha_to_e
        })
        .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) });
    sync_all_ranks_result(mpi, "LAMMPS external energy probe", probe_res)?;
    session_setup_s += probe_clock.elapsed().as_secs_f64();

    // Phase 1: Equilibration (forces applied, grids NOT accumulated).
    let md_run_clock = Instant::now();
    if lmp_cfg.equil_steps > 0 {
        let equil_res = session
            .run_with_external_callback_options(
                &lmp_cfg.fix_id,
                lmp_cfg.equil_steps,
                true,
                false,
                |mut view| evaluate_step(&mut view, false, &mut accum) * ha_to_e,
            )
            .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) });
        sync_all_ranks_result(mpi, "LAMMPS equilibration", equil_res)?;
    }

    // Phase 2: Production averaging strictly keyed by completed MD timestep relative to
    // `prod_start_step`. Setup callbacks (`timestep == prod_start_step`) still apply physical
    // forces but are never counted as production samples. Each eligible sample frame runs to
    // completion so LAMMPS tallies `pe(t)` (including `fix_external_set_energy_global`) before
    // Rust reads `pe(t)` for that exact frame.
    let prod_start_step = sync_all_ranks_result(
        mpi,
        "LAMMPS production start timestep query",
        session
            .get_thermo("step")
            .map(|s| s.round() as i64)
            .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) }),
    )?;
    let prod_end_step = prod_start_step + (lmp_cfg.average_steps as i64);
    let prod_window = Some((prod_start_step, prod_end_step));
    let sample_every = lmp_cfg.sample_interval;
    let num_chunks = lmp_cfg.average_steps / sample_every;
    let remainder = lmp_cfg.average_steps % sample_every;

    let mut last_sampled_step: Option<i64> = None;
    let mut sampled_timesteps: Vec<i64> = Vec::with_capacity(num_chunks as usize);
    let mut sum_e_mm_total_ha = 0.0_f64;

    for chunk_idx in 0..num_chunks {
        let target_step = prod_start_step + ((chunk_idx + 1) * sample_every) as i64;
        let use_pre = chunk_idx == 0;
        let mut frame_sampled_u_ha: Option<(i64, f64)> = None;

        let chunk_res = (|| -> Result<f64, Box<dyn std::error::Error>> {
            session.run_with_external_callback_window(
                &lmp_cfg.fix_id,
                sample_every,
                prod_window,
                use_pre,
                false,
                |mut view| {
                    let is_eligible = view.timestep > prod_start_step
                        && ((view.timestep - prod_start_step) as u64).is_multiple_of(sample_every)
                        && last_sampled_step != Some(view.timestep);
                    let u_ha = evaluate_step(&mut view, is_eligible, &mut accum);
                    if is_eligible {
                        last_sampled_step = Some(view.timestep);
                        sampled_timesteps.push(view.timestep);
                        frame_sampled_u_ha = Some((view.timestep, u_ha));
                    }
                    u_ha * ha_to_e
                },
            )?;

            let current_step = session.get_thermo("step")?.round() as i64;
            if current_step != target_step {
                return Err(format!(
                    "LAMMPS production chunk ended at timestep {current_step}, expected {target_step}"
                )
                .into());
            }
            let (sampled_step, _frame_u_ha) = frame_sampled_u_ha.ok_or_else(|| {
                format!(
                    "LAMMPS did not invoke fix '{}' callback at eligible production timestep {target_step}",
                    lmp_cfg.fix_id
                )
            })?;
            if sampled_step != current_step {
                return Err(format!(
                    "LAMMPS callback sampled timestep {sampled_step} does not match tallied thermo timestep {current_step}"
                )
                .into());
            }
            // `pe` is read strictly after the chunk finishes (after `fix_external_set_energy_global`
            // and LAMMPS thermo energy tallying for `current_step`).
            Ok(session.get_thermo("pe")? * e_to_ha)
        })();
        sum_e_mm_total_ha += sync_all_ranks_result(
            mpi,
            &format!("LAMMPS production chunk {chunk_idx}"),
            chunk_res,
        )?;
    }

    if remainder > 0 {
        let rem_res = session
            .run_with_external_callback_window(
                &lmp_cfg.fix_id,
                remainder,
                prod_window,
                num_chunks == 0,
                false,
                |mut view| {
                    let is_eligible = view.timestep > prod_start_step
                        && ((view.timestep - prod_start_step) as u64).is_multiple_of(sample_every)
                        && last_sampled_step != Some(view.timestep);
                    let u_ha = evaluate_step(&mut view, is_eligible, &mut accum);
                    if is_eligible {
                        last_sampled_step = Some(view.timestep);
                        sampled_timesteps.push(view.timestep);
                    }
                    u_ha * ha_to_e
                },
            )
            .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) });
        sync_all_ranks_result(mpi, "LAMMPS production remainder", rem_res)?;
    }

    // Close any fresh per-iteration session before restoring the caller's working directory.
    drop(owned_fresh_session);
    drop(_cwd_guard);

    // Collectively decide MD success/failure across ALL ranks BEFORE returning early on any local
    // error or entering post-MD collectives (`MPI_Allreduce`).
    let local_post_md: Result<(), Box<dyn std::error::Error>> =
        if let Some(err) = accum.mpi_error.take() {
            Err(err.into())
        } else if accum.samples == 0 {
            Err("MD averaging collected 0 samples (check average_steps >= sample_interval)".into())
        } else {
            Ok(())
        };
    sync_all_ranks_result(mpi, "post-MD local completion check", local_post_md)?;

    // Under multi-rank MPI, verify sample timestamp synchronization across all ranks and sum
    // rank-local CIC grids and QM dispersion forces into identical global grids (zero missing,
    // zero duplicate atom contributions).
    if mpi.is_parallel() {
        let local_len = sampled_timesteps.len() as i64;
        let min_len = mpi.allreduce_min_i64(local_len)?;
        let max_len = mpi.allreduce_max_i64(local_len)?;
        if min_len != max_len {
            return Err(format!(
                "MPI sample count mismatch across {} ranks (min={min_len}, max={max_len})",
                mpi.size()
            )
            .into());
        }
        let first_ts = *sampled_timesteps.first().unwrap_or(&0);
        let last_ts = *sampled_timesteps.last().unwrap_or(&0);
        if mpi.allreduce_min_i64(first_ts)? != mpi.allreduce_max_i64(first_ts)?
            || mpi.allreduce_min_i64(last_ts)? != mpi.allreduce_max_i64(last_ts)?
        {
            return Err(format!(
                "MPI sample timestamp mismatch across {} ranks (local=[{first_ts}..{last_ts}])",
                mpi.size()
            )
            .into());
        }
        mpi.allreduce_sum_f64_in_place(&mut accum.rho_perm)?;
        for comp in &mut accum.pol {
            mpi.allreduce_sum_f64_in_place(comp)?;
        }
        for grid in accum.species.values_mut() {
            mpi.allreduce_sum_f64_in_place(grid)?;
        }
        if !accum.f_disp_qm.is_empty() {
            let mut flat_disp = Vec::with_capacity(3 * accum.f_disp_qm.len());
            for f in &accum.f_disp_qm {
                flat_disp.extend_from_slice(f);
            }
            mpi.allreduce_sum_f64_in_place(&mut flat_disp)?;
            for (idx, dst) in accum.f_disp_qm.iter_mut().enumerate() {
                *dst = [
                    flat_disp[3 * idx],
                    flat_disp[3 * idx + 1],
                    flat_disp[3 * idx + 2],
                ];
            }
        }
    }

    let inv_samples = 1.0 / (accum.samples as f64);
    let inv_samples_super = inv_samples / (lmp_cfg.supercell_factor as f64);
    for v in &mut accum.rho_perm {
        *v *= inv_samples;
    }
    // Normalize QM-unit-cell dispersion forces and MM energies by `supercell_factor`
    // (matching `qmmm_dftces2.sh` averaging over periodic QM copies) so all energies
    // and forces in the ledger are extensive per 1 QM unit cell.
    for f in &mut accum.f_disp_qm {
        f[0] *= inv_samples_super;
        f[1] *= inv_samples_super;
        f[2] *= inv_samples_super;
    }
    let e_mm_grid_ha = accum.sum_e_grid_ha * inv_samples_super;
    let e_disp_qm_mm_ha = accum.sum_e_disp_ha * inv_samples_super;
    let e_mm_total_ha = sum_e_mm_total_ha * inv_samples_super;

    let post_grid_res =
        (|| -> Result<(MmGridExchange, Option<f64>), Box<dyn std::error::Error>> {
            let mut rho_mm = accum.rho_perm;
            let mut v_pauli_ha = None;

            if mode == CesMode::DftCes2 {
                if ces_cfg.enable_induction && !species_map.is_empty() {
                    for comp in &mut accum.pol {
                        for v in comp.iter_mut() {
                            *v *= inv_samples;
                        }
                    }
                    let rho_bound = bound_charge_from_polarization(&accum.pol, dims, cell)?;
                    for (dst, &rb) in rho_mm.iter_mut().zip(rho_bound.iter()) {
                        *dst += rb;
                    }
                }
                if !species_map.is_empty() {
                    for grid in accum.species.values_mut() {
                        for v in grid.iter_mut() {
                            *v *= inv_samples;
                        }
                    }
                    let pairs: Vec<(&PauliSpeciesParams, &[f64])> = species_map
                        .iter()
                        .filter_map(|(tid, p)| accum.species.get(tid).map(|g| (p, g.as_slice())))
                        .collect();
                    v_pauli_ha = Some(build_ces2_mm_pauli_potential(&pairs, dims, cell)?);
                }
            }

            if ces_cfg.charge_smearing_bohr > 0.0 {
                rho_mm = gaussian_convolve_grid(&rho_mm, dims, cell, ces_cfg.charge_smearing_bohr)?;
            }

            let raw_slab_dipole = if let Some(dc) = &ces_cfg.dipole_correction {
                Some(apply_slab_dipole_correction(
                    &mut rho_mm,
                    dims,
                    dc.axis,
                    dc.position_frac,
                )?)
            } else {
                None
            };

            let rho_grid = CesScalarGrid::new_for_cell(
                "rho_mm",
                CesGridUnit::ChargePerBohr3,
                cell,
                dims,
                rho_mm,
            )?;
            let pauli_grid = v_pauli_ha
                .map(|vp| {
                    CesScalarGrid::new_for_cell("v_pauli", CesGridUnit::Hartree, cell, dims, vp)
                })
                .transpose()?;
            let mm_grids = MmGridExchange {
                rho_mm: rho_grid,
                v_pauli: pauli_grid,
            };
            mm_grids.validate(cell, dims)?;
            Ok((mm_grids, raw_slab_dipole))
        })();
    let (mm_grids, raw_slab_dipole) =
        sync_all_ranks_result(mpi, "post-MD grid post-processing", post_grid_res)?;
    md_s += md_run_clock.elapsed().as_secs_f64();

    Ok(MdSampleOutput {
        mm_grids,
        e_mm_total_ha,
        e_mm_grid_ha,
        e_disp_qm_mm_ha,
        f_disp_qm_ha_bohr: accum.f_disp_qm,
        raw_slab_dipole,
        samples_collected: accum.samples,
        sampled_timesteps,
        first_sample_forces: accum.first_sample_forces,
        last_sample_forces: accum.last_sample_forces,
        session_setup_s,
        md_s,
        session_opened,
        session_reset,
    })
}

/// Extract updated QM fractional coordinates from a `baandi relax` output directory if available.
fn read_relaxed_fractional(qm_dir: &Path, expected_atoms: usize) -> Option<Vec<[f64; 3]>> {
    let text = fs::read_to_string(qm_dir.join("results.json"))
        .or_else(|_| fs::read_to_string(qm_dir.join("relax_results.json")))
        .ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let arr = val["relaxation"]["frames"]
        .as_array()
        .and_then(|frames| frames.last())
        .and_then(|last| last["fractional"].as_array())
        .or_else(|| val["final_structure"]["fractional"].as_array())
        .or_else(|| val["final"]["fractional"].as_array())?;
    if arr.len() != expected_atoms {
        return None;
    }
    let mut out = Vec::with_capacity(expected_atoms);
    for row in arr {
        let coords = row.as_array()?;
        if coords.len() != 3 {
            return None;
        }
        out.push([
            coords[0].as_f64()?,
            coords[1].as_f64()?,
            coords[2].as_f64()?,
        ]);
    }
    Some(out)
}

fn force_summary_json(summary: Option<&SampledForceSummary>) -> Value {
    match summary {
        Some(s) => json!({
            "atom_count": s.atom_count,
            "max_norm_ha_bohr": s.max_norm_ha_bohr,
            "sum_ha_bohr": s.sum_ha_bohr,
            "sha256": s.sha256,
        }),
        None => Value::Null,
    }
}

/// Collectively decide success or failure across all MPI ranks (`MPI_Allreduce(..., MAX)`),
/// preventing any single rank from returning early on a local error while peer ranks wait in a
/// subsequent collective or LAMMPS MD step.
fn sync_all_ranks_result<T>(
    mpi: MpiContext,
    stage: &str,
    local_res: Result<T, Box<dyn std::error::Error>>,
) -> Result<T, Box<dyn std::error::Error>> {
    if !mpi.is_parallel() {
        return local_res;
    }
    let local_err = i64::from(local_res.is_err());
    let any_err = mpi.allreduce_max_i64(local_err)?;
    if any_err != 0 {
        return match local_res {
            Err(e) => Err(e),
            Ok(_) => Err(format!(
                "another MPI rank failed during {stage}; terminating rank {} cleanly",
                mpi.rank()
            )
            .into()),
        };
    }
    local_res
}

/// Broadcast whether a rank-0-only stage succeeded before any subsequent collective (`MPI_Bcast` /
/// `MPI_Barrier`), preventing non-root ranks from deadlocking when rank 0 fails.
fn sync_root_status<T>(
    mpi: MpiContext,
    stage: &str,
    root_res: Option<Result<T, Box<dyn std::error::Error>>>,
) -> Result<Option<T>, Box<dyn std::error::Error>> {
    if !mpi.is_parallel() {
        return match root_res {
            Some(Ok(v)) => Ok(Some(v)),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        };
    }
    let mut ok_flag = [match &root_res {
        Some(Ok(_)) => 1_i64,
        Some(Err(_)) | None => 0_i64,
    }];
    mpi.bcast_i64(&mut ok_flag, 0)?;
    if ok_flag[0] == 0 {
        return match root_res {
            Some(Err(e)) => Err(e),
            _ => Err(format!(
                "MPI rank 0 failed during {stage} (see rank 0 error output); terminating rank {} cleanly",
                mpi.rank()
            )
            .into()),
        };
    }
    match root_res {
        Some(Ok(v)) => Ok(Some(v)),
        _ => Ok(None),
    }
}

// The current CES control runs QM on root while peers wait in the MD MPI
// protocol. Neither engine collectives nor MPI-dependent CLI band defaults may
// leak into that phase. Keep the outer CLI metadata intact for later reporting.
fn with_serial_qm<T>(work: impl FnOnce() -> T) -> T {
    struct RestoreCli {
        rank: usize,
        size: usize,
    }
    impl Drop for RestoreCli {
        fn drop(&mut self) {
            crate::parallel::set(self.rank, self.size);
        }
    }
    let _restore = RestoreCli {
        rank: crate::parallel::rank(),
        size: crate::parallel::size(),
    };
    crate::parallel::set(0, 1);
    dft_engine::parallel::without_communicator(work)
}

fn agree_ces_phase<T>(
    phase: &str,
    local: Result<T, Box<dyn std::error::Error>>,
) -> Result<T, crate::run::RunError> {
    crate::run::ces_agree(
        phase,
        local.map_err(|e| crate::run::RunError {
            code: 5,
            cause: e.to_string(),
        }),
    )
}

/// Execute `baandi ces input.toml [--config FILE] [--output-dir DIR]` end-to-end.
pub fn execute(opts: &CesRunOptions<'_>) -> Result<CesRunSummary, Box<dyn std::error::Error>> {
    let total_clock = Instant::now();
    let initial = (|| -> Result<_, Box<dyn std::error::Error>> {
        let exchange_mode = CesGridExchangeMode::resolve(opts.exchange_mode_override)?;

        let init_io_clock = Instant::now();
        let orig_text = fs::read_to_string(opts.input)?;
        let mut total_file_io_s = init_io_clock.elapsed().as_secs_f64();

        let config = Config::parse_at(&orig_text, opts.input)?;
        if config.hubbard.is_some() {
            return Err("hubbard: DFT-CES is unsupported with [hubbard]".into());
        }
        let orig_base_dir = base_dir_of(opts.input);
        let prepared = config.prepare()?;
        let dims = config.resolved_fft_grid_dims(&prepared)?;
        let n_total = dims[0] * dims[1] * dims[2];

        let lmp_cfg = config
            .md
            .as_ref()
            .and_then(|m| m.lammps.clone())
            .unwrap_or_default();
        let session_mode =
            CesLammpsSessionMode::resolve(opts.session_mode_override, lmp_cfg.session_mode);
        let ces_cfg = config.ces.clone().unwrap_or_default();
        let species_map = resolve_pauli_species(&lmp_cfg, &ces_cfg)?;

        if ces_cfg.qm_relax && config.relax.is_none() {
            return Err("ces.qm_relax = true requires a [relax] table in the input file".into());
        }

        // Read the LAMMPS input script once, record its parent directory, and validate fail-closed
        // BEFORE running QM SCF when opt-in `reuse_reset` is requested.
        let cached_lammps_script = if let Some(script_raw) = &lmp_cfg.input_script {
            let script_io_clock = Instant::now();
            let script_path = PathBuf::from(rebase_path_str(script_raw, &orig_base_dir));
            let text = fs::read_to_string(&script_path).map_err(|e| {
                format!(
                    "cannot read LAMMPS input script '{}': {e}",
                    script_path.display()
                )
            })?;
            let script_dir = script_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| orig_base_dir.clone());
            total_file_io_s += script_io_clock.elapsed().as_secs_f64();
            Some((script_dir, text))
        } else {
            None
        };

        if session_mode == CesLammpsSessionMode::ReuseResetInitialState {
            let (_, script) = cached_lammps_script.as_ref().ok_or(
            "md.lammps.session_mode = \"reuse_reset\" requires [md.lammps].input_script to replay after LAMMPS `clear`",
        )?;
            validate_script_safe_for_clear_reuse(script)?;
        }

        Ok((
            exchange_mode,
            orig_text,
            orig_base_dir,
            config,
            prepared,
            dims,
            n_total,
            lmp_cfg,
            ces_cfg,
            species_map,
            session_mode,
            cached_lammps_script,
            total_file_io_s,
        ))
    })();
    let (
        exchange_mode,
        orig_text,
        orig_base_dir,
        config,
        prepared,
        dims,
        n_total,
        lmp_cfg,
        ces_cfg,
        species_map,
        session_mode,
        cached_lammps_script,
        mut total_file_io_s,
    ) = agree_ces_phase("initial preparation", initial)?;

    crate::run::ces_agree_bytes("CES configuration", orig_text.as_bytes())?;
    crate::run::ces_agree_bytes(
        "CES exchange/session overrides",
        format!("{exchange_mode:?}/{session_mode:?}").as_bytes(),
    )?;

    let resolved_geometry = json!({
        "cell":prepared.cell.lattice_columns_bohr(),"grid":dims,
        "atoms":config.system.atoms.iter().map(|a| json!({"species":a.species,"fractional":a.fractional})).collect::<Vec<_>>()
    });
    crate::run::ces_agree_bytes(
        "resolved CES geometry",
        &serde_json::to_vec(&resolved_geometry)?,
    )?;

    // Resolve and open liblammps BEFORE running any QM SCF (strict fail-closed, zero download).
    let lmp_open_clock = Instant::now();
    let loaded = (|| -> Result<_, Box<dyn std::error::Error>> {
        let lammps = LoadedLammps::resolve_and_open(&ResolveRequest {
            input_file: Some(opts.input),
            input_library_path: lmp_cfg.library_path.as_deref(),
            external_config_file: opts.external_config,
            user_config_file: opts.user_config_override,
            cache_dir: opts.cache_dir_override,
            platform: None,
            requested_mpi: lmp_cfg.mpi_mode.to_requested_mpi(),
        })?;
        let lammps_info = lammps.info().clone();

        if lammps_info.mpi_mode == LammpsMpiMode::Serial
            && let Some(world_size) = detect_mpi_launcher_world_size()
            && world_size > 1
        {
            return Err(format!(
            "detected multi-rank MPI launcher (world_size={world_size}), but loaded liblammps '{}' \
             is a serial build (mpi_mode=serial). Install/configure an MPI-enabled liblammps \
             (`baandi setup lammps --mpi --yes` and `[md.lammps].mpi_mode = \"mpi\"`) before running under mpirun.",
            lammps_info.library_path.display()
        )
        .into());
        }
        if session_mode == CesLammpsSessionMode::ReuseResetInitialState
            && lammps_info.mpi_mode != LammpsMpiMode::Serial
        {
            return Err(format!(
                "md.lammps.session_mode = \"reuse_reset\" is currently restricted to serial \
             liblammps, but loaded library '{}' has mpi_mode={}; MPI session reuse is disabled \
             until multi-rank MPI reuse parity and single-rank failure collective termination \
             are verified (use default session_mode = \"fresh\")",
                lammps_info.library_path.display(),
                lammps_info.mpi_mode
            )
            .into());
        }
        let mpi = lammps.mpi_context()?;
        Ok((lammps, lammps_info, mpi))
    })();
    let (lammps, lammps_info, mpi) = agree_ces_phase("LAMMPS initialization", loaded)?;
    let mut total_session_setup_s = lmp_open_clock.elapsed().as_secs_f64();
    let collective_qm = ces_cfg.qm_parallel == crate::config::CesQmParallel::Collective;
    let compatibility = if collective_qm
        && (dft_mpi::world_identity().is_none()
            || dft_mpi::world_identity() != mpi.world_identity()
            || crate::parallel::rank() != mpi.rank() as usize
            || crate::parallel::size() != mpi.size() as usize
            || ces_cfg.qm_relax
            || exchange_mode != CesGridExchangeMode::InMemory)
    {
        Err(crate::run::RunError { code: 1, cause: "ces.qm_parallel=collective requires an MPI build, the same Open MPI world as LAMMPS, in-memory exchange and fixed QM geometry".into() })
    } else {
        Ok(())
    };
    crate::run::ces_agree("runtime compatibility", compatibility)?;
    // Compare the exact cached body that will be executed, before QM or any LAMMPS
    // session command. Use the runtime communicator so root-only CES is covered
    // even without the CLI's compile-time DFT MPI feature. Include presence to
    // distinguish an absent script from an explicitly empty one.
    let mut script_hash = Sha256::new();
    script_hash.update([u8::from(cached_lammps_script.is_some())]);
    if let Some((_, script)) = &cached_lammps_script {
        script_hash.update(script.as_bytes());
    }
    let script_digest: Vec<i64> = script_hash
        .finalize()
        .iter()
        .map(|&b| i64::from(b))
        .collect();
    let script_digests = mpi.allgatherv_i64(&script_digest)?;
    if script_digests
        .chunks_exact(script_digest.len())
        .any(|digest| digest != script_digest)
    {
        return Err("CES LAMMPS input script differs between ranks; refusing to execute".into());
    }
    if session_mode == CesLammpsSessionMode::ReuseResetInitialState && mpi.is_parallel() {
        return Err(format!(
            "md.lammps.session_mode = \"reuse_reset\" is currently restricted to serial execution \
             (mpi_ranks={}); use default session_mode = \"fresh\" for multi-rank MPI runs",
            mpi.size()
        )
        .into());
    }

    if mpi.is_root() {
        println!(
            "DFT-CES ({}) using liblammps '{}' (version {}, mpi_mode={}, mpi_ranks={}, source={}, exchange={}, session={})",
            ces_cfg.mode.name(),
            lammps_info.library_path.display(),
            lammps_info.version,
            lammps_info.mpi_mode,
            mpi.size(),
            lammps_info.library_source,
            exchange_mode.as_str(),
            session_mode.as_str(),
        );
    }

    let raw_out_dir = opts
        .output_dir_override
        .map(Path::to_path_buf)
        .or_else(|| {
            config
                .output
                .as_ref()
                .and_then(|o| o.directory.as_ref())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| PathBuf::from("results_ces"));
    let out_dir = if raw_out_dir.is_absolute() {
        raw_out_dir
    } else {
        std::env::current_dir()?.join(raw_out_dir)
    };
    let mkdir_root = if mpi.is_root() {
        Some(
            fs::create_dir_all(&out_dir).map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) }),
        )
    } else {
        None
    };
    sync_root_status(mpi, "output directory creation", mkdir_root)?;

    let qm_species: Vec<String> = config
        .system
        .atoms
        .iter()
        .map(|a| a.species.clone())
        .collect();
    let mut current_qm_frac: Vec<[f64; 3]> =
        config.system.atoms.iter().map(|a| a.fractional).collect();

    let mut mixed_mm_grids: Option<MmGridExchange> = None;
    let mut prev_mm_rho_cube: Option<PathBuf> = None;
    let mut prev_mm_pauli_cube: Option<PathBuf> = None;
    let mut prev_ledger: Option<CesEnergyLedger> = None;
    let mut converged = false;
    let mut history = Vec::new();
    let mut last_ledger = CesEnergyLedger::from_components(0.0, 0.0, 0.0, 0.0);
    let mut last_e_disp = 0.0_f64;
    let mut last_f_disp_qm = vec![[0.0_f64; 3]; qm_species.len()];

    let mut persistent_session: Option<LammpsSession> = None;
    let mut session_opens: usize = 0;
    let mut session_resets: usize = 0;
    let mut cube_reads: usize = 0;
    let mut total_qm_s = 0.0_f64;
    let mut total_md_s = 0.0_f64;

    for iter in 0..ces_cfg.max_iterations {
        let iter_clock = Instant::now();
        let mut iter_file_io_s = 0.0_f64;
        let iter_dir = out_dir.join(format!("iter_{iter:02}"));
        let qm_dir = iter_dir.join("qm");
        let mm_dir = iter_dir.join("mm");

        let qm_positions_bohr: Vec<[f64; 3]> = current_qm_frac
            .iter()
            .map(|&f| prepared.cell.fractional_to_cartesian_bohr(f))
            .collect();
        let output_atoms: Vec<OutputAtom> = qm_species
            .iter()
            .zip(qm_positions_bohr.iter())
            .map(|(sp, &pos)| {
                let z_num = volumetric_out::atomic_number(sp).unwrap_or(1);
                OutputAtom {
                    atomic_number: z_num,
                    valence_charge: z_num as f64,
                    position_bohr: pos,
                }
            })
            .collect();

        // 1. Run QM SCF / relax on rank 0 (preventing duplicate QM work & file races across MPI
        //    ranks), broadcast success/failure to all ranks FIRST (preventing MPI deadlock if
        //    rank 0 fails), and then broadcast QM grids (`phi_qm`, `n_qm`) and QM coordinates.
        let mut qm_relaxed = false;
        let mut qm_disp_applied = false;
        let root_qm_res = if collective_qm {
            let qm_toml = iter_dir.join("qm_input.toml");
            let stage = if mpi.is_root() {
                Some((|| -> Result<(), Box<dyn std::error::Error>> {
                    fs::create_dir_all(&qm_dir)?;
                    fs::create_dir_all(&mm_dir)?;
                    write_iteration_qm_toml(
                        &orig_text,
                        &orig_base_dir,
                        &qm_toml,
                        prev_mm_rho_cube.as_deref(),
                        prev_mm_pauli_cube.as_deref(),
                        None,
                    )?;
                    Ok(())
                })())
            } else {
                None
            };
            sync_root_status(mpi, "collective QM input staging", stage)?;
            let clock = Instant::now();
            let payload =
                crate::run::execute_ces_collective(&qm_toml, &qm_dir, mixed_mm_grids.as_ref())?;
            payload.map(|out| {
                iter_file_io_s += out.qm_file_io_s;
                Ok((
                    out.e_qm_embedded_ha,
                    out.e_ces_qm_ha,
                    out.qm_grids,
                    (clock.elapsed().as_secs_f64() - out.qm_file_io_s).max(0.),
                    out.qm_forces_ha_bohr,
                    qm_positions_bohr.clone(),
                ))
            })
        } else if mpi.is_root() {
            let res = with_serial_qm(|| -> Result<_, Box<dyn std::error::Error>> {
                fs::create_dir_all(&qm_dir)?;
                fs::create_dir_all(&mm_dir)?;

                // In `CubeFile` mode (#106 control), stage `rho_mm_in.cube` / `v_pauli_in.cube` and read
                // them back during QM SCF/relax. In `InMemory` mode (default), pass `mixed_mm_grids`
                // directly in memory with zero CUBE reads, while `qm_input.toml` references the previous
                // iteration's diagnostic `mm/{rho_mm,v_pauli}.cube` for standalone reproducibility.
                let stage_io_clock = Instant::now();
                let (rho_in_path, pauli_in_path) = match exchange_mode {
                    CesGridExchangeMode::CubeFile => {
                        let rho_p = if let Some(mm) = &mixed_mm_grids {
                            let p = iter_dir.join("rho_mm_in.cube");
                            write_flat_cube(
                                &p,
                                &prepared.cell,
                                &output_atoms,
                                dims,
                                &mm.rho_mm.values,
                                "rho_mm_in",
                            )?;
                            Some(p)
                        } else {
                            None
                        };
                        let pauli_p = if let Some(vp) =
                            mixed_mm_grids.as_ref().and_then(|m| m.v_pauli.as_ref())
                        {
                            let p = iter_dir.join("v_pauli_in.cube");
                            write_flat_cube(
                                &p,
                                &prepared.cell,
                                &output_atoms,
                                dims,
                                &vp.values,
                                "v_pauli_in",
                            )?;
                            Some(p)
                        } else {
                            None
                        };
                        (rho_p, pauli_p)
                    }
                    CesGridExchangeMode::InMemory => {
                        (prev_mm_rho_cube.clone(), prev_mm_pauli_cube.clone())
                    }
                };

                let qm_toml = iter_dir.join("qm_input.toml");
                write_iteration_qm_toml(
                    &orig_text,
                    &orig_base_dir,
                    &qm_toml,
                    rho_in_path.as_deref(),
                    pauli_in_path.as_deref(),
                    if iter > 0 && ces_cfg.qm_relax {
                        Some(&current_qm_frac)
                    } else {
                        None
                    },
                )?;
                iter_file_io_s += stage_io_clock.elapsed().as_secs_f64();

                let qm_clock = Instant::now();
                let in_mem_mm_ref = match exchange_mode {
                    CesGridExchangeMode::InMemory => mixed_mm_grids.as_ref(),
                    CesGridExchangeMode::CubeFile => None,
                };
                if ces_cfg.qm_relax && iter >= 1 {
                    let relax_dir = iter_dir.join("qm_relax");
                    fs::create_dir_all(&relax_dir)?;
                    let ext_disp_forces =
                        (!ces_cfg.bj_dispersion.is_empty()).then_some(last_f_disp_qm.as_slice());
                    qm_disp_applied = ext_disp_forces.is_some();
                    if exchange_mode == CesGridExchangeMode::CubeFile {
                        if rho_in_path.is_some() {
                            cube_reads += 1;
                        }
                        if pauli_in_path.is_some() {
                            cube_reads += 1;
                        }
                    }
                    // In outer-loop CES relaxation, hitting `[relax].max_steps` is normal partial
                    // relaxation between MD re-sampling passes as long as valid relaxed coordinates
                    // were written to `results.json`.
                    if let Err(err) = crate::relax::execute_with_external_forces(
                        &qm_toml,
                        &relax_dir,
                        false,
                        ext_disp_forces,
                        in_mem_mm_ref,
                    ) && read_relaxed_fractional(&relax_dir, current_qm_frac.len()).is_none()
                    {
                        return Err(Box::new(err));
                    }
                    if let Some(new_frac) =
                        read_relaxed_fractional(&relax_dir, current_qm_frac.len())
                    {
                        current_qm_frac = new_frac;
                        qm_relaxed = true;
                        let rewrite_io_clock = Instant::now();
                        write_iteration_qm_toml(
                            &orig_text,
                            &orig_base_dir,
                            &qm_toml,
                            rho_in_path.as_deref(),
                            pauli_in_path.as_deref(),
                            Some(&current_qm_frac),
                        )?;
                        iter_file_io_s += rewrite_io_clock.elapsed().as_secs_f64();
                    }
                }

                let (e_qm_emb, e_ces_qm, qm_grids, qm_file_io_s, qm_forces_ha_bohr) =
                    match exchange_mode {
                        CesGridExchangeMode::InMemory => {
                            let (_report, maybe_out) = crate::run::execute_with_ces_memory(
                                &qm_toml,
                                Some(&qm_dir),
                                &CesInMemoryRunOptions {
                                    embedding_override: in_mem_mm_ref,
                                    capture_qm_grids: true,
                                },
                            )?;
                            let qm_out = maybe_out.ok_or(
                                "in-memory QM SCF did not return QmScfExchangeOutput (unsupported QM driver route)",
                            )?;
                            qm_out.qm_grids.validate(&prepared.cell, dims)?;
                            (
                                qm_out.e_qm_embedded_ha,
                                qm_out.e_ces_qm_ha,
                                qm_out.qm_grids,
                                qm_out.qm_file_io_s,
                                qm_out.qm_forces_ha_bohr,
                            )
                        }
                        CesGridExchangeMode::CubeFile => {
                            if rho_in_path.is_some() {
                                // preflight + run each read rho_mm_cube in the #106 control path.
                                cube_reads += 2;
                            }
                            if pauli_in_path.is_some() {
                                cube_reads += 2;
                            }
                            let (_report, maybe_out) = crate::run::execute_with_ces_memory(
                                &qm_toml,
                                Some(&qm_dir),
                                &CesInMemoryRunOptions {
                                    embedding_override: None,
                                    capture_qm_grids: true,
                                },
                            )?;
                            let qm_write_io_s = maybe_out.as_ref().map_or(0.0, |o| o.qm_file_io_s);
                            let qm_forces = maybe_out.and_then(|o| o.qm_forces_ha_bohr);

                            let readback_clock = Instant::now();
                            let qm_results_text = fs::read_to_string(qm_dir.join("results.json"))?;
                            let qm_results: Value = serde_json::from_str(&qm_results_text)?;
                            let e_qm_emb = qm_results["total_energy"]["ha"]
                                .as_f64()
                                .or_else(|| qm_results["energies"]["total"]["ha"].as_f64())
                                .ok_or("missing QM total energy in iteration results.json")?;
                            let e_ces_qm = qm_results["energies"]["embedding"]["total_ha"]
                                .as_f64()
                                .unwrap_or(0.0);

                            let phi_qm_vals = volumetric_out::read_cube(
                                &qm_dir.join("electrostatic_potential.cube"),
                                &prepared.cell,
                                dims,
                            )
                            .map_err(|e| format!("iteration {iter}: {e}"))?;
                            let n_qm_vals = volumetric_out::read_cube(
                                &qm_dir.join("density.cube"),
                                &prepared.cell,
                                dims,
                            )
                            .map_err(|e| format!("iteration {iter}: {e}"))?;
                            cube_reads += 2;
                            let readback_s = readback_clock.elapsed().as_secs_f64();

                            let qm_grids = QmGridExchange {
                                phi_qm: CesScalarGrid::new_for_cell(
                                    "phi_qm",
                                    CesGridUnit::HartreePerE,
                                    &prepared.cell,
                                    dims,
                                    phi_qm_vals,
                                )?,
                                n_qm: CesScalarGrid::new_for_cell(
                                    "n_qm",
                                    CesGridUnit::ElectronsPerBohr3,
                                    &prepared.cell,
                                    dims,
                                    n_qm_vals,
                                )?,
                            };
                            qm_grids.validate(&prepared.cell, dims)?;
                            (
                                e_qm_emb,
                                e_ces_qm,
                                qm_grids,
                                qm_write_io_s + readback_s,
                                qm_forces,
                            )
                        }
                    };
                let qm_wall_s = qm_clock.elapsed().as_secs_f64();
                let iter_qm_s = (qm_wall_s - qm_file_io_s).max(0.0);
                iter_file_io_s += qm_file_io_s;

                let qm_positions_for_md: Vec<[f64; 3]> = current_qm_frac
                    .iter()
                    .map(|&f| prepared.cell.fractional_to_cartesian_bohr(f))
                    .collect();

                Ok((
                    e_qm_emb,
                    e_ces_qm,
                    qm_grids,
                    iter_qm_s,
                    qm_forces_ha_bohr,
                    qm_positions_for_md,
                ))
            });
            Some(res)
        } else {
            None
        };

        // Propagate rank-0 QM success/error status BEFORE any grid broadcast so non-root ranks
        // never hang waiting for `MPI_Bcast` when rank 0 errors.
        let synced_qm = sync_root_status(mpi, &format!("QM step (iteration {iter})"), root_qm_res)?;

        let (e_qm_emb, e_ces_qm, qm_grids, iter_qm_s, qm_forces_ha_bohr, qm_positions_for_md) =
            if let Some((
                e_qm_emb,
                e_ces_qm,
                mut qm_grids,
                iter_qm_s,
                qm_forces_ha_bohr,
                qm_positions_for_md,
            )) = synced_qm
            {
                if mpi.is_parallel() {
                    mpi.bcast_f64(&mut qm_grids.phi_qm.values, 0)?;
                    mpi.bcast_f64(&mut qm_grids.n_qm.values, 0)?;
                    let mut pos_flat = Vec::with_capacity(3 * qm_positions_for_md.len());
                    for p in &qm_positions_for_md {
                        pos_flat.extend_from_slice(p);
                    }
                    mpi.bcast_f64(&mut pos_flat, 0)?;
                }
                (
                    e_qm_emb,
                    e_ces_qm,
                    qm_grids,
                    iter_qm_s,
                    qm_forces_ha_bohr,
                    qm_positions_for_md,
                )
            } else {
                let mut phi_vals = vec![0.0_f64; n_total];
                let mut n_vals = vec![0.0_f64; n_total];
                let mut pos_flat = vec![0.0_f64; 3 * qm_species.len()];
                mpi.bcast_f64(&mut phi_vals, 0)?;
                mpi.bcast_f64(&mut n_vals, 0)?;
                mpi.bcast_f64(&mut pos_flat, 0)?;
                let qm_grids = QmGridExchange {
                    phi_qm: CesScalarGrid::new_for_cell(
                        "phi_qm",
                        CesGridUnit::HartreePerE,
                        &prepared.cell,
                        dims,
                        phi_vals,
                    )?,
                    n_qm: CesScalarGrid::new_for_cell(
                        "n_qm",
                        CesGridUnit::ElectronsPerBohr3,
                        &prepared.cell,
                        dims,
                        n_vals,
                    )?,
                };
                qm_grids.validate(&prepared.cell, dims)?;
                let mut qm_positions_for_md = Vec::with_capacity(qm_species.len());
                for idx in 0..qm_species.len() {
                    qm_positions_for_md.push([
                        pos_flat[3 * idx],
                        pos_flat[3 * idx + 1],
                        pos_flat[3 * idx + 2],
                    ]);
                }
                (0.0, 0.0, qm_grids, 0.0, None, qm_positions_for_md)
            };

        // 2. Run MD sampling in LAMMPS under QM grid + optional TIP4P + BJ dispersion forces
        //    (parallel across all MPI ranks when `mpi.size() > 1`).
        let md_out = run_lammps_md_step(
            &lammps,
            mpi,
            &mut persistent_session,
            session_mode,
            cached_lammps_script
                .as_ref()
                .map(|(dir, txt)| (dir.as_path(), txt.as_str())),
            &lmp_cfg,
            &ces_cfg,
            &prepared.cell,
            dims,
            &qm_species,
            &qm_positions_for_md,
            &qm_grids,
            &species_map,
        )?;
        if md_out.session_opened {
            session_opens += 1;
        }
        if md_out.session_reset {
            session_resets += 1;
        }

        // Double-counting-free energy ledger:
        // `md_out.e_mm_grid_ha` includes elec + Pauli + induction + BJ dispersion.
        // Subtracting `e_mm_grid_ha` gives pure MM-MM energy; adding `e_disp_qm_mm_ha` once
        // accounts for QM-MM dispersion without double counting electrostatic/Pauli coupling.
        let mut ledger = CesEnergyLedger::from_components(
            e_qm_emb,
            e_ces_qm,
            md_out.e_mm_total_ha,
            md_out.e_mm_grid_ha,
        );
        ledger.e_ces_total_ha += md_out.e_disp_qm_mm_ha;

        let new_rho = md_out.mm_grids.rho_mm.values.as_slice();
        let (next_rho_vals, rho_linf, rho_rms) = if let Some(prev) = &mixed_mm_grids {
            let prev_vals = prev.rho_mm.values.as_slice();
            let (mixed, linf) = mix_grid_linear(prev_vals, new_rho, ces_cfg.mixing_beta)?;
            let sum_sq: f64 = prev_vals
                .iter()
                .zip(new_rho.iter())
                .map(|(a, b)| (b - a).powi(2))
                .sum();
            let rms = (sum_sq / (prev_vals.len().max(1) as f64)).sqrt();
            (mixed, linf, rms)
        } else {
            let max_abs = new_rho.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let sum_sq: f64 = new_rho.iter().map(|v| v * v).sum();
            let rms = (sum_sq / (new_rho.len().max(1) as f64)).sqrt();
            (new_rho.to_vec(), max_abs, rms)
        };
        let next_pauli_vals = match (
            mixed_mm_grids.as_ref().and_then(|m| m.v_pauli.as_ref()),
            md_out.mm_grids.v_pauli.as_ref(),
        ) {
            (Some(prev), Some(curr)) => {
                Some(mix_grid_linear(&prev.values, &curr.values, ces_cfg.mixing_beta)?.0)
            }
            (None, Some(curr)) => Some(curr.values.clone()),
            _ => None,
        };

        let next_mm_grids = MmGridExchange {
            rho_mm: CesScalarGrid::new_for_cell(
                "rho_mm",
                CesGridUnit::ChargePerBohr3,
                &prepared.cell,
                dims,
                next_rho_vals,
            )?,
            v_pauli: next_pauli_vals
                .map(|vp| {
                    CesScalarGrid::new_for_cell(
                        "v_pauli",
                        CesGridUnit::Hartree,
                        &prepared.cell,
                        dims,
                        vp,
                    )
                })
                .transpose()?,
        };
        next_mm_grids.validate(&prepared.cell, dims)?;

        // Write CUBE files strictly as verification & visualization outputs (rank 0 only under MPI).
        let mm_cube_io_clock = Instant::now();
        let rho_out_cube = mm_dir.join("rho_mm.cube");
        let mm_io_root = if mpi.is_root() {
            let res = (|| -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
                write_flat_cube(
                    &rho_out_cube,
                    &prepared.cell,
                    &output_atoms,
                    dims,
                    &next_mm_grids.rho_mm.values,
                    "rho_mm_avg",
                )?;
                if let Some(vp) = &next_mm_grids.v_pauli {
                    let p = mm_dir.join("v_pauli.cube");
                    write_flat_cube(
                        &p,
                        &prepared.cell,
                        &output_atoms,
                        dims,
                        &vp.values,
                        "v_pauli_avg",
                    )?;
                    Ok(Some(p))
                } else {
                    Ok(None)
                }
            })();
            Some(res)
        } else {
            None
        };
        let pauli_out_cube = sync_root_status(
            mpi,
            &format!("MM diagnostic CUBE write (iteration {iter})"),
            mm_io_root,
        )?
        .flatten()
        .or_else(|| {
            next_mm_grids
                .v_pauli
                .as_ref()
                .map(|_| mm_dir.join("v_pauli.cube"))
        });
        iter_file_io_s += mm_cube_io_clock.elapsed().as_secs_f64();

        let iter_total_s = iter_clock.elapsed().as_secs_f64();
        total_session_setup_s += md_out.session_setup_s;
        total_file_io_s += iter_file_io_s;
        total_qm_s += iter_qm_s;
        total_md_s += md_out.md_s;

        let delta_e_int = prev_ledger.map(|p| ledger.delta_qm_internal_ha(&p));
        let mut conv_flag = [
            if mpi.is_root()
                && delta_e_int
                    .is_some_and(|de| de <= ces_cfg.energy_tol_ha && rho_rms <= ces_cfg.density_tol)
            {
                1_i64
            } else {
                0_i64
            },
        ];
        if mpi.is_parallel() {
            mpi.bcast_i64(&mut conv_flag, 0)?;
        }
        let iter_converged = conv_flag[0] != 0;

        let phi_qm_sha256 = sha256_f64_slice(&qm_grids.phi_qm.values);
        let n_qm_sha256 = sha256_f64_slice(&qm_grids.n_qm.values);
        let rho_mm_sha256 = sha256_f64_slice(&next_mm_grids.rho_mm.values);
        let v_pauli_sha256 = next_mm_grids
            .v_pauli
            .as_ref()
            .map(|vp| sha256_f64_slice(&vp.values));

        history.push(json!({
            "iteration": iter,
            "md_samples": md_out.samples_collected,
            "sampled_timesteps": md_out.sampled_timesteps,
            "qm_relaxed": qm_relaxed,
            "qm_dispersion_forces_applied_to_relax": qm_disp_applied,
            "e_qm_embedded_ha": ledger.e_qm_embedded_ha,
            "e_ces_qm_ha": ledger.e_ces_qm_ha,
            "e_qm_internal_ha": ledger.e_qm_internal_ha,
            "e_mm_total_ha": ledger.e_mm_total_ha,
            "e_mm_grid_ha": ledger.e_mm_grid_ha,
            "e_mm_pure_ha": ledger.e_mm_pure_ha,
            "e_disp_qm_mm_ha": md_out.e_disp_qm_mm_ha,
            "e_ces_total_ha": ledger.e_ces_total_ha,
            "raw_slab_dipole": md_out.raw_slab_dipole,
            "delta_qm_internal_ha": delta_e_int,
            "rho_mm_linf_e_per_bohr3": rho_linf,
            "rho_mm_rms_e_per_bohr3": rho_rms,
            "converged": iter_converged,
            "grid_digests": {
                "phi_qm_sha256": phi_qm_sha256,
                "n_qm_sha256": n_qm_sha256,
                "rho_mm_sha256": rho_mm_sha256,
                "v_pauli_sha256": v_pauli_sha256,
            },
            "mm_forces": {
                "first_sample": force_summary_json(md_out.first_sample_forces.as_ref()),
                "last_sample": force_summary_json(md_out.last_sample_forces.as_ref()),
            },
            "qm_forces_ha_bohr": qm_forces_ha_bohr,
            "timings": {
                "session_setup_s": md_out.session_setup_s,
                "file_io_s": iter_file_io_s,
                "qm_s": iter_qm_s,
                "md_s": md_out.md_s,
                "total_walltime_s": iter_total_s,
            },
        }));

        mixed_mm_grids = Some(next_mm_grids);
        prev_mm_rho_cube = Some(rho_out_cube);
        prev_mm_pauli_cube = pauli_out_cube;
        prev_ledger = Some(ledger);
        last_ledger = ledger;
        last_e_disp = md_out.e_disp_qm_mm_ha;
        last_f_disp_qm = md_out.f_disp_qm_ha_bohr;

        if iter_converged {
            converged = true;
            break;
        }
    }

    drop(persistent_session);

    let final_io_clock = Instant::now();
    let total_walltime_before_json = total_clock.elapsed().as_secs_f64();
    let iterations = history.len();
    let timings = CesWalltimeBreakdown {
        session_setup_s: total_session_setup_s,
        file_io_s: total_file_io_s,
        qm_s: total_qm_s,
        md_s: total_md_s,
        total_walltime_s: total_walltime_before_json,
    };
    let payload = json!({
        "schema": "dft-ces-1",
        "mode": ces_cfg.mode.name(),
        "qm_parallel": {"policy":if collective_qm {"collective"} else {"root"},
            "ranks":if collective_qm {mpi.size()} else {1}},
        "converged": converged,
        "iterations": iterations,
        "grid_dims": dims,
        "grid_points": n_total,
        "exchange": {
            "mode": exchange_mode.as_str(),
            "cube_reads": cube_reads,
            "cube_outputs_written": true,
            "axis_order": "C_z_fastest",
            "origin_bohr": [0.0, 0.0, 0.0],
            "units": {
                "phi_qm": CesGridUnit::HartreePerE.as_str(),
                "n_qm": CesGridUnit::ElectronsPerBohr3.as_str(),
                "rho_mm": CesGridUnit::ChargePerBohr3.as_str(),
                "v_pauli": CesGridUnit::Hartree.as_str(),
            },
        },
        "features": {
            "induction": ces_cfg.enable_induction && ces_cfg.mode == CesModeInput::DftCes2,
            "pauli_repulsion": ces_cfg.mode == CesModeInput::DftCes2 && !species_map.is_empty(),
            "tip4p_m_site": lmp_cfg.tip4p.is_some(),
            "slab_dipole_correction": ces_cfg.dipole_correction.as_ref().map(|d| json!({"axis": d.axis, "position_frac": d.position_frac})),
            "bj_dispersion_pairs": ces_cfg.bj_dispersion.len(),
            "qm_relax": ces_cfg.qm_relax,
        },
        "lammps": {
            "library_path": lammps_info.library_path,
            "library_source": lammps_info.library_source,
            "version": lammps_info.version,
            "version_code": lammps_info.version_code,
            "mpi_mode": lammps_info.mpi_mode,
            "mpi_ranks": mpi.size(),
            "units": lmp_cfg.units.to_lammps_units(),
            "working_dir": lmp_cfg.working_dir.as_str(),
            "session_mode": session_mode.as_str(),
            "session_reused": session_mode == CesLammpsSessionMode::ReuseResetInitialState
                && cached_lammps_script.is_some(),
            "session_opens": session_opens,
            "session_resets": session_resets,
        },
        "timings": {
            "session_setup_s": timings.session_setup_s,
            "file_io_s": timings.file_io_s,
            "qm_s": timings.qm_s,
            "md_s": timings.md_s,
            "total_walltime_s": timings.total_walltime_s,
        },
        "final_energies": {
            "e_qm_embedded_ha": last_ledger.e_qm_embedded_ha,
            "e_ces_qm_ha": last_ledger.e_ces_qm_ha,
            "e_qm_internal_ha": last_ledger.e_qm_internal_ha,
            "e_mm_total_ha": last_ledger.e_mm_total_ha,
            "e_mm_grid_ha": last_ledger.e_mm_grid_ha,
            "e_mm_pure_ha": last_ledger.e_mm_pure_ha,
            "e_disp_qm_mm_ha": last_e_disp,
            "e_ces_total_ha": last_ledger.e_ces_total_ha,
        },
        "qm_dispersion_forces_ha_bohr": last_f_disp_qm,
        "history": history,
        "provenance": {
            "implementation": "independent clean-room Rust (ADR 0068)",
            "references": [
                "Lim, Lee, Kim, J. Chem. Theory Comput. 2016, 12, 5088-5099 (doi:10.1021/acs.jctc.6b00469)",
                "Jang, Shin, Lim, Goddard, Kim, JACS Au 2025, 5, 2047-2058 (doi:10.1021/jacsau.5c00176)"
            ],
            "audited_repos": [
                "SeungJay/DFT-CES @ 08f2242106c0eb4af90c40228c1c986b27353b3e",
                "dft-ces/dft-ces2 @ 71b163934b0ba4218f7425fb406e86652504e76d"
            ]
        }
    });

    let final_io_root = if mpi.is_root() {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let serialized = serde_json::to_string_pretty(&payload)?;
            fs::write(out_dir.join("ces_results.json"), &serialized)?;
            fs::write(out_dir.join("results.json"), &serialized)?;
            Ok(())
        })();
        Some(res)
    } else {
        None
    };
    sync_root_status(mpi, "final results.json write", final_io_root)?;
    let final_io_s = final_io_clock.elapsed().as_secs_f64();
    let final_timings = CesWalltimeBreakdown {
        session_setup_s: total_session_setup_s,
        file_io_s: total_file_io_s + final_io_s,
        qm_s: total_qm_s,
        md_s: total_md_s,
        total_walltime_s: total_clock.elapsed().as_secs_f64(),
    };

    Ok(CesRunSummary {
        output_dir: out_dir,
        converged,
        iterations,
        mode: ces_cfg.mode,
        lammps: lammps_info,
        final_energies: last_ledger,
        e_disp_qm_mm_ha: last_e_disp,
        exchange_mode,
        session_mode,
        mpi_rank: mpi.rank(),
        mpi_ranks: mpi.size(),
        session_opens,
        session_resets,
        cube_reads,
        timings: final_timings,
    })
}
