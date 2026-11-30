//! Independent clean-room Rust DFT-CES and DFT-CES2 outer-loop driver (`baandi ces`,
//! ADRs 0064 & 0068).
//!
//! # Scientific Provenance & Clean-Room Status
//! Reproduces the published mean-field QM↔MD grid coupling order, Cloud-In-Cell (CIC) charge
//! gridding, DFT-CES2 induced-dipole polarization (`alpha_b`, `rho_bound = -div P`) and Pauli
//! repulsion (`a_b`, `sigma_b = ((2/pi)^(1/2) * alpha_b / 3)^(1/3)`), sign/unit conversions, and
//! double-counting-free energy accounting of:
//! - H.-K. Lim, H. Lee, H. Kim, *J. Chem. Theory Comput.* **2016**, 12(10), 5088–5099
//!   (`doi:10.1021/acs.jctc.6b00469`; repo `SeungJay/DFT-CES` `main` @ `08f2242106c0eb4af90c40228c1c986b27353b3e`).
//! - T. Jang, S.-J. Shin, H.-K. Lim, W. A. Goddard III, H. Kim, *JACS Au* **2025**, 5(4),
//!   2047–2058 (`doi:10.1021/jacsau.5c00176`; repo `dft-ces/dft-ces2` `main` @ `71b163934b0ba4218f7425fb406e86652504e76d`).
//!
//! No Quantum ESPRESSO source/patch code and no upstream DFT-CES/DFT-CES2 source code was copied
//! or translated. Driven via standard unmodified upstream `liblammps` (`fix external pf/callback`)
//! loaded at runtime by [`dft_lammps::LoadedLammps`].

use crate::{
    config::{CesConfig, CesModeInput, Config, LammpsMdConfig},
    run::volumetric_out::{self, OutputAtom},
};
use dft_geometry::Cell;
use dft_lammps::{LammpsUnitSystem, LoadedLammps, LoadedLammpsInfo, ResolveRequest};
use dft_physics::{
    ces::{
        CesEnergyLedger, CesMode, PauliSpeciesParams, accumulate_cic_in_place,
        bound_charge_from_polarization, build_ces2_mm_pauli_potential,
        compute_electric_field_and_sq_grids, gaussian_convolve_grid, mix_grid_linear,
        sample_grid_trilinear_and_gradient,
    },
    data::Array3,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
};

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
/// injecting `[embedding]` `rho_mm_cube` / `v_pauli_cube`.
fn write_iteration_qm_toml(
    orig_toml_text: &str,
    orig_base_dir: &Path,
    qm_toml_path: &Path,
    rho_mm_cube: Option<&Path>,
    v_pauli_cube: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut doc: toml::Value = toml::from_str(orig_toml_text)?;
    let root = doc
        .as_table_mut()
        .ok_or("input TOML root must be a table")?;

    root.remove("md");
    root.remove("ces");
    root.remove("task");

    // Rebase pseudopotential paths against the original input file's directory.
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

    // Ensure [output.volumetric] exports both `density` and `electrostatic_potential` in `.cube`.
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

struct MdSampleOutput {
    rho_mm_e_per_bohr3: Vec<f64>,
    v_pauli_ha: Option<Vec<f64>>,
    e_mm_total_ha: f64,
    e_mm_grid_ha: f64,
    samples_collected: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_lammps_md_step(
    lammps: &LoadedLammps,
    lmp_cfg: &LammpsMdConfig,
    ces_cfg: &CesConfig,
    orig_base_dir: &Path,
    cell: &Cell,
    dims: [usize; 3],
    phi_qm_ha_per_e: &[f64],
    n_qm_bohr3: &[f64],
    species_map: &BTreeMap<i32, PauliSpeciesParams>,
) -> Result<MdSampleOutput, Box<dyn std::error::Error>> {
    let mode = ces_cfg.mode.to_physics_mode();
    let units: LammpsUnitSystem = lmp_cfg.units.to_lammps_units();
    let inv_len_to_bohr = 1.0 / units.bohr_to_length();
    let ha_to_e = units.hartree_to_energy();
    let e_to_ha = 1.0 / ha_to_e;
    let ha_bohr_to_f = units.hartree_per_bohr_to_force();

    let n_total = dims[0] * dims[1] * dims[2];
    let voxel_vol = cell.volume_bohr3() / (n_total as f64);

    // Precompute DFT-CES2 QM grids once before launching MD steps.
    let mut blurred_qm_by_type: BTreeMap<i32, (PauliSpeciesParams, Vec<f64>)> = BTreeMap::new();
    let mut e_sq_qm_grid: Option<Vec<f64>> = None;
    if mode == CesMode::DftCes2 {
        for (&type_id, params) in species_map {
            let blurred =
                gaussian_convolve_grid(n_qm_bohr3, dims, cell, params.pauli_radius_bohr())?;
            blurred_qm_by_type.insert(type_id, (params.clone(), blurred));
        }
        if ces_cfg.enable_induction && !species_map.is_empty() {
            let (_, esq) = compute_electric_field_and_sq_grids(phi_qm_ha_per_e, dims, cell)?;
            e_sq_qm_grid = Some(esq);
        }
    }

    let mut session = lammps.open_session(&["-log", "none", "-screen", "none"])?;
    if let Some(script_raw) = &lmp_cfg.input_script {
        let script_path = PathBuf::from(rebase_path_str(script_raw, orig_base_dir));
        session.run_input_file(&script_path)?;
    }

    let evaluate_forces = |view: &mut dft_lammps::StepCallbackView<'_>,
                           accumulate: bool,
                           rho_perm: &mut [f64],
                           pol_accum: &mut [Vec<f64>; 3],
                           species_accum: &mut BTreeMap<i32, Vec<f64>>,
                           inv_voxel_super: f64|
     -> f64 {
        let mut total_u_ha = 0.0_f64;
        for i in 0..view.positions.len() {
            let pos_bohr = [
                view.positions[i][0] * inv_len_to_bohr,
                view.positions[i][1] * inv_len_to_bohr,
                view.positions[i][2] * inv_len_to_bohr,
            ];
            let frac = cell.cartesian_bohr_to_fractional(pos_bohr);
            let q = view.charges[i];
            let atom_type = view.types[i];

            let mut f_ha_bohr = [0.0_f64; 3];
            let mut e_field = [0.0_f64; 3];
            if let Ok((phi_val, grad_phi)) =
                sample_grid_trilinear_and_gradient(phi_qm_ha_per_e, dims, cell, frac)
            {
                // U_elec = +q * phi_QM, F_elec = -q * grad(phi_QM)
                total_u_ha += q * phi_val;
                for a in 0..3 {
                    e_field[a] = -grad_phi[a];
                    f_ha_bohr[a] += -q * grad_phi[a];
                }
            }

            if mode == CesMode::DftCes2
                && let Some((params, blurred_rho)) = blurred_qm_by_type.get(&atom_type)
            {
                if params.repulsion_a_ha_bohr3 > 0.0
                    && let Ok((rho_hat, grad_rho_hat)) =
                        sample_grid_trilinear_and_gradient(blurred_rho, dims, cell, frac)
                {
                    let rho_pos = rho_hat.max(0.0);
                    total_u_ha += params.repulsion_a_ha_bohr3 * rho_pos;
                    for a in 0..3 {
                        f_ha_bohr[a] += -params.repulsion_a_ha_bohr3 * grad_rho_hat[a];
                    }
                }
                if ces_cfg.enable_induction
                    && params.polarizability_alpha_bohr3 > 0.0
                    && let Some(esq_grid) = &e_sq_qm_grid
                    && let Ok((esq_val, grad_esq)) =
                        sample_grid_trilinear_and_gradient(esq_grid, dims, cell, frac)
                {
                    // U_ind = -1/2 * alpha * |E|^2, F_ind = +1/2 * alpha * grad(|E|^2)
                    let half_alpha = 0.5 * params.polarizability_alpha_bohr3;
                    total_u_ha += -half_alpha * esq_val;
                    for a in 0..3 {
                        f_ha_bohr[a] += half_alpha * grad_esq[a];
                    }
                    if accumulate {
                        for a in 0..3 {
                            let p_a = params.polarizability_alpha_bohr3 * e_field[a];
                            accumulate_cic_in_place(
                                &mut pol_accum[a],
                                dims,
                                frac,
                                p_a * inv_voxel_super,
                            );
                        }
                    }
                }
                if accumulate && let Some(sp_grid) = species_accum.get_mut(&atom_type) {
                    accumulate_cic_in_place(sp_grid, dims, frac, inv_voxel_super);
                }
            }

            if accumulate && q != 0.0 {
                accumulate_cic_in_place(rho_perm, dims, frac, q * inv_voxel_super);
            }

            view.forces_out[i] = [
                f_ha_bohr[0] * ha_bohr_to_f,
                f_ha_bohr[1] * ha_bohr_to_f,
                f_ha_bohr[2] * ha_bohr_to_f,
            ];
        }
        total_u_ha
    };

    let mut rho_perm_accum = vec![0.0_f64; n_total];
    let mut pol_accum = [
        vec![0.0_f64; n_total],
        vec![0.0_f64; n_total],
        vec![0.0_f64; n_total],
    ];
    let mut species_accum: BTreeMap<i32, Vec<f64>> = species_map
        .keys()
        .map(|&tid| (tid, vec![0.0_f64; n_total]))
        .collect();
    let inv_voxel_super = 1.0 / (voxel_vol * (lmp_cfg.supercell_factor as f64));

    // Phase 1: Equilibration (forces applied, grids NOT accumulated).
    if lmp_cfg.equil_steps > 0 {
        session.run_with_external_callback(&lmp_cfg.fix_id, lmp_cfg.equil_steps, |mut view| {
            let u_ha = evaluate_forces(
                &mut view,
                false,
                &mut rho_perm_accum,
                &mut pol_accum,
                &mut species_accum,
                inv_voxel_super,
            );
            u_ha * ha_to_e
        })?;
    }

    // Phase 2: Production averaging.
    let mut step_counter = 0_u64;
    let mut samples_collected = 0_usize;
    let mut sum_e_grid_ha = 0.0_f64;
    let sample_every = lmp_cfg.sample_interval;
    session.run_with_external_callback(&lmp_cfg.fix_id, lmp_cfg.average_steps, |mut view| {
        step_counter += 1;
        let do_sample = step_counter.is_multiple_of(sample_every);
        let u_ha = evaluate_forces(
            &mut view,
            do_sample,
            &mut rho_perm_accum,
            &mut pol_accum,
            &mut species_accum,
            inv_voxel_super,
        );
        if do_sample {
            samples_collected += 1;
            sum_e_grid_ha += u_ha;
        }
        u_ha * ha_to_e
    })?;

    if samples_collected == 0 {
        return Err(
            "MD averaging collected 0 samples (check average_steps >= sample_interval)".into(),
        );
    }

    let inv_samples = 1.0 / (samples_collected as f64);
    for v in &mut rho_perm_accum {
        *v *= inv_samples;
    }
    let e_mm_grid_ha = sum_e_grid_ha * inv_samples;
    let e_mm_total_ha = session.get_thermo("pe")? * e_to_ha;

    let mut rho_mm = rho_perm_accum;
    let mut v_pauli_ha = None;

    if mode == CesMode::DftCes2 {
        if ces_cfg.enable_induction && !species_map.is_empty() {
            for comp in &mut pol_accum {
                for v in comp.iter_mut() {
                    *v *= inv_samples;
                }
            }
            let rho_bound = bound_charge_from_polarization(&pol_accum, dims, cell)?;
            for (dst, &rb) in rho_mm.iter_mut().zip(rho_bound.iter()) {
                *dst += rb;
            }
        }
        if !species_map.is_empty() {
            for grid in species_accum.values_mut() {
                for v in grid.iter_mut() {
                    *v *= inv_samples;
                }
            }
            let pairs: Vec<(&PauliSpeciesParams, &[f64])> = species_map
                .iter()
                .filter_map(|(tid, p)| species_accum.get(tid).map(|g| (p, g.as_slice())))
                .collect();
            v_pauli_ha = Some(build_ces2_mm_pauli_potential(&pairs, dims, cell)?);
        }
    }

    if ces_cfg.charge_smearing_bohr > 0.0 {
        rho_mm = gaussian_convolve_grid(&rho_mm, dims, cell, ces_cfg.charge_smearing_bohr)?;
    }

    Ok(MdSampleOutput {
        rho_mm_e_per_bohr3: rho_mm,
        v_pauli_ha,
        e_mm_total_ha,
        e_mm_grid_ha,
        samples_collected,
    })
}

/// Execute `baandi ces input.toml [--config FILE] [--output-dir DIR]` end-to-end.
pub fn execute(opts: &CesRunOptions<'_>) -> Result<CesRunSummary, Box<dyn std::error::Error>> {
    let orig_text = fs::read_to_string(opts.input)?;
    let config = Config::parse_at(&orig_text, opts.input)?;
    let orig_base_dir = base_dir_of(opts.input);
    let prepared = config.prepare()?;
    let dims = config.resolved_fft_grid_dims(&prepared)?;
    let n_total = dims[0] * dims[1] * dims[2];

    let lmp_cfg = config
        .md
        .as_ref()
        .and_then(|m| m.lammps.clone())
        .unwrap_or_default();
    let ces_cfg = config.ces.clone().unwrap_or_default();
    let species_map = resolve_pauli_species(&lmp_cfg, &ces_cfg)?;

    // Resolve and open liblammps BEFORE running any QM SCF (strict fail-closed, zero download).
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

    println!(
        "DFT-CES ({}) using liblammps '{}' (version {}, mpi_mode={}, source={})",
        ces_cfg.mode.name(),
        lammps_info.library_path.display(),
        lammps_info.version,
        lammps_info.mpi_mode,
        lammps_info.library_source
    );

    let out_dir = opts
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
    fs::create_dir_all(&out_dir)?;

    // Build OutputAtom metadata once for writing `.cube` grids.
    let mut output_atoms = Vec::with_capacity(config.system.atoms.len());
    for atom in &config.system.atoms {
        let z_num = volumetric_out::atomic_number(&atom.species).unwrap_or(1);
        output_atoms.push(OutputAtom {
            atomic_number: z_num,
            valence_charge: z_num as f64,
            position_bohr: prepared.cell.fractional_to_cartesian_bohr(atom.fractional),
        });
    }

    let mut mixed_rho_mm: Option<Vec<f64>> = None;
    let mut mixed_v_pauli: Option<Vec<f64>> = None;
    let mut prev_ledger: Option<CesEnergyLedger> = None;
    let mut converged = false;
    let mut history = Vec::new();
    let mut last_ledger = CesEnergyLedger::from_components(0.0, 0.0, 0.0, 0.0);

    for iter in 0..ces_cfg.max_iterations {
        let iter_dir = out_dir.join(format!("iter_{iter:02}"));
        let qm_dir = iter_dir.join("qm");
        let mm_dir = iter_dir.join("mm");
        fs::create_dir_all(&qm_dir)?;
        fs::create_dir_all(&mm_dir)?;

        let rho_in_path = if let Some(rho) = &mixed_rho_mm {
            let p = iter_dir.join("rho_mm_in.cube");
            write_flat_cube(&p, &prepared.cell, &output_atoms, dims, rho, "rho_mm_in")?;
            Some(p)
        } else {
            None
        };
        let pauli_in_path = if let Some(vp) = &mixed_v_pauli {
            let p = iter_dir.join("v_pauli_in.cube");
            write_flat_cube(&p, &prepared.cell, &output_atoms, dims, vp, "v_pauli_in")?;
            Some(p)
        } else {
            None
        };

        let qm_toml = iter_dir.join("qm_input.toml");
        write_iteration_qm_toml(
            &orig_text,
            &orig_base_dir,
            &qm_toml,
            rho_in_path.as_deref(),
            pauli_in_path.as_deref(),
        )?;

        // 1. Run QM SCF through BAANDI's production driver.
        crate::run::execute(&qm_toml, Some(&qm_dir))?;

        let qm_results_text = fs::read_to_string(qm_dir.join("results.json"))?;
        let qm_results: Value = serde_json::from_str(&qm_results_text)?;
        let e_qm_emb = qm_results["total_energy"]["ha"]
            .as_f64()
            .or_else(|| qm_results["energies"]["total"]["ha"].as_f64())
            .ok_or("missing QM total energy in iteration results.json")?;
        let e_ces_qm = qm_results["energies"]["embedding"]["total_ha"]
            .as_f64()
            .unwrap_or(0.0);

        let phi_qm = volumetric_out::read_cube(
            &qm_dir.join("electrostatic_potential.cube"),
            &prepared.cell,
            dims,
        )
        .map_err(|e| format!("iteration {iter}: {e}"))?;
        let n_qm = volumetric_out::read_cube(&qm_dir.join("density.cube"), &prepared.cell, dims)
            .map_err(|e| format!("iteration {iter}: {e}"))?;

        // 2. Run MD sampling in LAMMPS under QM grid forces.
        let md_out = run_lammps_md_step(
            &lammps,
            &lmp_cfg,
            &ces_cfg,
            &orig_base_dir,
            &prepared.cell,
            dims,
            &phi_qm,
            &n_qm,
            &species_map,
        )?;

        let ledger = CesEnergyLedger::from_components(
            e_qm_emb,
            e_ces_qm,
            md_out.e_mm_total_ha,
            md_out.e_mm_grid_ha,
        );

        let (next_rho, rho_linf) = if let Some(prev) = &mixed_rho_mm {
            mix_grid_linear(prev, &md_out.rho_mm_e_per_bohr3, ces_cfg.mixing_beta)?
        } else {
            let max_abs = md_out
                .rho_mm_e_per_bohr3
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            (md_out.rho_mm_e_per_bohr3.clone(), max_abs)
        };
        let next_pauli = match (&mixed_v_pauli, &md_out.v_pauli_ha) {
            (Some(prev), Some(curr)) => Some(mix_grid_linear(prev, curr, ces_cfg.mixing_beta)?.0),
            (None, Some(curr)) => Some(curr.clone()),
            _ => None,
        };

        write_flat_cube(
            &mm_dir.join("rho_mm.cube"),
            &prepared.cell,
            &output_atoms,
            dims,
            &next_rho,
            "rho_mm_avg",
        )?;
        if let Some(vp) = &next_pauli {
            write_flat_cube(
                &mm_dir.join("v_pauli.cube"),
                &prepared.cell,
                &output_atoms,
                dims,
                vp,
                "v_pauli_avg",
            )?;
        }

        let delta_e_int = prev_ledger.map(|p| ledger.delta_qm_internal_ha(&p));
        let iter_converged = delta_e_int
            .is_some_and(|de| de <= ces_cfg.energy_tol_ha && rho_linf <= ces_cfg.density_tol);

        history.push(json!({
            "iteration": iter,
            "md_samples": md_out.samples_collected,
            "e_qm_embedded_ha": ledger.e_qm_embedded_ha,
            "e_ces_qm_ha": ledger.e_ces_qm_ha,
            "e_qm_internal_ha": ledger.e_qm_internal_ha,
            "e_mm_total_ha": ledger.e_mm_total_ha,
            "e_mm_grid_ha": ledger.e_mm_grid_ha,
            "e_mm_pure_ha": ledger.e_mm_pure_ha,
            "e_ces_total_ha": ledger.e_ces_total_ha,
            "delta_qm_internal_ha": delta_e_int,
            "rho_mm_linf_e_per_bohr3": rho_linf,
            "converged": iter_converged,
        }));

        mixed_rho_mm = Some(next_rho);
        mixed_v_pauli = next_pauli;
        prev_ledger = Some(ledger);
        last_ledger = ledger;

        if iter_converged {
            converged = true;
            break;
        }
    }

    let iterations = history.len();
    let payload = json!({
        "schema": "dft-ces-1",
        "mode": ces_cfg.mode.name(),
        "converged": converged,
        "iterations": iterations,
        "grid_dims": dims,
        "grid_points": n_total,
        "lammps": {
            "library_path": lammps_info.library_path,
            "library_source": lammps_info.library_source,
            "version": lammps_info.version,
            "version_code": lammps_info.version_code,
            "mpi_mode": lammps_info.mpi_mode,
            "units": lmp_cfg.units.to_lammps_units(),
        },
        "final_energies": {
            "e_qm_embedded_ha": last_ledger.e_qm_embedded_ha,
            "e_ces_qm_ha": last_ledger.e_ces_qm_ha,
            "e_qm_internal_ha": last_ledger.e_qm_internal_ha,
            "e_mm_total_ha": last_ledger.e_mm_total_ha,
            "e_mm_grid_ha": last_ledger.e_mm_grid_ha,
            "e_mm_pure_ha": last_ledger.e_mm_pure_ha,
            "e_ces_total_ha": last_ledger.e_ces_total_ha,
        },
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

    let serialized = serde_json::to_string_pretty(&payload)?;
    fs::write(out_dir.join("ces_results.json"), &serialized)?;
    fs::write(out_dir.join("results.json"), &serialized)?;

    Ok(CesRunSummary {
        output_dir: out_dir,
        converged,
        iterations,
        mode: ces_cfg.mode,
        lammps: lammps_info,
        final_energies: last_ledger,
    })
}
