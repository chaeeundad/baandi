//! Independent clean-room Rust DFT-CES and DFT-CES2 outer-loop driver (`baandi ces`,
//! ADRs 0064 & 0068).
//!
//! # Scientific Provenance & Clean-Room Status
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
        BjDispersionPair, CesEnergyLedger, CesMode, PauliSpeciesParams, Tip4pGeometry,
        accumulate_cic_in_place, apply_slab_dipole_correction, bound_charge_from_polarization,
        build_ces2_mm_pauli_potential, compute_electric_field_and_sq_grids,
        evaluate_bj_dispersion_qm_mm, gaussian_convolve_grid, mix_grid_linear,
        sample_grid_trilinear_and_gradient,
    },
    data::Array3,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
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
    pub e_disp_qm_mm_ha: f64,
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

    if let Some(fracs) = updated_qm_frac
        && let Some(atoms) = root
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

struct MdSampleOutput {
    rho_mm_e_per_bohr3: Vec<f64>,
    v_pauli_ha: Option<Vec<f64>>,
    e_mm_total_ha: f64,
    e_mm_grid_ha: f64,
    e_disp_qm_mm_ha: f64,
    f_disp_qm_ha_bohr: Vec<[f64; 3]>,
    raw_slab_dipole: Option<f64>,
    samples_collected: usize,
    sampled_timesteps: Vec<i64>,
}

#[allow(clippy::too_many_arguments)]
fn run_lammps_md_step(
    lammps: &LoadedLammps,
    lmp_cfg: &LammpsMdConfig,
    ces_cfg: &CesConfig,
    orig_base_dir: &Path,
    cell: &Cell,
    dims: [usize; 3],
    qm_species: &[String],
    qm_positions_bohr: &[[f64; 3]],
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

    struct AccumState {
        rho_perm: Vec<f64>,
        pol: [Vec<f64>; 3],
        species: BTreeMap<i32, Vec<f64>>,
        f_disp_qm: Vec<[f64; 3]>,
        sum_e_grid_ha: f64,
        sum_e_disp_ha: f64,
        samples: usize,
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
    };

    let inv_voxel_super = 1.0 / (voxel_vol * (lmp_cfg.supercell_factor as f64));
    let mut id_to_local: HashMap<i64, usize> = HashMap::new();
    let mut mm_pos_bohr_buf: Vec<[f64; 3]> = Vec::new();
    let mut f_step_ha_bohr: Vec<[f64; 3]> = Vec::new();

    let mut evaluate_step = |view: &mut dft_lammps::StepCallbackView<'_>,
                             do_sample: bool,
                             acc: &mut AccumState|
     -> f64 {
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
                let h1_idx = *id_to_local.get(&(id_o + 1))?;
                let h2_idx = *id_to_local.get(&(id_o + 2))?;
                if view.types[h1_idx] == h_type && view.types[h2_idx] == h_type {
                    let r_m = geom.compute_m_site_bohr(
                        cell,
                        pos_o,
                        mm_pos_bohr_buf[h1_idx],
                        mm_pos_bohr_buf[h2_idx],
                    );
                    Some((h1_idx, h2_idx, geom, r_m))
                } else {
                    None
                }
            });

            let (frac_elec, pos_elec_is_m) = if let Some((_, _, _, r_m)) = tip4p_match {
                (cell.cartesian_bohr_to_fractional(r_m), true)
            } else {
                (frac_o, false)
            };

            let mut f_elec_ind = [0.0_f64; 3];
            let mut f_pauli = [0.0_f64; 3];
            let mut e_field = [0.0_f64; 3];

            if let Ok((phi_val, grad_phi)) =
                sample_grid_trilinear_and_gradient(phi_qm_ha_per_e, dims, cell, frac_elec)
            {
                total_u_ha += q * phi_val;
                for a in 0..3 {
                    e_field[a] = -grad_phi[a];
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
                if ces_cfg.enable_induction
                    && params.polarizability_alpha_bohr3 > 0.0
                    && let Some(esq_grid) = &e_sq_qm_grid
                    && let Ok((esq_val, grad_esq)) =
                        sample_grid_trilinear_and_gradient(esq_grid, dims, cell, frac_elec)
                {
                    let half_alpha = 0.5 * params.polarizability_alpha_bohr3;
                    total_u_ha += -half_alpha * esq_val;
                    for a in 0..3 {
                        f_elec_ind[a] += half_alpha * grad_esq[a];
                    }
                    if do_sample {
                        // Scale by 1/2 (effective linear-response polarization P_eff = 0.5 * alpha * E_QM,
                        // matching DFT-CES2 `Polar2 = Polar / 2` in `fix_gridforce.cpp`) so the QM
                        // embedding energy int(phi_QM * rho_bound) = -0.5 * alpha * |E_QM|^2 includes
                        // the MM solvent self-polarization energy cost.
                        for (a, &ef) in e_field.iter().enumerate() {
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

            if pos_elec_is_m && let Some((h1_idx, h2_idx, geom, _)) = tip4p_match {
                let (f_o, f_h1, f_h2) = geom.distribute_forces(f_elec_ind, f_pauli);
                for a in 0..3 {
                    f_step_ha_bohr[i][a] += f_o[a];
                    f_step_ha_bohr[h1_idx][a] += f_h1[a];
                    f_step_ha_bohr[h2_idx][a] += f_h2[a];
                }
            } else {
                for a in 0..3 {
                    f_step_ha_bohr[i][a] += f_elec_ind[a] + f_pauli[a];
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

        if do_sample {
            acc.samples += 1;
            acc.sum_e_grid_ha += total_u_ha;
            acc.sum_e_disp_ha += step_disp_ha;
        }
        total_u_ha
    };

    // Phase 0: Fail-closed verification that `fix_modify <fix_id> energy yes` is active so
    // `pe(t) - E_grid(t)` subtracts the exact external energy tallied into `pe(t)`.
    session.verify_fix_external_energy_included(&lmp_cfg.fix_id, |mut view| {
        evaluate_step(&mut view, false, &mut accum) * ha_to_e
    })?;

    // Phase 1: Equilibration (forces applied, grids NOT accumulated).
    if lmp_cfg.equil_steps > 0 {
        session.run_with_external_callback_options(
            &lmp_cfg.fix_id,
            lmp_cfg.equil_steps,
            true,
            false,
            |mut view| evaluate_step(&mut view, false, &mut accum) * ha_to_e,
        )?;
    }

    // Phase 2: Production averaging strictly keyed by completed MD timestep relative to
    // `prod_start_step`. Setup callbacks (`timestep == prod_start_step`) still apply physical
    // forces but are never counted as production samples. Each eligible sample frame runs to
    // completion so LAMMPS tallies `pe(t)` (including `fix_external_set_energy_global`) before
    // Rust reads `pe(t)` for that exact frame.
    let prod_start_step = session.get_thermo("step")?.round() as i64;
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
        sum_e_mm_total_ha += session.get_thermo("pe")? * e_to_ha;
    }

    if remainder > 0 {
        session.run_with_external_callback_window(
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
        )?;
    }

    if accum.samples == 0 {
        return Err(
            "MD averaging collected 0 samples (check average_steps >= sample_interval)".into(),
        );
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

    Ok(MdSampleOutput {
        rho_mm_e_per_bohr3: rho_mm,
        v_pauli_ha,
        e_mm_total_ha,
        e_mm_grid_ha,
        e_disp_qm_mm_ha,
        f_disp_qm_ha_bohr: accum.f_disp_qm,
        raw_slab_dipole,
        samples_collected: accum.samples,
        sampled_timesteps,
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

    if ces_cfg.qm_relax && config.relax.is_none() {
        return Err("ces.qm_relax = true requires a [relax] table in the input file".into());
    }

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

    let qm_species: Vec<String> = config
        .system
        .atoms
        .iter()
        .map(|a| a.species.clone())
        .collect();
    let mut current_qm_frac: Vec<[f64; 3]> =
        config.system.atoms.iter().map(|a| a.fractional).collect();

    let mut mixed_rho_mm: Option<Vec<f64>> = None;
    let mut mixed_v_pauli: Option<Vec<f64>> = None;
    let mut prev_ledger: Option<CesEnergyLedger> = None;
    let mut converged = false;
    let mut history = Vec::new();
    let mut last_ledger = CesEnergyLedger::from_components(0.0, 0.0, 0.0, 0.0);
    let mut last_e_disp = 0.0_f64;
    let mut last_f_disp_qm = vec![[0.0_f64; 3]; qm_species.len()];

    for iter in 0..ces_cfg.max_iterations {
        let iter_dir = out_dir.join(format!("iter_{iter:02}"));
        let qm_dir = iter_dir.join("qm");
        let mm_dir = iter_dir.join("mm");
        fs::create_dir_all(&qm_dir)?;
        fs::create_dir_all(&mm_dir)?;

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
            if iter > 0 && ces_cfg.qm_relax {
                Some(&current_qm_frac)
            } else {
                None
            },
        )?;

        // 1. Run QM SCF (or ionic relaxation when ces.qm_relax = true on iter >= 1).
        let mut qm_relaxed = false;
        let mut qm_disp_applied = false;
        if ces_cfg.qm_relax && iter >= 1 {
            let relax_dir = iter_dir.join("qm_relax");
            fs::create_dir_all(&relax_dir)?;
            let ext_disp_forces =
                (!ces_cfg.bj_dispersion.is_empty()).then_some(last_f_disp_qm.as_slice());
            qm_disp_applied = ext_disp_forces.is_some();
            // In outer-loop CES relaxation, hitting `[relax].max_steps` is normal partial
            // relaxation between MD re-sampling passes as long as valid relaxed coordinates
            // were written to `results.json`.
            if let Err(err) = crate::relax::execute_with_external_forces(
                &qm_toml,
                &relax_dir,
                false,
                ext_disp_forces,
            ) && read_relaxed_fractional(&relax_dir, current_qm_frac.len()).is_none()
            {
                return Err(Box::new(err));
            }
            if let Some(new_frac) = read_relaxed_fractional(&relax_dir, current_qm_frac.len()) {
                current_qm_frac = new_frac;
                qm_relaxed = true;
                write_iteration_qm_toml(
                    &orig_text,
                    &orig_base_dir,
                    &qm_toml,
                    rho_in_path.as_deref(),
                    pauli_in_path.as_deref(),
                    Some(&current_qm_frac),
                )?;
            }
        }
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

        let qm_positions_for_md: Vec<[f64; 3]> = current_qm_frac
            .iter()
            .map(|&f| prepared.cell.fractional_to_cartesian_bohr(f))
            .collect();

        // 2. Run MD sampling in LAMMPS under QM grid + optional TIP4P + BJ dispersion forces.
        let md_out = run_lammps_md_step(
            &lammps,
            &lmp_cfg,
            &ces_cfg,
            &orig_base_dir,
            &prepared.cell,
            dims,
            &qm_species,
            &qm_positions_for_md,
            &phi_qm,
            &n_qm,
            &species_map,
        )?;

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

        let (next_rho, rho_linf, rho_rms) = if let Some(prev) = &mixed_rho_mm {
            let (mixed, linf) =
                mix_grid_linear(prev, &md_out.rho_mm_e_per_bohr3, ces_cfg.mixing_beta)?;
            let sum_sq: f64 = prev
                .iter()
                .zip(md_out.rho_mm_e_per_bohr3.iter())
                .map(|(a, b)| (b - a).powi(2))
                .sum();
            let rms = (sum_sq / (prev.len().max(1) as f64)).sqrt();
            (mixed, linf, rms)
        } else {
            let max_abs = md_out
                .rho_mm_e_per_bohr3
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let sum_sq: f64 = md_out.rho_mm_e_per_bohr3.iter().map(|v| v * v).sum();
            let rms = (sum_sq / (md_out.rho_mm_e_per_bohr3.len().max(1) as f64)).sqrt();
            (md_out.rho_mm_e_per_bohr3.clone(), max_abs, rms)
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
            .is_some_and(|de| de <= ces_cfg.energy_tol_ha && rho_rms <= ces_cfg.density_tol);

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
        }));

        mixed_rho_mm = Some(next_rho);
        mixed_v_pauli = next_pauli;
        prev_ledger = Some(ledger);
        last_ledger = ledger;
        last_e_disp = md_out.e_disp_qm_mm_ha;
        last_f_disp_qm = md_out.f_disp_qm_ha_bohr;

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
            "units": lmp_cfg.units.to_lammps_units(),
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
        e_disp_qm_mm_ha: last_e_disp,
    })
}
