//! T2 only. The archived ADR 0059 format has no digest linking H(R) to the
//! isolation/18³ hold-out evidence. Accept just the qualified pair until it does.
use super::{Context, RunError, err, sha256, write_header, write_mat3_csv};
use dft_engine::{
    response::subspace::RealSpaceHamiltonian,
    transport::wannier::{WsPoint, mgo_point},
};
use dft_numerics::linalg::ComplexMatrix;
use dft_units::HARTREE_IN_EV;
use serde_json::{Value, json};
use std::{fmt::Write as _, fs, path::Path};

pub(super) const SCOPE: &str =
    "Experimental 80 Ry rocksalt MgO O 2p, 14^3 training, Gamma 120^3, 300 K, VBM +0.05/-0.15 eV";
const HR_SHA: &str = "bdf41fb67677953e71acb86ba0a49d3ec616a60be21998070f498f6e8f22b0e6";
const META_SHA: &str = "6283c2d1fd8af94e85e1cbcd917a2327ff6c16dc8163465e2fa26c1a425b22a2";

fn read_export(path: &Path) -> Result<(RealSpaceHamiltonian, Value), RunError> {
    let raw = fs::read(path)?;
    let meta = fs::read(path.with_file_name("subspace.json"))?;
    if sha256(&raw) != HR_SHA || sha256(&meta) != META_SHA {
        return Err(err(
            1,
            "unqualified MgO subspace export: expected the paired 80 Ry 14^3 H(R) and subspace.json",
        ));
    }
    let doc: Value = serde_json::from_slice(&meta).map_err(|e| err(1, e))?;
    let parsed =
        dft_cli::negf::parse_hr_dat(std::str::from_utf8(&raw).map_err(|e| err(1, e))?, 1e-10)
            .map_err(|e| err(1, e))?;
    let mut hr = RealSpaceHamiltonian {
        num_wann: parsed.hamiltonian.num_wann,
        mesh: [14; 3],
        points: Vec::new(),
        hoppings: Vec::new(),
    };
    for b in parsed.hamiltonian.blocks {
        hr.points.push(WsPoint {
            r: b.r,
            degeneracy: b.degeneracy,
        });
        let mut m = ComplexMatrix::zeros(3, 3).map_err(|e| err(1, e))?;
        for i in 0..3 {
            for j in 0..3 {
                m[(i, j)] = b.matrix[(i, j)];
            }
        }
        hr.hoppings.push(m);
    }
    Ok((hr, doc))
}

pub(super) fn execute(
    ctx: &Context,
    run_id: &str,
    options: &Value,
    offsets: &[f64],
    path: &Path,
) -> Result<(), RunError> {
    let cfg = &ctx.config;
    if ctx.potentials.len() != 2
        || ctx.atoms.len() != 2
        || ctx.atoms[0].species != "Mg"
        || ctx.atoms[1].species != "O"
        || ctx.atoms[0].fractional_position != [0.; 3]
        || ctx.atoms[1].fractional_position != [0.5; 3]
        || ctx.options.functional.name() != "pbe"
        || ctx.options.cutoff_hartree != 40.
        || cfg.basis.kgrid != Some([6; 3])
        || cfg.basis.kshift != Some([0.5; 3])
        || ctx.smearing_ha.is_some()
        || cfg.nscf.is_some()
        || cfg.bands.is_some()
        || cfg.subspace.is_some()
    {
        return Err(err(
            1,
            "wannier_subspace requires the fixed-occupation 80 Ry PBE rocksalt MgO fixture with shifted 6^3 SCF and no additional band requests",
        ));
    }
    let path = ctx.inputs[0]
        .parent()
        .ok_or_else(|| err(1, "missing input directory"))?
        .join(path);
    let (hr, doc) = read_export(&path)?;
    for i in 0..2 {
        for key in ["species", "sha256"] {
            if ctx.pp_metadata[i][key] != doc["pseudopotentials"][i][key] {
                return Err(err(1, "UPFs do not match the MgO subspace export"));
            }
        }
    }
    let summary = &doc["summary"];
    let energy = |key: &str| {
        summary[key]
            .as_f64()
            .ok_or_else(|| err(1, "missing subspace band edge"))
    };
    let vbm = energy("valence_maximum_ha")?;
    let cbm = energy("conduction_minimum_ha")?;
    let mut csv = format!(
        "# run_id: {run_id}\n# wannier_subspace: {SCOPE}\n# sigma/tau S/(m*s), Seebeck V/K, kappa_e/tau W/(m*K*s)\n"
    );
    write_header(&mut csv);
    let mut points = Vec::new();
    for &offset in offsets {
        let p = mgo_point(&ctx.cell, &hr, vbm, cbm, 300., offset).map_err(|e| err(4, e))?;
        write!(
            csv,
            "300,{offset},{:.16e},{:.16e},ok,",
            p.mu_ha * HARTREE_IN_EV,
            vbm * HARTREE_IN_EV
        )
        .unwrap();
        for tensor in [&p.sigma_over_tau, &p.seebeck, &p.kappa_over_tau] {
            write_mat3_csv(&mut csv, tensor);
        }
        csv.push('\n');
        points.push(json!({"status":"ok","reason":null,"temperature_k":300.,"mu_relative_ev":offset,
          "mu_absolute_ev":p.mu_ha*HARTREE_IN_EV,"mu_absolute_hartree":p.mu_ha,"reference_energy_hartree":vbm,"reference_energy_ev":vbm*HARTREE_IN_EV,
          "sigma_over_tau_s_per_m_s":p.sigma_over_tau,"seebeck_v_per_k":p.seebeck,"kappa_e_over_tau_w_per_m_k_s":p.kappa_over_tau,
          "moments_au":{"l0":p.moments.l0,"l1":p.moments.l1,"l2":p.moments.l2},
          "diagnostics":{"gamma_vbm_error_ha":p.gamma_vbm_error_ha,"clusters_in_window":p.clusters,"multi_level_clusters_in_window":p.multiplets,"max_cluster_dim":p.max_dim,
            "max_cluster_spread_ha":p.max_spread_ha,"l0_solve_rel_residual":p.residual,"l0_condition_number":p.condition_number}}));
    }
    let output = json!({"schema_version":1,"kind":"baandi_transport_wannier_subspace_v1","run_id":run_id,
        "input_sha256":ctx.input_hash,"applied_options":options,"pseudopotentials":ctx.pp_metadata,
        "sampling":{"quadrature":"wannier_subspace","qualified_scope":SCOPE,"k_mesh":[120,120,120],"k_shift":[0,0,0],"k_points":1728000},
        "mu_reference":"vbm","subspace":{"hr_sha256":HR_SHA,"metadata_sha256":META_SHA,"source_input_sha256":doc["input_sha256"],
          "settings":doc["settings"],"scf":doc["scf"],"minimum_overlap":summary["min_overlap_eigenvalue"],"mean_spilling":summary["mean_spilling"],
          "max_nscf_residual_ha":summary["max_nscf_residual_ha"],"conduction_minimum_ha":cbm},
        "points":points});
    ctx.write("transport.csv", &csv)?;
    ctx.json("transport.json", &output)?;
    ctx.json("results.json", &output)
}
