//! `baandi crpa` (R4B-CRPA slice 1, `docs/roadmap/crpa-r4-design.md`
//! section 7, ADR 0063): reference SCF, the `[subspace]` atomic-projection
//! subspace (R4a, Loewdin gauge; the validated `CorrelatedSubspace`
//! handoff), then the constrained RPA tensors of
//! `dft_engine::response::crpa` with the `[crpa]` settings.
//!
//! Outputs (Hartree in the record, eV next to it through `dft_units`):
//! - `crpa.json`: complete record (conventions, scheme, cutoffs, q0 scheme,
//!   frequencies, orbital table, subspace and crpa fingerprints, Kanamori and
//!   Hubbard averages per frequency, per-q diagnostics, Loewner and symmetry
//!   defects, guard counts);
//! - `crpa_U.csv`, `crpa_V.csv`: the full static on-site tensors, one row per
//!   (i, j, k, l), columns documented in the header;
//! - `crpa_kanamori.csv`: U, U', J, UU, JJ, U_eff of V and of U per frequency;
//! - `crpa_U_iw.csv` (grid mode): U on the imaginary axis;
//! - `results.json` (copy of `crpa.json`).
//!
//! Tensor convention (design 5.2): `U_{ij,kl} = int int conj(w_i0(r)) w_j0(r)
//! W(r, r') conj(w_k0(r')) w_l0(r') dr dr'`; Kanamori `U = U_{ii,ii}`,
//! `U' = U_{ii,jj}`, `J = U_{ij,ji}` (i != j).
use crate::bands::{Context, err, ev};
use crate::subspace::{WannierPlan, parse_projections, parse_solver};
use dft_cli::run::{RunError, sha256};
use dft_engine::{
    refstart::StartInput,
    response::{
        crpa::{
            ConstraintScheme as Scheme, CrpaFrequencies, CrpaOptions, CrpaResult, Q0 as Q0Scheme,
            TensorReductions as Reductions, crpa, crpa_projected, element,
        },
        subspace::{
            BandWindow, CorrelatedSubspace, ReferenceKind, SubspaceOccupations, SubspaceOptions,
            SubspaceResult,
        },
    },
};
use serde_json::{Value, json};
use std::{fmt::Write as _, path::Path};

const OUTPUTS: [&str; 6] = [
    "crpa.json",
    "crpa_U.csv",
    "crpa_V.csv",
    "crpa_kanamori.csv",
    "crpa_U_iw.csv",
    "results.json",
];

fn parse_window(sub: &dft_cli::config::Subspace) -> Result<BandWindow, RunError> {
    match (sub.window_ha, sub.band_range) {
        (Some(_), Some(_)) => Err(err(
            1,
            "subspace: set either window_ha or band_range, not both",
        )),
        (Some([min_ha, max_ha]), None) => {
            if !min_ha.is_finite() || !max_ha.is_finite() || min_ha >= max_ha {
                return Err(err(1, "subspace.window_ha must satisfy min < max"));
            }
            Ok(BandWindow::EnergyRelative { min_ha, max_ha })
        }
        (None, Some([first, last])) => {
            if first == 0 || first > last {
                return Err(err(
                    1,
                    "subspace.band_range uses 1-based inclusive indices with first <= last",
                ));
            }
            Ok(BandWindow::BandRange {
                first: first - 1,
                last: last - 1,
            })
        }
        (None, None) => Ok(BandWindow::All),
    }
}

/// The projector fingerprint of `baandi subspace` (same payload, ADR 0059),
/// so a crpa record names the same subspace as a subspace record.
fn projector_fingerprint(ctx: &Context, res: &SubspaceResult, window: BandWindow) -> String {
    let relative = match res.reference_kind {
        ReferenceKind::ValenceMaximum => "window_ha_relative_vbm",
        ReferenceKind::FermiLevel => "window_ha_relative_fermi",
    };
    let window_json = match window {
        BandWindow::All => json!({"kind": "all"}),
        BandWindow::BandRange { first, last } => {
            json!({"kind": "band_range_1based", "first": first + 1, "last": last + 1})
        }
        BandWindow::EnergyRelative { min_ha, max_ha } => {
            json!({"kind": relative, "min_bits": min_ha.to_bits(), "max_bits": max_ha.to_bits()})
        }
    };
    let mut payload = json!({
        "version": "baandi_subspace_projector_v1",
        "method": "atomic-projection",
        "orthonormalization": "lowdin",
        "harmonic_convention": "dft_upf::radial::real_spherical_harmonic(Condon-Shortley,(-1)^m)",
        "k_mesh": res.k_mesh,
        "window": window_json,
        "pseudopotentials": ctx.pp_metadata,
        "orbitals": res.orbitals.iter().map(|o| json!({
            "index": o.index,
            "atom_index": o.atom_index,
            "species": o.species,
            "orbital_name": o.orbital_name,
            "channel_labels": o.channel_labels,
            "l_values": o.l_values,
            "terms": o.terms.iter().map(|t| json!([t.channel_index, t.l, t.m, t.coeff.to_bits()])).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    });
    if let Some(theta) = res.smearing_ha {
        payload["occupations"] = json!({"kind": "fermi_dirac", "smearing_bits": theta.to_bits()});
    }
    if res.channels.len() == 2 {
        payload["spin_channels"] = json!(2);
    }
    sha256(
        serde_json::to_string(&payload)
            .expect("serializable fingerprint payload")
            .as_bytes(),
    )
}

fn reductions_json(r: &Reductions) -> Value {
    let e = |x: Option<f64>| x.map(ev);
    json!({
        "U_ha": r.u, "U_ev": ev(r.u),
        "U_prime_ha": r.u_prime, "U_prime_ev": e(r.u_prime),
        "J_ha": r.j, "J_ev": e(r.j),
        "hubbard_UU_ha": r.hubbard_u, "hubbard_UU_ev": ev(r.hubbard_u),
        "hubbard_JJ_ha": r.hubbard_j, "hubbard_JJ_ev": e(r.hubbard_j),
        "U_eff_ha": r.u_eff, "U_eff_ev": e(r.u_eff),
        "max_imaginary_ha": r.max_imaginary,
    })
}

fn tensor_csv(t: &dft_numerics::linalg::ComplexMatrix, n: usize, what: &str) -> String {
    let mut out = format!(
        "# baandi crpa {what} on-site tensor (R4B-CRPA, ADR 0063): U_ijkl = <<conj(w_i) w_j | W | conj(w_k) w_l>> (pair/density ordering), 1-based orbital indices, R = lattice vector of the k, l pair (slice 1: 0 0 0), values in Ha and eV\ni,j,k,l,R1,R2,R3,re_ha,im_ha,re_ev,im_ev\n"
    );
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let z = element(t, n, i, j, k, l);
                    writeln!(
                        out,
                        "{},{},{},{},0,0,0,{:.15e},{:.15e},{:.15e},{:.15e}",
                        i + 1,
                        j + 1,
                        k + 1,
                        l + 1,
                        z.re,
                        z.im,
                        ev(z.re),
                        ev(z.im)
                    )
                    .unwrap();
                }
            }
        }
    }
    out
}

fn kanamori_csv(r: &CrpaResult) -> String {
    let mut out = String::from(
        "# baandi crpa Kanamori and Hubbard averages (Vaugier, Jiang, Biermann PRB 86, 165105 (2012)); U = mean U_ii,ii, U' = mean_{i!=j} U_ii,jj, J = mean_{i!=j} U_ij,ji, UU = (1/N^2) sum U_ii,jj, JJ = UU - (1/(N(N-1))) sum_{i!=j} (U_ii,jj - U_ij,ji), U_eff = UU - JJ; empty field = undefined for one orbital; frequency on the imaginary axis (Ha), 'bare' = V\ntensor,frequency_index,frequency_ha,U_ha,U_prime_ha,J_ha,UU_ha,JJ_ha,U_eff_ha,U_ev,U_prime_ev,J_ev,UU_ev,JJ_ev,U_eff_ev\n",
    );
    let opt = |x: Option<f64>, f: &dyn Fn(f64) -> f64| {
        x.map(|v| format!("{:.15e}", f(v))).unwrap_or_default()
    };
    let id = |x: f64| x;
    let mut row = |label: &str, w: Option<(usize, f64)>, r: &Reductions| {
        writeln!(
            out,
            "{label},{},{},{:.15e},{},{},{:.15e},{},{},{:.15e},{},{},{:.15e},{},{}",
            w.map(|w| w.0.to_string()).unwrap_or_default(),
            w.map(|w| format!("{:.15e}", w.1)).unwrap_or_default(),
            r.u,
            opt(r.u_prime, &id),
            opt(r.j, &id),
            r.hubbard_u,
            opt(r.hubbard_j, &id),
            opt(r.u_eff, &id),
            ev(r.u),
            opt(r.u_prime, &ev),
            opt(r.j, &ev),
            ev(r.hubbard_u),
            opt(r.hubbard_j, &ev),
            opt(r.u_eff, &ev),
        )
        .unwrap();
    };
    row("bare", None, &r.v_reductions);
    for (w, red) in r.u_reductions.iter().enumerate() {
        row("screened", Some((w, r.frequencies[w])), red);
    }
    out
}

fn iw_csv(r: &CrpaResult) -> String {
    let n = r.n_orb;
    let mut out = String::from(
        "# baandi crpa screened on-site tensor on the imaginary axis (R4B-CRPA, ADR 0063), pair/density ordering, 1-based indices, frequency w (Ha) on the imaginary axis (index 0 is w = 0), values in Ha and eV\nfrequency_index,frequency_ha,i,j,k,l,re_ha,im_ha,re_ev,im_ev\n",
    );
    for (w, t) in r.u.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let z = element(t, n, i, j, k, l);
                        writeln!(
                            out,
                            "{w},{:.15e},{},{},{},{},{:.15e},{:.15e},{:.15e},{:.15e}",
                            r.frequencies[w],
                            i + 1,
                            j + 1,
                            k + 1,
                            l + 1,
                            z.re,
                            z.im,
                            ev(z.re),
                            ev(z.im)
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
    out
}

/// The subspace a crpa run consumes, from either method, with what the
/// record needs from it.
struct Built {
    response: Option<CrpaResult>,
    handoff: CorrelatedSubspace,
    fingerprint: String,
    eigenvalues: Vec<Vec<f64>>,
    orbitals: Vec<Value>,
    reference_kind: &'static str,
    reference_energy_ha: f64,
    /// Wannier90 route: the gauge-import check record.
    import_check: Option<Value>,
    /// Fermi-Dirac route: Fermi level re-solved on the mesh and the edge fraction.
    fermi: Option<(f64, Option<f64>)>,
}

pub fn execute(input: &Path, output: Option<&Path>) -> Result<(), RunError> {
    // Fermi-Dirac inputs admitted (R4-SLICE1B): an isolated target crossing
    // the Fermi level passes the constrained-gap guard (design 4.3); an
    // entangled metal is rejected by the engine guard, never here.
    let ctx = Context::load_finite(
        input,
        output,
        dft_cli::driver_select::Command::Bands,
        &OUTPUTS,
    )?;
    let section = ctx
        .config
        .subspace
        .as_ref()
        .ok_or_else(|| err(1, "crpa requires a [subspace] table"))?;
    let table = ctx
        .config
        .crpa
        .as_ref()
        .ok_or_else(|| err(1, "crpa requires a [crpa] table"))?;
    if !ctx.selection.reference() {
        return Err(err(1, "crpa requires the reference driver"));
    }
    let method = section.method.as_deref().unwrap_or("atomic-projection");
    if method != "atomic-projection" && method != "wannier90" {
        return Err(err(
            1,
            format!("crpa: subspace.method '{method}' must be 'atomic-projection' or 'wannier90'"),
        ));
    }
    if section.write_gauge.is_some() {
        return Err(err(
            1,
            "crpa: subspace.write_gauge is a `baandi subspace` output; run that command for it",
        ));
    }
    if table.neighbors.unwrap_or(0) != 0 {
        return Err(err(1, "crpa.neighbors > 0 (R != 0 shells) is R4B slice 2"));
    }
    if let Some(spin) = table.spin.as_deref()
        && spin != "auto"
    {
        return Err(err(1, "crpa.spin must be 'auto'"));
    }
    if ctx.config.collinear() {
        return Err(err(
            1,
            "crpa slice 1: collinear spin densities are R4B slice 2",
        ));
    }
    let bands = match (table.bands, section.bands) {
        (Some(a), Some(b)) if a != b => {
            return Err(err(1, "crpa.bands and subspace.bands differ"));
        }
        (a, b) => a.or(b),
    };
    let scheme_name = table.scheme.as_deref().unwrap_or("weighted");
    let scheme = match Scheme::parse(scheme_name) {
        Some(Scheme::None) | None => {
            return Err(err(
                1,
                format!("crpa.scheme '{scheme_name}' must be 'weighted' or 'band' (slice 1)"),
            ));
        }
        Some(s) => s,
    };
    let q0_name = table.q0.as_deref().unwrap_or("madelung");
    let q0 = Q0Scheme::parse(q0_name).ok_or_else(|| {
        err(
            1,
            format!("crpa.q0 '{q0_name}' must be 'madelung', 'mini-bz' or 'sphere'"),
        )
    })?;
    let ecut_chi = table
        .ecut_chi_ha
        .or_else(|| ctx.config.response.as_ref().map(|r| r.ecut_chi_ha))
        .ok_or_else(|| {
            err(
                1,
                "crpa requires crpa.ecut_chi_ha (or [response].ecut_chi_ha)",
            )
        })?;
    let ecut_bare = match &table.ecut_bare_ha {
        None => None,
        Some(toml::Value::String(s)) if s == "density" => None,
        Some(toml::Value::String(s)) if s == "same" => Some(ecut_chi),
        Some(toml::Value::Float(x)) => Some(*x),
        Some(toml::Value::Integer(x)) => Some(*x as f64),
        Some(_) => {
            return Err(err(
                1,
                "crpa.ecut_bare_ha must be 'density', 'same' or a value in Ha",
            ));
        }
    };
    let frequencies = match table.frequencies.as_deref().unwrap_or("static") {
        "static" => {
            if table.frequency_points.is_some() || table.omega0_ha.is_some() {
                return Err(err(
                    1,
                    "crpa.frequency_points / omega0_ha need frequencies = 'grid'",
                ));
            }
            CrpaFrequencies::Static
        }
        "grid" => CrpaFrequencies::Grid {
            points: table.frequency_points.unwrap_or(12),
            omega0_hartree: table.omega0_ha,
        },
        other => {
            return Err(err(
                1,
                format!("crpa.frequencies '{other}' must be 'static' or 'grid'"),
            ));
        }
    };
    let potentials: Vec<_> = ctx
        .potentials
        .iter()
        .map(|(label, potential)| dft_engine::SpeciesPotential { label, potential })
        .collect();
    let start = || StartInput {
        cell: &ctx.cell,
        atoms: &ctx.atoms,
        potentials: &potentials,
        options: &ctx.options,
    };
    let make_copts = |solver, eigen_tolerance| {
        let mut copts = CrpaOptions::new(ecut_chi);
        copts.scheme = scheme;
        copts.ecut_bare_hartree = ecut_bare;
        copts.frequencies = frequencies.clone();
        copts.q0 = q0;
        copts.solver = solver;
        copts.eigen_tolerance = eigen_tolerance;
        if let Some(b) = table.band_block {
            copts.band_block = b;
        }
        if let Some(g) = table.gap_floor_ha {
            copts.gap_floor_hartree = g;
        }
        if let Some(f) = table.occupation_floor {
            copts.occupation_floor = f;
        }
        // Fermi-Dirac width of the subspace occupations (degenerate limit of
        // near-degenerate pairs; ADR 0063 amendment 2026-11-30).
        copts.fermi_dirac_theta_hartree = ctx.smearing_ha;
        copts
    };
    let (scf, built, solver, eigen_tolerance) = if method == "wannier90" {
        // Imported Wannier90 gauge (R4-SLICE1B): the export's bands, mesh,
        // solver and projections, checked against this NSCF's Bloch vectors
        // (gauge-import fingerprint check, ADR 0060 amendment).
        let plan = WannierPlan::prepare(input, &ctx, section)?;
        let gauge_bands = plan
            .options
            .u_dis_matrices
            .as_ref()
            .map_or(plan.options.u_matrices[0].cols(), |m| m[0].rows());
        if bands.is_some_and(|b| b != gauge_bands) {
            return Err(err(
                1,
                format!(
                    "crpa: with method = 'wannier90' the band count is the gauge's ({gauge_bands} rows of the imported U); crpa.bands / subspace.bands differ"
                ),
            ));
        }
        let (solver, eigen_tolerance) = (plan.options.solver, plan.options.eigen_tolerance);
        let scf = ctx.scf()?;
        let res = plan.import(&ctx, &scf.density)?;
        let fingerprint = plan.fingerprint(&ctx, &res)?;
        let handoff = res
            .correlated_subspace(fingerprint.clone())
            .map_err(|e| err(4, e))?;
        let orbitals = (0..res.num_wann)
            .map(|i| {
                json!({
                    "index_1based": i + 1,
                    "orbital_name": format!("wannier {}", i + 1),
                    "spread_bohr2": res.spreads.orbital_spreads_bohr2[i],
                    "center_bohr": res.spreads.centers_bohr[i],
                })
            })
            .collect();
        let built = Built {
            response: None,
            import_check: Some(plan.check_json(&res)),
            handoff,
            fingerprint,
            eigenvalues: res.eigenvalues,
            orbitals,
            reference_kind: ReferenceKind::ValenceMaximum.name(),
            reference_energy_ha: res.reference_energy_ha,
            fermi: None,
        };
        (scf, built, solver, eigen_tolerance)
    } else {
        let k_mesh = section
            .k_mesh
            .or_else(|| ctx.config.response.as_ref().map(|r| r.k_mesh))
            .ok_or_else(|| err(1, "crpa requires subspace.k_mesh (or [response].k_mesh)"))?;
        let solver = parse_solver(section.band_solver.as_deref())?;
        let window = parse_window(section)?;
        let projections = parse_projections(section)?;
        let eigen_tolerance = section.eigen_tolerance_ha.unwrap_or(1e-6);
        if !eigen_tolerance.is_finite() || eigen_tolerance <= 0. {
            return Err(err(1, "subspace.eigen_tolerance_ha must be positive"));
        }
        let occupations = match ctx.smearing_ha {
            Some(theta_ha) => SubspaceOccupations::FermiDirac { theta_ha },
            None => SubspaceOccupations::Fixed,
        };
        let scf = ctx.scf()?;
        let mut sopts = SubspaceOptions::new(k_mesh, projections);
        sopts.bands = bands;
        sopts.solver = solver;
        sopts.eigen_tolerance = eigen_tolerance;
        sopts.window = window;
        sopts.singular_tolerance = section
            .singular_tolerance
            .unwrap_or(dft_engine::response::subspace::DEFAULT_SINGULAR_TOLERANCE);
        sopts.occupations = occupations;
        let (sres, response) = crpa_projected(
            start(),
            &scf.density,
            &sopts,
            &make_copts(solver, eigen_tolerance),
        )
        .map_err(|e| err(4, e))?;
        let fingerprint = projector_fingerprint(&ctx, &sres, window);
        let handoff = sres
            .correlated_subspace(fingerprint.clone())
            .map_err(|e| err(4, e))?;
        let orbitals = sres
            .orbitals
            .iter()
            .enumerate()
            .map(|(i, o)| {
                json!({
                    "index_1based": i + 1,
                    "atom_index": o.atom_index,
                    "species": o.species,
                    "orbital_name": o.orbital_name,
                    "l_values": o.l_values,
                    "position_cartesian_bohr": o.position_cartesian_bohr,
                    "spread_bohr2": sres.channels[0].spreads.orbital_spreads_bohr2[i],
                    "center_bohr": sres.channels[0].spreads.centers_bohr[i],
                })
            })
            .collect();
        let built = Built {
            response: Some(response),
            handoff,
            fingerprint,
            eigenvalues: sres.channels[0].eigenvalues.clone(),
            orbitals,
            reference_kind: sres.reference_kind.name(),
            reference_energy_ha: sres.reference_energy_ha,
            import_check: None,
            fermi: (sres.reference_kind == ReferenceKind::FermiLevel)
                .then_some((sres.reference_energy_ha, sres.fermi_edge_fraction)),
        };
        (scf, built, solver, eigen_tolerance)
    };
    let Built {
        response,
        handoff,
        fingerprint,
        eigenvalues,
        orbitals,
        reference_kind,
        reference_energy_ha,
        import_check,
        fermi,
    } = built;
    let copts = make_copts(solver, eigen_tolerance);
    let res = match response {
        Some(result) => result,
        None => crpa(start(), &scf.density, &copts, &handoff, Some(&eigenvalues))
            .map_err(|e| err(4, e))?,
    };

    if dft_cli::parallel::rank() > 0 {
        return Ok(());
    }
    let n = res.n_orb;
    let mut settings = json!({
        "scheme": res.scheme.name(),
        "q0": res.q0.name(),
        "ecut_chi_ha": res.ecut_chi_hartree,
        "ecut_bare_ha": res.ecut_bare_hartree,
        "ecut_bare_mode": match &table.ecut_bare_ha {
            None => "density".to_owned(),
            Some(toml::Value::String(s)) => s.clone(),
            Some(_) => "value".to_owned(),
        },
        "response_sphere": "q+G",
        "frequencies": table.frequencies.as_deref().unwrap_or("static"),
        "omega0_ha": res.omega0,
        "bands": res.bands,
        "band_solver": solver.name(),
        "eigen_tolerance_ha": eigen_tolerance,
        "gap_floor_ha": copts.gap_floor_hartree,
        "degeneracy_tolerance_ha": copts.degeneracy_tolerance_hartree,
        "band_block": copts.band_block,
        "k_mesh": res.k_mesh,
        "neighbors": 0,
        "spin": "unpolarized",
    });
    // R4-SLICE1B keys exist only on the new routes, so the settings (and the
    // crpa fingerprint) of a fixed-occupation atomic-projection run are
    // unchanged byte for byte.
    if method == "wannier90" {
        settings["subspace_method"] = json!("wannier90");
    }
    if let Some(theta) = ctx.smearing_ha {
        settings["occupations"] = json!({"kind": "fermi_dirac", "smearing_ha": theta});
    }
    // The occupation floor is inactive for fixed occupations; it is recorded
    // when it can act (Fermi-Dirac) or was set explicitly.
    let floor_record = ctx.smearing_ha.is_some() || table.occupation_floor.is_some();
    if floor_record {
        settings["occupation_floor"] = json!(res.occupation_floor);
    }
    let crpa_fingerprint = sha256(
        format!(
            "crpa_r4b_v1|{}|{}|{}",
            ctx.input_hash,
            fingerprint,
            serde_json::to_string(&settings).expect("json")
        )
        .as_bytes(),
    );
    let q_json: Vec<Value> = res
        .q_points
        .iter()
        .map(|q| {
            json!({
                "index": q.index,
                "q_fractional": q.fractional,
                "optical": q.optical,
                "response_size": q.response_size,
                "bare_size": q.bare_size,
                "transitions_kept": q.weights.kept,
                "transitions_removed": q.weights.removed,
                "transitions_dropped": q.weights.dropped,
                "transitions_degenerate_limit": q.weights.limit,
                "dropped_max_factor": q.weights.dropped_max_factor,
                "min_cholesky_pivot": q.contraction.min_pivot,
                "x_hermiticity_defect": q.contraction.hermiticity,
                "m0_defect": q.m0_defect,
                "heads": q.heads.iter().zip(&res.frequencies).map(|(h, w)| json!({
                    "frequency_ha": w,
                    "epsilon_constrained": h.epsilon,
                    "head_ha": h.head,
                    "head_ev": ev(h.head),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    let static_u = &res.u_reductions[0];
    let summary = json!({
            "n_orb": n,
            "k_points": res.k_points,
            "electrons": res.electrons,
            "grid_dims": res.grid_dims,
            "basis_sizes": [res.basis_sizes.0, res.basis_sizes.1],
            "frequencies_ha": res.frequencies,
            "bare": reductions_json(&res.v_reductions),
            "screened_static": reductions_json(static_u),
            "screened": res.u_reductions.iter().zip(&res.frequencies).map(|(r, w)| {
                let mut v = reductions_json(r);
                v["frequency_ha"] = json!(w);
                v
            }).collect::<Vec<_>>(),
            "bare_heads_ha": res.bare_heads.iter().map(|(l, h)| json!({"scheme": l, "head_ha": h, "head_ev": ev(*h)})).collect::<Vec<_>>(),
            "degenerate_groups_averaged": res.degenerate_groups,
            "excluded_top_bands_over_k": res.excluded_top_bands,
            "transitions": {"kept": res.weights.kept, "removed": res.weights.removed, "dropped": res.weights.dropped, "dropped_max_factor": res.weights.dropped_max_factor, "degenerate_limit": res.weights.limit},
            "loewner_v_minus_u_static": res.loewner_v_u,
            "loewner_frequency_order": res.loewner_frequency,
            "v_hermiticity_defect": res.v_symmetry.0,
            "v_pair_swap_defect": res.v_symmetry.1,
            "u_hermiticity_defect": res.u_symmetry.0,
            "u_pair_swap_defect": res.u_symmetry.1,
            "m0_defect": res.m0_defect,
            "min_cholesky_pivot": res.min_pivot,
            "max_x_hermiticity_defect": res.max_hermiticity,
            "max_nscf_residual_ha": res.max_residual,
            "lowest_direct_transition_ha": res.lowest_direct,
            "largest_transition_ha": res.largest_transition,
            "subspace_reference_kind": reference_kind,
            "subspace_reference_energy_ha": reference_energy_ha,
            "subspace_max_orthonormality_defect": handoff.max_orthonormality_defect(),
    });
    let mut record = json!({
        "kind": "baandi_crpa_r4b",
        "schema_version": 1,
        "adr": "0063",
        "status": "R4B-CRPA slice 1; internal (R4C level 1) gates only, no external oracle yet",
        "units": {"energy": "Ha (the *_ev fields via dft_units)", "length": "Bohr", "frequency": "Ha on the imaginary axis"},
        "conventions": {
            "tensor": "U_ijkl = int int conj(w_i0(r)) w_j0(r) W(r,r') conj(w_k0(r')) w_l0(r') dr dr' (pair/density ordering, design 5.2)",
            "pair_density": "M^q_ij(G) = (1/N_k) sum_k [U(k)^H rho^{k,q}(G) U(k+q)]_ij",
            "contraction": "U = (1/(N_k Omega)) sum_q S^H (1 - v^1/2 chi0_r v^1/2)^-1 S, S = v^1/2 M; one Cholesky per q and frequency",
            "kanamori": "U = U_ii,ii; U' = U_ii,jj; J = U_ij,ji (i != j); Hubbard averages of Vaugier, Jiang, Biermann (2012)",
            "q0": "G = 0 head at q = 0 replaced by the constant H(E) on the density-density entries (madelung: -phi_E, Ewald self-image of the q-mesh supercell with background; mini-bz: Wigner-Seitz cell integral; sphere: equal-volume sphere); wings dropped (odd in q^); body with the direction-averaged B^-1 x x^H B^-1 / eps_M term",
            "constraint": "weighted: c = 1 - p_n p_m; band: c = 0 for n in W(k), m in W(k+q)",
            "frequency_zero": "the static tensor is the w = 0 node exactly",
            "harmonics": "dft_upf::radial::real_spherical_harmonic(Condon-Shortley,(-1)^m)",
        },
        "subspace_fingerprint": fingerprint,
        "crpa_fingerprint": crpa_fingerprint,
        "input_sha256": ctx.input_hash,
        "pseudopotentials": ctx.pp_metadata,
        "scf": {"total_energy_ha": scf.energy, "iterations": scf.iterations, "path": scf.path},
        "settings": settings,
        "orbitals": orbitals,
        "summary": summary,
        "q_points": q_json,
        "outputs": {
            "json": "crpa.json",
            "u_csv": "crpa_U.csv",
            "v_csv": "crpa_V.csv",
            "kanamori_csv": "crpa_kanamori.csv",
            "u_iw_csv": (res.frequencies.len() > 1).then_some("crpa_U_iw.csv"),
        },
        "lost_in_formats": "the CSV files carry the on-site tensors and averages only; spin blocks (none in slice 1), q diagnostics and conventions are in crpa.json",
    });
    if let Some(check) = import_check {
        record["subspace_method"] = json!("wannier90");
        record["gauge_import_check"] = check;
    }
    if floor_record {
        record["summary"]["occupation_floor"] = json!({
            "floor_fraction": res.occupation_floor,
            "definition": "left bands have occupation fraction f > floor (fraction of the channel maximum); 0 = every f > 0",
            "dropped_left_bands_over_k": res.floor_dropped_bands,
            "neglected_weight_bound": res.floor_neglected_weight_bound,
            "bound_definition": "max over (k, q) of sum over dropped n at k and right m at k+q of c (f_n - f_m)^+ <= (sum of dropped f_n at k) x max right-band count; fractions, without s_k",
        });
    }
    if let Some((mu, edge)) = fermi {
        record["summary"]["fermi_level_ha"] = json!(mu);
        record["summary"]["fermi_edge_fraction"] = json!(edge);
    }
    let text = serde_json::to_string_pretty(&record).expect("json");
    std::fs::write(ctx.out.join("crpa.json"), &text)?;
    std::fs::write(ctx.out.join("results.json"), &text)?;
    std::fs::write(
        ctx.out.join("crpa_U.csv"),
        tensor_csv(&res.u[0], n, "screened static U"),
    )?;
    std::fs::write(ctx.out.join("crpa_V.csv"), tensor_csv(&res.v, n, "bare V"))?;
    std::fs::write(ctx.out.join("crpa_kanamori.csv"), kanamori_csv(&res))?;
    if res.frequencies.len() > 1 {
        std::fs::write(ctx.out.join("crpa_U_iw.csv"), iw_csv(&res))?;
    }
    println!(
        "cRPA R4B complete: {n} orbitals, scheme {}, q0 {}, {} q points; bare UU {:.6} eV, screened static UU {:.6} eV, U {:.6} eV, J {} eV",
        res.scheme.name(),
        res.q0.name(),
        res.k_points,
        ev(res.v_reductions.hubbard_u),
        ev(static_u.hubbard_u),
        ev(static_u.u),
        static_u
            .j
            .map(|j| format!("{:.6}", ev(j)))
            .unwrap_or_else(|| "n/a".into()),
    );
    Ok(())
}
