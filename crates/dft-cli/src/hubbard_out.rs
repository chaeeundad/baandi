//! DFT+U input and outputs (ADR 0066; `docs/roadmap/dftu-design.md` 7, 9.1).
//!
//! `[hubbard]` and `[[hubbard.site]]` are parsed here, converted to Hartree
//! through `dft_units` at this boundary, resolved against the UPF `PP_CHI`
//! channels and handed to the engine as a `HubbardModel`. The delivered
//! record becomes the `hubbard` model record and state block of
//! `results.json` and `hubbard_occupations.csv` (writers live in the CLI,
//! ADR 0017).
use dft_engine::SpeciesPotential;
use dft_engine::refscf::hubbard::{
    HubbardDelivery, HubbardMixing, HubbardModel, HubbardProjector, HubbardShell,
};
use dft_physics::hubbard::Occupations;
use dft_units::{EnergyUnit, from_hartree, to_hartree};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;

/// The message of every unsupported route of a `[hubbard]` input.
pub const ROUTE: &str = "hubbard: DFTU-1 runs DFT+U on the reference spin/Fermi-Dirac driver only: use [spin] mode = \"collinear\" (total_moment = 0 gives the unpolarized state of an insulator) or Fermi-Dirac occupations, and leave BAANDI_REFERENCE_STRICT unset; unpolarized fixed occupations, the real-Gamma and legacy drivers are not supported yet";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HubbardInput {
    /// `dudarev` (default; `liechtenstein` is reserved and rejected).
    pub form: Option<String>,
    /// `ortho-atomic` (default) or `atomic`.
    pub projector: Option<String>,
    /// `joint` (default), `joint-delayed` (opt-in) or `lagged` (A/B only).
    pub mixing: Option<String>,
    #[serde(default)]
    pub site: Vec<HubbardSiteInput>,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HubbardSiteInput {
    pub species: String,
    /// UPF `PP_CHI` label, for example `3D`.
    pub shell: Option<String>,
    /// Angular momentum, with `channel` (a `PP_CHI` label) when ambiguous.
    pub l: Option<usize>,
    pub channel: Option<String>,
    pub u_ev: Option<f64>,
    pub u_ha: Option<f64>,
    /// cRPA handoff (design 9.2): reserved; rejected in DFTU-1.
    pub u_source: Option<toml::Value>,
    pub j_ev: Option<f64>,
    pub j_ha: Option<f64>,
}
impl HubbardInput {
    pub fn projector(&self) -> Result<HubbardProjector, String> {
        match self.projector.as_deref() {
            None | Some("ortho-atomic") => Ok(HubbardProjector::OrthoAtomic),
            Some("atomic") => Ok(HubbardProjector::Atomic),
            Some(other) => Err(format!(
                "hubbard.projector = \"{other}\": expected \"ortho-atomic\" or \"atomic\""
            )),
        }
    }
    pub fn mixing(&self) -> Result<HubbardMixing, String> {
        match self.mixing.as_deref() {
            None | Some("joint") => Ok(HubbardMixing::Joint),
            Some("joint-delayed") => Ok(HubbardMixing::JointDelayed),
            Some("lagged") => Ok(HubbardMixing::Lagged),
            Some(other) => Err(format!(
                "hubbard.mixing = \"{other}\": expected \"joint\", \"joint-delayed\" or \"lagged\""
            )),
        }
    }
    /// Checks that need no dataset (design 7); `species` are the input labels.
    pub fn validate(&self, species: &[&str]) -> Result<(), String> {
        match self.form.as_deref() {
            None | Some("dudarev") => {}
            Some("liechtenstein") => {
                return Err("hubbard.form = \"liechtenstein\" is reserved for a later slice (DFTU-1 implements the Dudarev form only)".into());
            }
            Some(other) => return Err(format!("hubbard.form = \"{other}\": expected \"dudarev\"")),
        }
        self.projector()?;
        self.mixing()?;
        if self.site.is_empty() {
            return Err("hubbard: at least one [[hubbard.site]] is required".into());
        }
        for (i, s) in self.site.iter().enumerate() {
            let key = format!("hubbard.site[{i}]");
            if !species.contains(&s.species.as_str()) {
                return Err(format!(
                    "{key}.species: unknown species label '{}'",
                    s.species
                ));
            }
            if s.shell.is_some() == s.l.is_some() {
                return Err(format!("{key}: give exactly one of shell or l"));
            }
            if s.shell.is_some() && s.channel.is_some() {
                return Err(format!(
                    "{key}.channel: only with l (shell already names the channel)"
                ));
            }
            if s.l.is_some_and(|l| l > 3) {
                return Err(format!("{key}.l: l > 3 is not supported"));
            }
            if s.u_source.is_some() {
                return Err(format!(
                    "{key}.u_source: the cRPA handoff (design 9.2) is not implemented in DFTU-1; give u_ev or u_ha"
                ));
            }
            let count = usize::from(s.u_ev.is_some()) + usize::from(s.u_ha.is_some());
            if count != 1 {
                return Err(format!("{key}: give exactly one of u_ev or u_ha"));
            }
            if s.j_ev.is_some() && s.j_ha.is_some() {
                return Err(format!("{key}: give at most one of j_ev or j_ha"));
            }
            let (u, j) = self.u_j(i);
            if !u.is_finite() || !j.is_finite() {
                return Err(format!("{key}: U and J must be finite"));
            }
            if u - j < 0. {
                return Err(format!(
                    "{key}: U_eff = U - J < 0 is rejected in DFTU-1 (design 5.1)"
                ));
            }
        }
        Ok(())
    }
    /// `(U, J)` of site `i` in Ha.
    pub fn u_j(&self, i: usize) -> (f64, f64) {
        let s = &self.site[i];
        let ev = |v: f64| to_hartree(v, EnergyUnit::ElectronVolt);
        let u = s.u_ha.or(s.u_ev.map(ev)).unwrap_or(f64::NAN);
        let j = s.j_ha.or(s.j_ev.map(ev)).unwrap_or(0.);
        (u, j)
    }
}
/// Resolve the shells against the datasets (missing or ambiguous channels
/// reject naming the file label).
pub fn model(
    input: &HubbardInput,
    potentials: &[SpeciesPotential<'_>],
) -> Result<HubbardModel, String> {
    let mut shells = Vec::with_capacity(input.site.len());
    for (i, s) in input.site.iter().enumerate() {
        let key = format!("hubbard.site[{i}]");
        let p = potentials
            .iter()
            .find(|p| p.label == s.species)
            .ok_or_else(|| format!("{key}.species: no dataset for '{}'", s.species))?;
        let wfcs = p.potential.atomic_wavefunctions().ok_or_else(|| {
            format!(
                "{key}: dataset of '{}' has no PP_PSWFC atomic orbitals",
                s.species
            )
        })?;
        let label = |c: usize| wfcs[c].label.clone().unwrap_or_default();
        let candidates: Vec<usize> = match (&s.shell, s.l) {
            (Some(shell), _) => (0..wfcs.len())
                .filter(|&c| label(c).eq_ignore_ascii_case(shell))
                .collect(),
            (None, Some(l)) => (0..wfcs.len())
                .filter(|&c| wfcs[c].l == l)
                .filter(|&c| {
                    s.channel
                        .as_ref()
                        .is_none_or(|ch| label(c).eq_ignore_ascii_case(ch))
                })
                .collect(),
            (None, None) => Vec::new(),
        };
        let available: Vec<String> = (0..wfcs.len())
            .map(|c| format!("{} (l={})", label(c), wfcs[c].l))
            .collect();
        let channel = match candidates.as_slice() {
            [c] => *c,
            [] => {
                return Err(format!(
                    "{key}: species '{}' has no matching PP_CHI channel; available: {}",
                    s.species,
                    available.join(", ")
                ));
            }
            _ => {
                return Err(format!(
                    "{key}: ambiguous PP_CHI channel for species '{}' ({}); give channel or shell",
                    s.species,
                    available.join(", ")
                ));
            }
        };
        let (u_ha, j_ha) = input.u_j(i);
        shells.push(HubbardShell {
            species: s.species.clone(),
            channel,
            u_ha,
            j_ha,
        });
    }
    let model = HubbardModel {
        projector: input.projector()?,
        mixing: input.mixing()?,
        shells,
    };
    model.validate(potentials).map_err(|e| e.to_string())?;
    Ok(model)
}

fn ev(ha: f64) -> f64 {
    from_hartree(ha, EnergyUnit::ElectronVolt)
}
fn m_labels(l: usize) -> Vec<String> {
    (-(l as isize)..=l as isize)
        .map(|m| format!("l{l}m{m}"))
        .collect()
}
/// SHA-256 of the canonical projector fingerprint text plus the dataset
/// hashes of the species carrying AO channels (design 3.5).
pub fn fingerprint(d: &HubbardDelivery, species: &[Value]) -> String {
    let hashes: Vec<String> = species
        .iter()
        .map(|p| {
            format!(
                "{}:{}",
                p["name"].as_str().unwrap_or(""),
                p["sha256"].as_str().unwrap_or("")
            )
        })
        .collect();
    crate::run::sha256(format!("{}|{}", d.fingerprint_text, hashes.join(",")).as_bytes())
}
/// The `hubbard` model record of `results.json`.
pub fn model_record(d: &HubbardDelivery, species: &[Value]) -> Value {
    json!({
        "form": "dudarev",
        "projector": d.model.projector.name(),
        "mixing": d.model.mixing.name(),
        "double_counting": "fully_localized_limit (Dudarev form)",
        "active": d.active,
        "sites": d.sites.iter().zip(&d.u_eff_ha).map(|(s, &u)| json!({
            "atom": s.atom + 1, "species": s.species, "channel": s.channel_label, "l": s.l,
            "u_ha": s.u_ha, "j_ha": s.j_ha, "u_eff_ha": u,
            "u_ev": ev(s.u_ha), "j_ev": ev(s.j_ha), "u_eff_ev": ev(u), "u_source": "input",
        })).collect::<Vec<_>>(),
        "ao_set": {"count": d.ao_columns, "channels": d.ao_labels.len(), "labels": d.ao_labels},
        "projector_fingerprint": fingerprint(d, species),
        "units": "Ha and eV (converted at the input boundary through dft_units)",
    })
}
fn block_json(n: &Occupations, spin: usize, site: usize) -> Value {
    let d = n.dim(site);
    let b = n.block(spin, site);
    json!({
        "real": (0..d).map(|i| (0..d).map(|j| b[i * d + j].re).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "imag": (0..d).map(|i| (0..d).map(|j| b[i * d + j].im).collect::<Vec<_>>()).collect::<Vec<_>>(),
    })
}
/// The `hubbard` state block of `results.json`.
pub fn state_json(d: &HubbardDelivery) -> Result<Value, String> {
    let n = &d.n_out;
    let spins = n.spins();
    let mut per_site = Vec::new();
    let mut moments = Vec::new();
    let traces = n.traces();
    for (i, s) in d.sites.iter().enumerate() {
        for spin in 0..spins {
            let (values, vectors) = n.eigen(spin, i).map_err(|e| e.to_string())?;
            let dim = n.dim(i);
            per_site.push(json!({
                "atom": s.atom + 1, "species": s.species, "channel": s.channel_label,
                "spin": if spins == 1 { "each (unpolarized: n_up = n_down)" } else if spin == 0 { "up" } else { "down" },
                "m_labels": m_labels(s.l),
                "matrix": block_json(n, spin, i),
                "eigenvalues": values,
                "eigenvectors_real": (0..dim).map(|r| (0..dim).map(|c| vectors[(r, c)].re).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "eigenvectors_imag": (0..dim).map(|r| (0..dim).map(|c| vectors[(r, c)].im).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "trace": traces[spin * d.sites.len() + i],
            }));
        }
        moments.push(if spins == 2 {
            traces[i] - traces[d.sites.len() + i]
        } else {
            0.
        });
    }
    Ok(json!({
        "energy_ha": d.ledger.energy_ha,
        "energy_ev": ev(d.ledger.energy_ha),
        "band_term_ha": d.ledger.band_term_ha,
        "remainder_ha": d.ledger.remainder_ha,
        "in_total_energy": d.active,
        "per_site": per_site,
        "site_moments_mu_b": moments,
        "ortho": {"min_overlap_eigenvalue_per_k": d.min_overlap_eigenvalue, "orthonormality_defect": d.orthonormality_defect},
        "hermiticity_defect": d.diagnostics.hermiticity_defect,
        "max_imag_before_tr": d.diagnostics.max_imag_before_tr,
        "symmetrization_defect": d.diagnostics.symmetrization_defect,
        "occupation_residual": d.occupation_residual,
        "verification": d.verification.as_ref().map(|v| json!({
            "passed": v.passed(),
            "per_site_frobenius": v.per_site, "tau_n": v.tau_n, "per_site_passed": v.per_site_passed,
            "energy_budget_ha": v.energy_budget_ha, "budget_limit_ha": v.budget_limit_ha,
            "budget_passed": v.budget_passed, "per_site_utilization": v.per_site_utilization, "budget_utilization": v.budget_utilization, "binding": v.binding,
            "definition": "||n_verify - n_delivered||_F per site and spin <= tau_n (1e-5 strict, 1e-4 standard); sum (|U_eff|/2)||dn||_F^2 <= eps_class/2 (design 6.4)",
        })),
        "occupation_residual_per_map": d.history,
        "conventions": "n_mm' = sum_k w_k sum_n f_n <phi_m|psi_n><psi_n|phi_m'> per spin without capacity; real harmonics m = -l..l; row-major; E_U = sum_I (U_eff/2) sum_s Tr[n(1-n)]",
    }))
}
/// `hubbard_occupations.csv`: matrix rows then eigenvalue rows (documented
/// header; atoms 1-based; spin up, down or each).
pub fn csv(d: &HubbardDelivery) -> Result<String, String> {
    let n = &d.n_out;
    let spins = n.spins();
    let spin_name = |s: usize| {
        if spins == 1 {
            "each"
        } else if s == 0 {
            "up"
        } else {
            "down"
        }
    };
    let mut out = String::from(
        "# BAANDI DFT+U occupation matrices (ADR 0066). Section matrix: n_mm' per site and spin (real harmonics, m = -l..l). Section eigenvalue: ascending eigenvalues. Units: electrons (dimensionless).\n",
    );
    out.push_str("section,atom,species,channel,spin,m,m_prime,re,im\n");
    for (i, s) in d.sites.iter().enumerate() {
        let dim = n.dim(i);
        for spin in 0..spins {
            let b = n.block(spin, i);
            for a in 0..dim {
                for c in 0..dim {
                    let z = b[a * dim + c];
                    writeln!(
                        out,
                        "matrix,{},{},{},{},{},{},{:.17e},{:.17e}",
                        s.atom + 1,
                        s.species,
                        s.channel_label,
                        spin_name(spin),
                        a as isize - s.l as isize,
                        c as isize - s.l as isize,
                        z.re,
                        z.im
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
        }
    }
    for (i, s) in d.sites.iter().enumerate() {
        for spin in 0..spins {
            let (values, _) = n.eigen(spin, i).map_err(|e| e.to_string())?;
            for (k, v) in values.iter().enumerate() {
                writeln!(
                    out,
                    "eigenvalue,{},{},{},{},{k},,{v:.17e},0",
                    s.atom + 1,
                    s.species,
                    s.channel_label,
                    spin_name(spin)
                )
                .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(out)
}
