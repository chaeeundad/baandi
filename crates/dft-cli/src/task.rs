//! UX1 single entry (ADR 0053): the `[task]` input table selects the job that a
//! bare `baandi` (or `baandi -i FILE`) runs. Each task maps onto one existing
//! subcommand implementation; the subcommands stay as aliases.
//!
//! Rule: `task.type` is the only selector. Without a `[task]` table the task
//! is `scf`. A `[relax]` table never selects relaxation by itself: a bare
//! `baandi` on an input with `[relax]` but without `task.type = "relax"` or
//! `"cell-relax"` is an input error (nothing is silently ignored).
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Default input file of the single entry, in the working directory.
pub const DEFAULT_INPUT: &str = "input.toml";

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TaskType {
    /// Self-consistent ground state (`baandi run`).
    #[default]
    Scf,
    /// Fixed-cell ionic relaxation (`baandi relax`, `relax.mode = "ions"`).
    Relax,
    /// Variable-cell relaxation (`baandi relax`, `relax.mode = "cell"` or `"ions_cell"`).
    CellRelax,
    /// Fixed-cell native Born-Oppenheimer molecular dynamics (`baandi md`, `[md.bomd]`).
    Md,
    /// Central finite-difference phonons (`baandi phonon`, `[phonon]`).
    Phonon,
    /// SCF followed by a band path (`baandi bands`).
    Bands,
    /// SCF followed by a density of states (`baandi dos`).
    Dos,
    /// SCF followed by a many-band fixed-density solve (`baandi nscf`).
    Nscf,
    /// SCF followed by the optical-limit dielectric tensor (`baandi dielectric`, R2).
    Dielectric,
    /// SCF followed by the RPA correlation energy (`baandi rpa`, R3).
    Rpa,
    /// SCF followed by atomic-orbital subspace projection (`baandi subspace`, R4a).
    Subspace,
    /// SCF followed by Wannier90 `.win/.eig/.amn/.mmn` export (`baandi wannier-export`, R4b).
    WannierExport,
    /// SCF followed by the constrained RPA tensors (`baandi crpa`, R4B-CRPA).
    Crpa,
    /// SCF followed by 3D bulk CRTA Boltzmann electronic transport (`baandi transport`, Transport T1).
    Transport,
    /// Shared typed multi-stage TOML workflow (`baandi workflow`, `[workflow]`).
    Workflow,
    /// Strictly model-only 3D self-consistent open-boundary Poisson-NEGF
    /// (`baandi negf-poisson-3d-model`, `[negf_poisson_3d_model]`).
    #[serde(rename = "negf-poisson-3d-model")]
    NegfPoisson3dModel,
    /// First-class NEGF quantum-transport workflow (`[negf]`, Issue #222).
    Negf,
}
impl TaskType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Scf => "scf",
            Self::Relax => "relax",
            Self::CellRelax => "cell-relax",
            Self::Md => "md",
            Self::Phonon => "phonon",
            Self::Bands => "bands",
            Self::Dos => "dos",
            Self::Nscf => "nscf",
            Self::Dielectric => "dielectric",
            Self::Rpa => "rpa",
            Self::Subspace => "subspace",
            Self::WannierExport => "wannier-export",
            Self::Crpa => "crpa",
            Self::Transport => "transport",
            Self::Workflow => "workflow",
            Self::NegfPoisson3dModel => "negf-poisson-3d-model",
            Self::Negf => "negf",
        }
    }
    /// The alias subcommand that runs this task.
    pub fn subcommand(self) -> &'static str {
        match self {
            Self::Scf => "run",
            Self::Relax | Self::CellRelax => "relax",
            Self::Md => "md",
            Self::Phonon => "phonon",
            Self::Bands => "bands",
            Self::Dos => "dos",
            Self::Nscf => "nscf",
            Self::Dielectric => "dielectric",
            Self::Rpa => "rpa",
            Self::Subspace => "subspace",
            Self::WannierExport => "wannier-export",
            Self::Crpa => "crpa",
            Self::Transport => "transport",
            Self::Workflow => "workflow",
            Self::NegfPoisson3dModel => "negf-poisson-3d-model",
            Self::Negf => "negf",
        }
    }
}

/// The `[task]` input table.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TaskTable {
    #[serde(rename = "type")]
    pub kind: TaskType,
    /// relax / cell-relax: continue from `restart.json` in the output directory.
    pub resume: bool,
    /// nscf: per-k checkpoint directory; rpa: per-q checkpoint directory
    /// (relative to the working directory).
    pub checkpoint_dir: Option<PathBuf>,
}

/// A bare invocation resolved to one existing subcommand.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub task: TaskType,
    pub input: PathBuf,
    /// `[output] directory`, default `results`, relative to the working directory.
    pub output_dir: PathBuf,
    pub resume: bool,
    pub checkpoint_dir: Option<PathBuf>,
}

/// Output directory of an input, as every driver resolves it.
pub fn output_dir(value: &toml::Value) -> PathBuf {
    PathBuf::from(
        value
            .get("output")
            .and_then(|o| o.get("directory"))
            .and_then(|d| d.as_str())
            .unwrap_or("results"),
    )
}

/// Resolve the task of an input text. Only the `[task]`, `[relax]` and
/// `[output]` tables are read here; the selected driver parses the full input.
pub fn resolve_text(input: &Path, text: &str) -> Result<Resolved, String> {
    let value: toml::Value =
        toml::from_str(text).map_err(|e| format!("{}: {e}", input.display()))?;
    let table: TaskTable = match value.get("task") {
        Some(t) => t
            .clone()
            .try_into()
            .map_err(|e| format!("{}: [task]: {e}", input.display()))?,
        None => TaskTable::default(),
    };
    let explicit = value.get("task").is_some_and(|t| t.get("type").is_some());
    let relax = value.get("relax");
    let bomd = value.get("md").and_then(|m| m.get("bomd"));
    let phonon = value.get("phonon");
    let workflow = value.get("workflow");
    let negf3d = value.get("negf_poisson_3d_model");
    let negf = value.get("negf");
    let mode = relax
        .and_then(|r| r.get("mode"))
        .and_then(|m| m.as_str())
        .unwrap_or("ions");
    match table.kind {
        TaskType::Relax | TaskType::CellRelax if relax.is_none() => {
            return Err(format!(
                "task.type = \"{}\" requires a [relax] table",
                table.kind.name()
            ));
        }
        TaskType::Relax if mode != "ions" => {
            return Err(format!(
                "task.type = \"relax\" is fixed-cell; relax.mode = \"{mode}\" needs task.type = \"cell-relax\""
            ));
        }
        TaskType::CellRelax if mode == "ions" => {
            return Err(
                "task.type = \"cell-relax\" needs relax.mode = \"cell\" or \"ions_cell\"".into(),
            );
        }
        TaskType::Md if bomd.is_none() => {
            return Err("task.type = \"md\" requires a [md.bomd] table".into());
        }
        TaskType::Phonon if phonon.is_none() => {
            return Err("task.type = \"phonon\" requires a [phonon] table".into());
        }
        TaskType::Bands if value.get("bands").is_none() => {
            return Err("task.type = \"bands\" requires a [bands] table".into());
        }
        TaskType::Nscf if value.get("nscf").is_none() => {
            return Err("task.type = \"nscf\" requires an [nscf] table".into());
        }
        TaskType::Dielectric if value.get("response").is_none() => {
            return Err("task.type = \"dielectric\" requires a [response] table".into());
        }
        TaskType::Rpa if value.get("response").is_none() => {
            return Err("task.type = \"rpa\" requires a [response] table".into());
        }
        TaskType::Subspace if value.get("subspace").is_none() => {
            return Err("task.type = \"subspace\" requires a [subspace] table".into());
        }
        TaskType::WannierExport if value.get("subspace").is_none() => {
            return Err("task.type = \"wannier-export\" requires a [subspace] table".into());
        }
        TaskType::Crpa if value.get("subspace").is_none() || value.get("crpa").is_none() => {
            return Err("task.type = \"crpa\" requires [subspace] and [crpa] tables".into());
        }
        TaskType::Workflow if workflow.is_none() => {
            return Err("task.type = \"workflow\" requires a [workflow] table".into());
        }
        TaskType::NegfPoisson3dModel if negf3d.is_none() => {
            return Err(
                "task.type = \"negf-poisson-3d-model\" requires a [negf_poisson_3d_model] table"
                    .into(),
            );
        }
        TaskType::Negf if negf.is_none() => {
            return Err("task.type = \"negf\" requires a [negf] table".into());
        }
        TaskType::Scf if relax.is_some() => {
            return Err(if explicit {
                "task.type = \"scf\" with a [relax] table: remove [relax] or set task.type = \"relax\" / \"cell-relax\"".into()
            } else {
                "a [relax] table does not select relaxation by itself: set [task] type = \"relax\" (or \"cell-relax\")".into()
            });
        }
        TaskType::Scf if bomd.is_some() => {
            return Err(if explicit {
                "task.type = \"scf\" with a [md.bomd] table: remove [md.bomd] or set task.type = \"md\"".into()
            } else {
                "a [md.bomd] table does not select MD by itself: set [task] type = \"md\"".into()
            });
        }
        TaskType::Scf if phonon.is_some() => {
            return Err(if explicit {
                "task.type = \"scf\" with a [phonon] table: remove [phonon] or set task.type = \"phonon\"".into()
            } else {
                "a [phonon] table does not select phonons by itself: set [task] type = \"phonon\""
                    .into()
            });
        }
        TaskType::Scf if workflow.is_some() => {
            return Err(if explicit {
                "task.type = \"scf\" with a [workflow] table: remove [workflow] or set task.type = \"workflow\"".into()
            } else {
                "a [workflow] table does not select a workflow by itself: set [task] type = \"workflow\""
                    .into()
            });
        }
        other if workflow.is_some() && other != TaskType::Workflow => {
            return Err(format!(
                "task.type = \"{}\" with a [workflow] table: remove [workflow] or set task.type = \"workflow\"",
                other.name()
            ));
        }
        TaskType::Scf if negf3d.is_some() => {
            return Err(if explicit {
                "task.type = \"scf\" with a [negf_poisson_3d_model] table: remove [negf_poisson_3d_model] or set task.type = \"negf-poisson-3d-model\"".into()
            } else {
                "a [negf_poisson_3d_model] table does not select negf-poisson-3d-model by itself: set [task] type = \"negf-poisson-3d-model\""
                    .into()
            });
        }
        other if negf3d.is_some() && other != TaskType::NegfPoisson3dModel => {
            return Err(format!(
                "task.type = \"{}\" with a [negf_poisson_3d_model] table: remove [negf_poisson_3d_model] or set task.type = \"negf-poisson-3d-model\"",
                other.name()
            ));
        }
        TaskType::Scf if negf.is_some() => {
            return Err(if explicit {
                "task.type = \"scf\" with a [negf] table: remove [negf] or set task.type = \"negf\""
                    .into()
            } else {
                "a [negf] table does not select NEGF by itself: set [task] type = \"negf\"".into()
            });
        }
        other if negf.is_some() && other != TaskType::Negf => {
            return Err(format!(
                "task.type = \"{}\" with a [negf] table: remove [negf] or set task.type = \"negf\"",
                other.name()
            ));
        }
        _ => {}
    }
    if table.resume
        && !matches!(
            table.kind,
            TaskType::Relax | TaskType::CellRelax | TaskType::Md
        )
    {
        return Err("task.resume applies to relax, cell-relax and md only".into());
    }
    if table.checkpoint_dir.is_some() && !matches!(table.kind, TaskType::Nscf | TaskType::Rpa) {
        return Err("task.checkpoint_dir applies to nscf and rpa only".into());
    }
    Ok(Resolved {
        task: table.kind,
        input: input.to_owned(),
        output_dir: output_dir(&value),
        resume: table.resume,
        checkpoint_dir: table.checkpoint_dir,
    })
}

pub fn resolve(input: &Path) -> Result<Resolved, String> {
    let text = std::fs::read_to_string(input).map_err(|e| format!("{}: {e}", input.display()))?;
    resolve_text(input, &text)
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: &str = "[system]\nname='x'\n";
    fn resolve(extra: &str) -> Result<Resolved, String> {
        resolve_text(Path::new("input.toml"), &format!("{BASE}{extra}"))
    }

    #[test]
    fn every_task_type_maps_onto_its_alias() {
        let cases = [
            ("", TaskType::Scf, "run"),
            ("[task]\ntype='scf'\n", TaskType::Scf, "run"),
            ("[task]\ntype='relax'\n[relax]\n", TaskType::Relax, "relax"),
            (
                "[task]\ntype='relax'\n[relax]\nmode='ions'\n",
                TaskType::Relax,
                "relax",
            ),
            (
                "[task]\ntype='cell-relax'\n[relax]\nmode='cell'\n",
                TaskType::CellRelax,
                "relax",
            ),
            (
                "[task]\ntype='cell-relax'\n[relax]\nmode='ions_cell'\n",
                TaskType::CellRelax,
                "relax",
            ),
            ("[task]\ntype='md'\n[md.bomd]\n", TaskType::Md, "md"),
            (
                "[task]\ntype='phonon'\n[phonon]\n",
                TaskType::Phonon,
                "phonon",
            ),
            ("[task]\ntype='bands'\n[bands]\n", TaskType::Bands, "bands"),
            ("[task]\ntype='dos'\n", TaskType::Dos, "dos"),
            ("[task]\ntype='nscf'\n[nscf]\n", TaskType::Nscf, "nscf"),
            (
                "[task]\ntype='dielectric'\n[response]\n",
                TaskType::Dielectric,
                "dielectric",
            ),
            (
                "[task]\ntype='rpa'\n[response]\n[rpa]\n",
                TaskType::Rpa,
                "rpa",
            ),
            (
                "[task]\ntype='subspace'\n[subspace]\n",
                TaskType::Subspace,
                "subspace",
            ),
            (
                "[task]\ntype='wannier-export'\n[subspace]\n",
                TaskType::WannierExport,
                "wannier-export",
            ),
            (
                "[task]\ntype='crpa'\n[subspace]\n[crpa]\n",
                TaskType::Crpa,
                "crpa",
            ),
            (
                "[task]\ntype='transport'\n[transport]\n",
                TaskType::Transport,
                "transport",
            ),
            (
                "[task]\ntype='workflow'\n[workflow]\nstages=[]\n",
                TaskType::Workflow,
                "workflow",
            ),
            (
                "[task]\ntype='negf-poisson-3d-model'\n[negf_poisson_3d_model]\n",
                TaskType::NegfPoisson3dModel,
                "negf-poisson-3d-model",
            ),
            (
                "[task]\ntype='negf'\n[negf]\nmode='reuse'\n",
                TaskType::Negf,
                "negf",
            ),
        ];
        for (extra, task, alias) in cases {
            let r = resolve(extra).unwrap_or_else(|e| panic!("{extra}: {e}"));
            assert_eq!(r.task, task, "{extra}");
            assert_eq!(r.task.subcommand(), alias);
            assert_eq!(r.output_dir, PathBuf::from("results"));
        }
        let r = resolve("[task]\ntype='relax'\nresume=true\n[relax]\n[output]\ndirectory='out'\n")
            .unwrap();
        assert!(r.resume);
        assert_eq!(r.output_dir, PathBuf::from("out"));
        let r = resolve("[task]\ntype='md'\nresume=true\n[md.bomd]\n").unwrap();
        assert_eq!(r.task, TaskType::Md);
        assert!(r.resume);
        let r = resolve("[task]\ntype='nscf'\ncheckpoint_dir='ck'\n[nscf]\n").unwrap();
        assert_eq!(r.checkpoint_dir, Some(PathBuf::from("ck")));
        let r = resolve("[task]\ntype='rpa'\ncheckpoint_dir='q'\n[response]\n").unwrap();
        assert_eq!(r.checkpoint_dir, Some(PathBuf::from("q")));
    }

    #[test]
    fn inconsistent_task_tables_reject() {
        for (extra, needle) in [
            ("[relax]\n", "does not select relaxation"),
            ("[task]\ntype='scf'\n[relax]\n", "remove [relax]"),
            ("[task]\ntype='relax'\n", "requires a [relax] table"),
            ("[md.bomd]\n", "does not select MD"),
            ("[task]\ntype='scf'\n[md.bomd]\n", "remove [md.bomd]"),
            ("[task]\ntype='md'\n", "requires a [md.bomd] table"),
            ("[phonon]\n", "does not select phonons"),
            ("[task]\ntype='scf'\n[phonon]\n", "remove [phonon]"),
            ("[task]\ntype='phonon'\n", "requires a [phonon] table"),
            ("[task]\ntype='relax'\n[relax]\nmode='cell'\n", "cell-relax"),
            ("[task]\ntype='cell-relax'\n[relax]\n", "needs relax.mode"),
            ("[task]\ntype='bands'\n", "[bands]"),
            ("[task]\ntype='nscf'\n", "[nscf]"),
            ("[task]\ntype='dielectric'\n", "[response]"),
            ("[task]\ntype='rpa'\n[rpa]\n", "[response]"),
            ("[task]\ntype='subspace'\n", "[subspace]"),
            ("[task]\ntype='wannier-export'\n", "[subspace]"),
            ("[task]\ntype='crpa'\n[subspace]\n", "[crpa]"),
            ("[workflow]\nstages=[]\n", "does not select a workflow"),
            (
                "[task]\ntype='scf'\n[workflow]\nstages=[]\n",
                "remove [workflow]",
            ),
            (
                "[task]\ntype='bands'\n[bands]\n[workflow]\nstages=[]\n",
                "remove [workflow]",
            ),
            ("[task]\ntype='workflow'\n", "requires a [workflow] table"),
            (
                "[negf_poisson_3d_model]\n",
                "does not select negf-poisson-3d-model",
            ),
            (
                "[task]\ntype='scf'\n[negf_poisson_3d_model]\n",
                "remove [negf_poisson_3d_model]",
            ),
            (
                "[task]\ntype='bands'\n[bands]\n[negf_poisson_3d_model]\n",
                "remove [negf_poisson_3d_model]",
            ),
            (
                "[task]\ntype='workflow'\n[workflow]\nstages=[]\n[negf_poisson_3d_model]\n",
                "remove [negf_poisson_3d_model]",
            ),
            (
                "[task]\ntype='negf-poisson-3d-model'\n[negf_poisson_3d_model]\n[workflow]\nstages=[]\n",
                "remove [workflow]",
            ),
            (
                "[task]\ntype='negf-poisson-3d-model'\n",
                "requires a [negf_poisson_3d_model] table",
            ),
            (
                "[task]\ntype='negf-poisson-3d-model'\nresume=true\n[negf_poisson_3d_model]\n",
                "relax, cell-relax and md only",
            ),
            (
                "[task]\ntype='negf-poisson-3d-model'\ncheckpoint_dir='x'\n[negf_poisson_3d_model]\n",
                "nscf and rpa only",
            ),
            ("[negf]\nmode='reuse'\n", "does not select NEGF"),
            (
                "[task]\ntype='scf'\n[negf]\nmode='reuse'\n",
                "remove [negf]",
            ),
            (
                "[task]\ntype='bands'\n[bands]\n[negf]\nmode='reuse'\n",
                "remove [negf]",
            ),
            ("[task]\ntype='negf'\n", "requires a [negf] table"),
            (
                "[task]\ntype='negf'\n[negf]\n[negf_poisson_3d_model]\n",
                "remove [negf_poisson_3d_model]",
            ),
            (
                "[task]\ntype='negf-poisson-3d-model'\n[negf_poisson_3d_model]\n[negf]\n",
                "remove [negf]",
            ),
            (
                "[task]\ntype='workflow'\n[workflow]\nstages=[]\n[negf]\n",
                "remove [negf]",
            ),
            (
                "[task]\ntype='negf'\n[negf]\n[workflow]\nstages=[]\n",
                "remove [workflow]",
            ),
            ("[task]\ntype='unknown-job'\n", "unknown variant"),
            (
                "[task]\ntype='scf'\nresume=true\n",
                "relax, cell-relax and md only",
            ),
            (
                "[task]\ntype='dos'\ncheckpoint_dir='x'\n",
                "nscf and rpa only",
            ),
            ("[task]\nkind='scf'\n", "unknown field"),
        ] {
            let e = resolve(extra).unwrap_err();
            assert!(e.contains(needle), "{extra}: {e}");
        }
    }
}
