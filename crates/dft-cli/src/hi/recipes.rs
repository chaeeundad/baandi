//! Bundled BAANDI agent guide and recipe catalogue embedded into the CLI binary.
//!
//! Embedding the markdown cards and TOML inputs ensures `baandi mcp` works from any
//! working directory (even outside a git checkout of the repository) with zero network calls.

use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct RecipeSummary {
    pub id: &'static str,
    pub title: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub input_files: &'static [&'static str],
}

pub const SKILL_MD: &str = include_str!("../../../../skills/baandi/SKILL.md");
pub const AGENT_GUIDE_MD: &str = include_str!("../../../../docs/agent-guide/README.md");

struct RecipeEntry {
    summary: RecipeSummary,
    guide_md: &'static str,
    inputs: &'static [(&'static str, &'static str)],
}

const RECIPES: &[RecipeEntry] = &[
    RecipeEntry {
        summary: RecipeSummary {
            id: "scf-insulator",
            title: "Bulk Insulator / Semiconductor SCF",
            category: "scf",
            description: "Ground-state total energy, eigenvalues, and density for a periodic insulator or semiconductor with fixed occupations.",
            input_files: &["scf-insulator.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/scf-insulator.md"),
        inputs: &[(
            "scf-insulator.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/scf-insulator.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "scf-metal",
            title: "Metallic System SCF (Fermi-Dirac)",
            category: "scf",
            description: "Periodic metal with Fermi-Dirac smearing and dense k-point mesh.",
            input_files: &["scf-metal.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/scf-metal.md"),
        inputs: &[(
            "scf-metal.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/scf-metal.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "scf-magnetic",
            title: "Collinear Spin-Polarized SCF",
            category: "scf",
            description: "Collinear spin-polarized calculation with starting/fixed magnetic moments.",
            input_files: &["scf-magnetic.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/scf-magnetic.md"),
        inputs: &[(
            "scf-magnetic.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/scf-magnetic.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "scf-molecule",
            title: "Isolated Molecule in a Box",
            category: "scf",
            description: "Gamma-only molecule in a large periodic cell with sufficient vacuum.",
            input_files: &["scf-molecule.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/scf-molecule.md"),
        inputs: &[(
            "scf-molecule.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/scf-molecule.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "scf-slab",
            title: "Surface Slab SCF",
            category: "scf",
            description: "2D periodic surface slab with vacuum spacing along z and planar k-mesh.",
            input_files: &["scf-slab.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/scf-slab.md"),
        inputs: &[(
            "scf-slab.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/scf-slab.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "relax-ions",
            title: "Fixed-Cell Ionic Relaxation",
            category: "relax",
            description: "Optimize atomic positions using BFGS, FIRE, or precon_lbfgs to a force norm tolerance.",
            input_files: &["relax-ions.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/relax-ions.md"),
        inputs: &[(
            "relax-ions.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/relax-ions.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "cell-relax",
            title: "Variable-Cell Relaxation",
            category: "relax",
            description: "Joint ionic and cell optimization with stress tolerance.",
            input_files: &["cell-relax.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/cell-relax.md"),
        inputs: &[(
            "cell-relax.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/cell-relax.toml"),
        )],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "bands-dos",
            title: "Band Structure and Density of States",
            category: "electronic",
            description: "SCF followed by fixed-density k-path band structure and Gaussian-broadened DOS.",
            input_files: &["bands.toml", "dos.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/bands-dos.md"),
        inputs: &[
            (
                "bands.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/bands.toml"),
            ),
            (
                "dos.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/dos.toml"),
            ),
        ],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "environment",
            title: "Implicit Solvation, Grand-Canonical DFT & QM/MM",
            category: "multiscale",
            description: "Continuum solvation ([solvation]), fixed chemical potential ([grand_canonical]), and periodic electrostatic embedding ([embedding]).",
            input_files: &["relax-solvated.toml", "grand-canonical.toml", "qmmm.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/environment.md"),
        inputs: &[
            (
                "relax-solvated.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/relax-solvated.toml"),
            ),
            (
                "grand-canonical.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/grand-canonical.toml"),
            ),
            (
                "qmmm.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/qmmm.toml"),
            ),
        ],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "response",
            title: "Dielectric Tensor & ACFDT-RPA",
            category: "response",
            description: "Many-band NSCF, optical-limit dielectric matrix, and ACFDT-RPA correlation energy.",
            input_files: &["dielectric.toml", "rpa.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/response.md"),
        inputs: &[
            (
                "dielectric.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/dielectric.toml"),
            ),
            (
                "rpa.toml",
                include_str!("../../../../docs/agent-guide/recipes/inputs/rpa.toml"),
            ),
        ],
    },
    RecipeEntry {
        summary: RecipeSummary {
            id: "localized-orbitals",
            title: "Atomic-Orbital Subspace, Wannier90 & cRPA",
            category: "response",
            description: "Project Kohn-Sham states onto atomic orbitals, export Wannier90 files, or compute constrained RPA U/J.",
            input_files: &["localized-orbitals.toml"],
        },
        guide_md: include_str!("../../../../docs/agent-guide/recipes/localized-orbitals.md"),
        inputs: &[(
            "localized-orbitals.toml",
            include_str!("../../../../docs/agent-guide/recipes/inputs/localized-orbitals.toml"),
        )],
    },
];

pub fn list() -> Vec<&'static RecipeSummary> {
    RECIPES.iter().map(|r| &r.summary).collect()
}

pub fn get(id: &str) -> Option<serde_json::Value> {
    let entry = RECIPES.iter().find(|r| r.summary.id == id)?;
    let inputs: serde_json::Map<String, serde_json::Value> = entry
        .inputs
        .iter()
        .map(|(k, v)| {
            (
                (*k).to_string(),
                serde_json::Value::String((*v).to_string()),
            )
        })
        .collect();
    Some(serde_json::json!({
        "id": entry.summary.id,
        "title": entry.summary.title,
        "category": entry.summary.category,
        "description": entry.summary.description,
        "guide_markdown": entry.guide_md,
        "example_inputs": inputs,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipes_are_embedded_and_non_empty() {
        let all = list();
        assert!(all.len() >= 10);
        for item in all {
            let full = get(item.id).expect("recipe should exist");
            assert!(!full["guide_markdown"].as_str().unwrap().is_empty());
            assert!(!full["example_inputs"].as_object().unwrap().is_empty());
        }
    }
}
