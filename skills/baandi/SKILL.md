---
name: baandi
description: Write, validate, run and interpret BAANDI plane-wave DFT calculations from a stated intent (energy, relaxation, cell relaxation, band structure, DOS, magnetism, metals, molecules, slabs, implicit solvent, QM/MM, dielectric/RPA). Use when a user asks for a DFT calculation with BAANDI or gives a structure (POSCAR, extxyz, formula) and a physical question.
---

# BAANDI calculations

Read [the agent guide](../../docs/agent-guide/README.md) first (decision tables,
numerical defaults, spin rules, what BAANDI cannot do), then the one recipe card
it points to. Key names and units: `baandi schema` or
[input-keys.md](../../docs/reference/input-keys.md); never invent a key.

Workflow:

1. Classify the system (molecule, bulk insulator, metal, magnetic, slab,
   solvated, embedded) and the task (scf, relax, cell-relax, bands, dos,
   dielectric, rpa, subspace/crpa); refuse what the guide lists as unavailable.
2. Copy the recipe input from `docs/agent-guide/recipes/inputs/`, put in the
   structure, the UPF paths (norm-conserving UPF v2 matching `[xc]`), the cutoff
   from the pseudopotential hints and the k mesh from the spacing rule.
3. `baandi validate input.toml --json` until `"valid": true`; fix every error,
   address every warning.
4. `baandi explain input.toml`: check the resolved values against the intent.
5. Check host RAM, load and free disk first, pick safe `[scf] threads`, then run
   `baandi -i input.toml` in a fresh output directory; exit 0 only counts.
6. Read `results.json` (`verified`, energies, forces, moments) and the task's
   files; report numbers with units, settings and every assumption made.
7. Visualization (when asked): render a single-file interactive 3D WebGL viewer
   (`3Dmol.js` or `Three.js` in Artifact/Canvas/local HTML) with VESTA/VMD features
   (CPK spheres/bonds, unit cell, supercell, polyhedra, axis views, measure,
   forces/trajectory, `.cube`/`.xsf` isosurfaces, PNG export; JSmol only over
   local HTTP on request) and note `POSCAR`/`CIF`/`XSF`/`.cube` paths for VESTA/VMD.
