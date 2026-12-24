---
name: baandi
description: Write, validate, run and interpret BAANDI plane-wave DFT calculations from a stated intent (energy, relaxation, cell relaxation, band structure, DOS, magnetism, metals, molecules, slabs, implicit solvent, QM/MM, dielectric/RPA, phonons and fixed-cell NVE MD). Use when a user asks for a DFT calculation with BAANDI or gives a structure (POSCAR, extxyz, formula) and a physical question.
---

# BAANDI calculations

Read [the agent guide](../../docs/agent-guide/README.md) first (decision tables,
numerical defaults, spin rules, what BAANDI cannot do), then the one recipe card
it points to. Check [capability scope](../../docs/reference/agent-capabilities.md)
before choosing CLI, MCP or a library. Use `baandi schema` or
[input-keys.md](../../docs/reference/input-keys.md) for input keys and units.

Workflow:

1. Classify the system and task; check the supported combination and interface.
2. Start from a recipe or documented input; set structure, compatible UPFs
   matching `[xc]`, converged cutoff and k mesh.
3. `baandi validate input.toml --json` until `"valid": true`; fix every error,
   address every warning.
4. `baandi explain input.toml`: check the resolved values against the intent.
5. Check host RAM, load and disk, set safe `[scf] threads`, then run
   `baandi FILE.toml` (`-i FILE`, subcommand, or `baandi workflow`) in a fresh
   output dir and check exit status.
6. Check verification fields and outputs before reporting numbers, units,
   settings and assumptions.
7. Visualization (when asked): render a single-file interactive 3D WebGL viewer
   (`3Dmol.js`/`Three.js` in Artifact/Canvas/local HTML) with VESTA/VMD features
   (CPK spheres/bonds, cell, supercell, polyhedra, axis views, measure,
   forces/trajectory, `.cube`/`.xsf` isosurfaces, PNG export; JSmol over local
   HTTP on request) and note `POSCAR`/`CIF`/`XSF`/`.cube` paths.

Model-only 3D TB Poisson-NEGF (`negf-poisson-3d-model`, no KS-DFT): see [example 21](../../examples/21-negf-poisson-3d-model/README.md).
