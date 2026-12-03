#!/usr/bin/env python3
"""Generate paired QE/BAANDI inputs from explicit cases and a UPF manifest."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "acwf"))
import acwf_common as ac


def geometry(case, scale=1., displaced=False):
    rows = [[x * case["a_angstrom"] * scale ** (1/3) for x in r] for r in case["lattice_in_a"]]
    atoms = [[el, *coords] for el, *coords in case["atoms"]]
    # One atom shifted 0.01 Angstrom along Cartesian x, not all atoms translated.
    if displaced:
        delta = ac.cartesian_to_fractional(rows, [0.01, 0, 0])
        atoms[0][1:] = [x + d for x, d in zip(atoms[0][1:], delta)]
    return rows, atoms


def render(case, potentials, cutoff, family, *, scale=1., displaced=False, timing=False):
    rows, atoms = geometry(case, scale, displaced)
    elements = list(dict.fromkeys(atom[0] for atom in atoms))
    missing = set(elements) - set(potentials)
    if missing:
        raise ValueError("missing potentials: " + ",".join(sorted(missing)))
    n = len(atoms)
    ne = sum(float(potentials[atom[0]]["z_valence"]) for atom in atoms)
    # Explicit common band rule: 20% empty states, at least four spare bands.
    bands = math.ceil(ne / 2) + max(4, math.ceil(.2 * ne / 2))
    spin = case["spin"] != "unpolarized"
    if spin:
        bands += math.ceil(max(abs(x) for x in case.get("initial_site_moments", [case.get("initial_moment_per_atom", 0)])) * n / 2)
    labels, moments = [], {}
    for i, (el, *_) in enumerate(atoms):
        moment = case.get("initial_site_moments", [case.get("initial_moment_per_atom", 0)] * n)[i]
        label = el + ("1" if moment > 0 else "2") if case["spin"] == "afm" and moment else el
        labels.append(label)
        moments[label] = moment / float(potentials[el]["z_valence"])
    species = dict(zip(labels, [atom[0] for atom in atoms]))
    dual = 4 if family == "nc" else 8
    for el in elements:
        dual = max(dual, potentials[el].get("density_dual", dual))
    threshold_ry = n * 1e-10
    lines = ["&CONTROL", " calculation='scf', restart_mode='from_scratch',",
             " prefix='c5', pseudo_dir='/', outdir='./scratch',",
             f" tprnfor={'.false.' if timing else '.true.'}, tstress={'.false.' if timing else '.true.'}, disk_io='none', verbosity='high',", "/",
             "&SYSTEM", f" ibrav=0, nat={n}, ntyp={len(species)},",
             f" ecutwfc={cutoff:.16g}, ecutrho={dual * cutoff:.16g}, nbnd={bands},",
             " input_dft='PBE', occupations='smearing', smearing='fermi-dirac', degauss=0.0045,"]
    if spin:
        lines.append(" nspin=2,")
        for i, label in enumerate(species, 1):
            lines.append(f" starting_magnetization({i})={moments[label]:.16g},")
    lines += ["/", "&ELECTRONS", f" conv_thr={threshold_ry:.16g}, electron_maxstep=300,",
              " startingpot='atomic', startingwfc='atomic', mixing_beta=0.7,", "/", "ATOMIC_SPECIES"]
    for label, el in species.items():
        # Mass is unused by SCF/forces/stress; no dynamics or phonons are requested.
        path = str(Path(potentials[el]["path"]).resolve())
        if any(c.isspace() or c in "'\"" for c in path):
            raise ValueError("potential path contains whitespace or quotes")
        lines.append(f"{label} 1.0 {path}")
    lines += ["CELL_PARAMETERS angstrom", *[" ".join(f"{x:.17g}" for x in row) for row in rows],
              "ATOMIC_POSITIONS crystal"]
    lines += [label + " " + " ".join(f"{x:.17g}" for x in atom[1:]) for label, atom in zip(labels, atoms)]
    lines += ["K_POINTS automatic", " ".join(map(str, case["kgrid"])) + " 0 0 0"]
    qe = "\n".join(lines) + "\n"
    baandi = None
    if family == "nc":
        atom_text = "\n".join(label + " " + " ".join(f"{x:.17g}" for x in atom[1:])
                              for label, atom in zip(labels, atoms))
        baandi = (f'[structure]\nname={json.dumps(case["id"])}\nlattice_unit="angstrom"\n'
                  f'lattice={json.dumps(rows)}\ncoordinates="fractional"\natoms="""\n{atom_text}\n"""\n'
                  '\n[pseudopotentials]\n')
        for label, el in species.items():
            path = json.dumps(potentials[el]["path"])
            baandi += (f'{label}={{path={path}, element={json.dumps(el)}}}\n'
                       if label != el else f'{label}={path}\n')
        baandi += (f'\n[basis]\necutwfc_ry={cutoff}\nkgrid={json.dumps(case["kgrid"])}\nkshift=[0,0,0]\n'
                   '\n[xc]\nfunctional="pbe"\n\n[occupations]\nmode="fermi_dirac"\nsmearing_ha=0.00225\n'
                   '\n[symmetry]\nmode="auto"\n'
                   f'\n[scf]\nnbands={bands}\nthreads=1\nmax_iterations=300\nstandard_threshold_ha={threshold_ry/2}\n'
                   'start_density="atomic"\nstart_wavefunctions="atomic"\nverify="fixed_point"\n')
        if spin:
            baandi += '\n[spin]\nmode="collinear"\n'
            if case["spin"] == "afm":
                baandi += 'starting_magnetization={' + ', '.join(
                    f'{label}={moment:.16g}' for label, moment in moments.items()) + '}\n'
            else:
                baandi += f'initial_moment_seed={case["initial_moment_per_atom"] * n}\n'
    meta = {"case": case["id"], "family": family, "natoms": n, "electrons": ne,
            "nbands": bands, "state": case["spin"], "ecutwfc_ry": cutoff,
            "ecutrho_ry": dual * cutoff, "kgrid": case["kgrid"], "volume_scale": scale,
            "displaced": displaced, "volume_angstrom3": ac.cell_volume(rows),
            "derivatives_requested": not timing,
            "geometry_sha256": hashlib.sha256(json.dumps([rows, atoms]).encode()).hexdigest(),
            "potentials": {el: potentials[el] for el in elements},
            "baandi_unavailable": None if family == "nc" else "BAANDI currently supports NC only",
            "baandi_requires": "PR #59 per-species starting_magnetization support" if family == "nc" and case["spin"] == "afm" else None,
            "magnetic_state_qualification": "pending paired PBE, U-free AFM pilot" if case["spin"] == "afm" else None,
            "timing_eligible": False, "timing_pending": "match actual FFT grids and independently qualify accuracy before timing"}
    return qe, baandi, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--potentials", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", default="si")
    p.add_argument("--family", choices=("nc", "paw", "uspp"), required=True)
    p.add_argument("--cutoffs", default="20,30,40,60,80,120,160,200")
    p.add_argument("--eos", action="store_true", help="five volume points, only after cutoff qualification")
    p.add_argument("--timing", action="store_true", help="SCF-only workload, no forces/stress; requires later qualification")
    args = p.parse_args()
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    case = next(c for c in cases if c["id"] == args.case)
    potentials = json.loads(args.potentials.read_text())[args.family]
    for cut in map(float, args.cutoffs.split(",")):
        if not math.isfinite(cut) or cut <= 0:
            raise ValueError("cutoffs must be finite and positive")
        geometries = [(s, False) for s in (.94, .97, 1., 1.03, 1.06)] if args.eos else [(1., False), (1., True)]
        for scale, displaced in geometries:
            label = f"volume-{scale:g}" if args.eos else ("displaced" if displaced else "equilibrium")
            if args.timing:
                label = "timing-" + label
            target = args.out / args.case / args.family / f"cut-{cut:g}" / label
            target.mkdir(parents=True, exist_ok=True)
            qe, baandi, meta = render(case, potentials, cut, args.family, scale=scale, displaced=displaced, timing=args.timing)
            (target / "qe.in").write_text(qe)
            meta["qe_input_sha256"] = hashlib.sha256(qe.encode()).hexdigest()
            if baandi:
                (target / "baandi.toml").write_text(baandi)
                meta["baandi_input_sha256"] = hashlib.sha256(baandi.encode()).hexdigest()
            (target / "input-record.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
