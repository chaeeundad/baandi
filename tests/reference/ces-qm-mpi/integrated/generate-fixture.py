#!/usr/bin/env python3
"""Regenerate the synthetic Gamma fixture using this repository's Rust helper.

Usage: python3 -I generate-fixture.py REPO LIBM_RLIB OUTPUT_XML
Use rustc from the same toolchain that compiled LIBM_RLIB (existing target/*/deps).
No dataset is committed. The nonlocal runner derives its fixture from this file.
"""
from pathlib import Path
import subprocess, sys, tempfile
repo, libm, output = (Path(x).resolve() for x in sys.argv[1:])
source = (repo / "crates/dft-cli/tests/common/mod.rs").read_text()
source = source.replace("use dft_physics::data::erf;", "use libm::erf;")
source += '\nfn main() { print!("{}", gaussian_with(2.0, 0.95, false, 161).replace("Xx", "He")); }\n'
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "fixture.rs").write_text(source)
    subprocess.run(["rustc", "--edition=2021", str(tmp / "fixture.rs"), "--extern", f"libm={libm}", "-L", f"dependency={libm.parent}", "-o", str(tmp / "fixture")], check=True)
    with output.open("wb") as stream:
        subprocess.run([str(tmp / "fixture")], stdout=stream, check=True)
