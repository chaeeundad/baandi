#!/usr/bin/env python3
"""Fetch provider UPF data into a dev08 scratch directory; never into git."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import sys
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inventory import ELEMENTS, upf_header

PAW_NAMES = {
    "Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF", "Mg": "Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF",
    "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF", "Ga": "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF", "Cu": "Cu.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "Ni": "Ni.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "Sr.pbe-spn-kjpaw_psl.1.0.0.UPF", "V": "V.pbe-spnl-kjpaw_psl.1.0.0.UPF",
    "Ce": "Ce.pbe-spdn-kjpaw_psl.1.0.0.UPF",
}


def record(path, family, source):
    entry = upf_header(path)
    h = entry["header"]
    if h is None:
        raise ValueError("recognized UPF header required: " + str(path))
    expected = {"nc": "NC", "paw": "PAW", "uspp": "USPP"}[family]
    if h["pseudo_type"].strip() != expected or h.get("has_so", "false").strip().lower() in ("t", "true", ".true."):
        raise ValueError("wrong potential type or spin-orbit potential: " + str(path))
    functional = h.get("functional", "").split()
    if functional not in (["PBE"], ["SLA", "PW", "PBX", "PBC"],
                          ["SLA", "PW", "PBX", "PBC", "PBE"],
                          ["SLA", "PW", "PBE", "PBE", "PBE"]):
        raise ValueError("not PBE: " + repr(functional))
    return {"path": str(path.resolve()), "sha256": entry["sha256"], "source": source,
            "z_valence": float(h["z_valence"]), "header": h}


def download(url, path):
    if not path.exists():
        data = urllib.request.urlopen(url, timeout=60).read()
        path.write_bytes(data)
    return path.read_bytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nc-dir", type=Path, required=True)
    args = p.parse_args()
    if socket.gethostname().split(".")[0] != "dev08":
        raise SystemExit("potential downloads are restricted to dev08")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"nc": {}, "paw": {}, "uspp": {}, "missing": [], "archives": {}}
    nc_archive = args.nc_dir / "nc-sr-04_pbe_standard_upf.tgz"
    nc_sha = hashlib.sha256(nc_archive.read_bytes()).hexdigest()
    if nc_sha != "603d7f07d364b60b321aa5c8eb0ae809aab339c3e884e4b62f31c35370991067":
        raise ValueError("NC archive differs from the pinned ACWF source manifest")
    manifest["archives"]["pseudodojo"] = {"path": str(nc_archive), "sha256": nc_sha}
    with tarfile.open(nc_archive, "r:gz") as archive:
        for el in ELEMENTS:
            path = args.nc_dir / (el + ".upf")
            members = [m for m in archive.getmembers() if m.isfile() and Path(m.name).name == path.name]
            if len(members) == 1:
                if path.read_bytes() != archive.extractfile(members[0]).read():
                    raise ValueError("NC file differs from pinned archive: " + str(path))
                manifest["nc"][el] = record(path, "nc", "PseudoDojo nc-sr-04_pbe_standard_upf.tgz")
            elif not members:
                manifest["missing"].append({"family": "nc", "element": el, "reason": "not present in specified collection"})
            else:
                raise ValueError("ambiguous NC archive entry for " + el)
    for el, name in PAW_NAMES.items():
        path = args.out / name
        url = "https://pseudopotentials.quantum-espresso.org/upf_files/" + name
        download(url, path)
        manifest["paw"][el] = record(path, "paw", url)
    url = "https://www.physics.rutgers.edu/gbrv/all_pbe_UPF_v1.5.tar.gz"
    data = download(url, args.out / "all_pbe_UPF_v1.5.tar.gz")
    manifest["archives"]["gbrv"] = {"url": url, "sha256": hashlib.sha256(data).hexdigest()}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for el in ELEMENTS:
            candidates = [m for m in archive.getmembers() if m.isfile() and
                          re.fullmatch(el.lower() + r"_pbe_v[0-9.]+\.uspp\.F\.UPF", Path(m.name).name, re.I)]
            if not candidates:
                manifest["missing"].append({"family": "uspp", "element": el, "reason": "not present in GBRV 1.5 collection"})
                continue
            if len(candidates) != 1:
                raise ValueError("ambiguous GBRV selection for " + el)
            member = candidates[0]
            path = args.out / Path(member.name).name
            payload = archive.extractfile(member).read()
            if path.exists() and path.read_bytes() != payload:
                raise ValueError("existing potential differs: " + str(path))
            path.write_bytes(payload)
            manifest["uspp"][el] = record(path, "uspp", url + "#" + member.name)
    (args.out / "potentials.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"counts": {f: len(manifest[f]) for f in ("nc", "paw", "uspp")},
                      "missing": manifest["missing"]}))


if __name__ == "__main__":
    main()
