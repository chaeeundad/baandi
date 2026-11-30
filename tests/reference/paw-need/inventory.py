#!/usr/bin/env python3
"""Read-only dev08 inventory; never download or modify potential files."""
import argparse
import hashlib
import json
import pathlib
import re
import socket
import xml.etree.ElementTree as ET

ELEMENTS = ("Si", "Mg", "O", "Ga", "N", "Cu", "Fe", "Ni", "Sr", "V", "Ce")


def upf_header(path):
    data = path.read_bytes()
    text = data.decode("utf-8", errors="replace")
    match = re.search(r"<PP_HEADER\b[^>]*>", text, re.S)
    if match and "=" in match.group():
        tag = match.group().rstrip("> ").rstrip("/") + "/>"
        header = ET.fromstring(tag).attrib
        return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data), "header": header}
    legacy = re.search(r"<PP_HEADER>\s*(.*?)</PP_HEADER>", text, re.S)
    if legacy:
        lines = [line.strip() for line in legacy.group(1).splitlines() if line.strip()]
        if len(lines) >= 11 and lines[2].split()[0] == "US":
            header = {"element": lines[1].split()[0], "pseudo_type": "USPP",
                      "z_valence": lines[5].split()[0],
                      "functional": " ".join(lines[4].split()[:5]),
                      "format": "UPF v1", "relativistic": "scalar" if
                      "Scalar-Relativistic Calculation" in text else "unknown",
                      "has_so": "true" if "<PP_SPIN_ORB" in text else "false"}
            return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data), "header": header}
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data), "header": None, "reason": "UPF v1 or unrecognized header"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    entries, errors = [], []
    for directory in args.directories:
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() == ".upf":
                try:
                    entry = upf_header(path)
                    header = entry["header"]
                    if header is None or header.get("element", "").strip() in ELEMENTS:
                        entries.append(entry)
                except (OSError, ET.ParseError) as error:
                    errors.append({"path": str(path), "error": str(error)})
    print(json.dumps({"host": socket.gethostname(), "potentials": entries,
                      "errors": errors}, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
