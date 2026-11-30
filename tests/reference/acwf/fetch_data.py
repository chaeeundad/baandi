#!/usr/bin/env python3
"""Collect the ACWF structure sets and reference JSON files into one data directory.

  python3 -I tests/reference/acwf/fetch_data.py --from-zip ACWF-verification-data-and-scripts.zip --out DATA
  python3 -I tests/reference/acwf/fetch_data.py --from-github --out DATA

Layout written: DATA/xsf/{unaries,oxides}/<System>.xsf and DATA/reference/<name>.json.
Every file is checked against sources.json; a mismatch is an error unless
--allow-mismatch is given (then it is recorded in DATA/fetch-record.json).
Standard library only; nothing of this data is committed to the repository.
"""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import sys
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
SETS = ("unaries", "oxides")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-zip", type=pathlib.Path, help="Materials Cloud ACWF-verification-data-and-scripts.zip")
    src.add_argument("--from-github", action="store_true", help="raw files of the pinned acwf-verification-scripts commit")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--allow-mismatch", action="store_true")
    args = ap.parse_args(argv)
    sources = json.loads((HERE / "sources.json").read_text())
    gh = sources["github"]
    refs = {pathlib.PurePosixPath(p).name: meta for p, meta in gh["files"].items()}
    record = {"schema": "baandi-acwf-fetch-1", "mode": "zip" if args.from_zip else "github", "files": {}, "mismatches": []}

    if args.from_zip:
        blob = args.from_zip.read_bytes()
        zsha = sha256(blob)
        expected = sources["materials_cloud_archive"]["sha256"]
        record["zip"] = {"path": str(args.from_zip.resolve()), "sha256": zsha, "expected": expected}
        if zsha != expected:
            record["mismatches"].append(f"zip sha256 {zsha} != {expected}")
        zf = zipfile.ZipFile(args.from_zip)
        names = zf.namelist()

        def get_xsf(set_name):
            marker = f"xsfs-{set_name}-verification-PBE-v1/"
            found = {}
            for n in names:
                base = pathlib.PurePosixPath(n).name
                # Skip macOS metadata (__MACOSX/ tree, AppleDouble "._" files).
                if "__MACOSX/" in n or base.startswith("._"):
                    continue
                if marker in n and n.endswith(".xsf") and "/old-sets/" not in n:
                    found.setdefault(pathlib.PurePosixPath(n).name, n)
            return {k: zf.read(v) for k, v in found.items()}

        def get_ref(name):
            hits = [n for n in names if pathlib.PurePosixPath(n).name == name and "__MACOSX/" not in n]
            return zf.read(sorted(hits, key=len)[0]) if hits else None
    else:
        def fetch(rel):
            with urllib.request.urlopen(gh["raw_base"] + rel, timeout=60) as r:  # noqa: S310 (pinned https URL)
                return r.read()

        def get_xsf(set_name):
            d = sources["xsf_dirs"][set_name]
            names = sorted(sources["xsf_sha256"][set_name])
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                blobs = list(pool.map(lambda n: fetch(f"{d}/{n}"), names))
            return dict(zip(names, blobs))

        def get_ref(name):
            rel = next(p for p in gh["files"] if pathlib.PurePosixPath(p).name == name)
            return fetch(rel)

    for set_name in SETS:
        files = get_xsf(set_name)
        expected = sources["xsf_sha256"][set_name]
        missing = sorted(set(expected) - set(files))
        if missing:
            record["mismatches"].append(f"{set_name}: {len(missing)} XSF files missing, e.g. {missing[:3]}")
        target = args.out / "xsf" / set_name
        target.mkdir(parents=True, exist_ok=True)
        unexpected = sorted(set(files) - set(expected))
        if unexpected:
            record["mismatches"].append(f"{set_name}: {len(unexpected)} unexpected XSF files, e.g. {unexpected[:3]}")
            files = {k: v for k, v in files.items() if k in expected}
        for name, data in sorted(files.items()):
            h = sha256(data)
            if expected[name] != h:
                record["mismatches"].append(f"xsf/{set_name}/{name} sha256 {h} != {expected[name]}")
            (target / name).write_bytes(data)
            record["files"][f"xsf/{set_name}/{name}"] = h
    for name, meta in refs.items():
        data = get_ref(name)
        if data is None:
            if "AE-average" in name:
                record["mismatches"].append(f"reference {name} not found in source")
            else:  # the same-pseudopotential QE result is an optional cross-check
                record.setdefault("optional_missing", []).append(name)
            continue
        h = sha256(data)
        if h != meta["sha256"]:
            record["mismatches"].append(f"reference {name} sha256 {h} != {meta['sha256']}")
        (args.out / "reference").mkdir(parents=True, exist_ok=True)
        (args.out / "reference" / name).write_bytes(data)
        record["files"][f"reference/{name}"] = h
    (args.out / "fetch-record.json").write_text(json.dumps(record, indent=1) + "\n")
    n_xsf = sum(1 for k in record["files"] if k.startswith("xsf/"))
    print(f"fetched {n_xsf} XSF and {len(record['files']) - n_xsf} reference files into {args.out}")
    for m in record["mismatches"]:
        print("MISMATCH", m, file=sys.stderr)
    return 0 if (not record["mismatches"] or args.allow_mismatch) else 2


if __name__ == "__main__":
    sys.exit(main())
