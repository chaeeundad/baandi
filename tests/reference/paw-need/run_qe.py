#!/usr/bin/env python3
"""Run one bounded QE job in a new attempt directory with complete provenance.

This runner does not reserve cores. Use only after coordination on issue #31.
An executable wrapper may supply MPI/binding; its command is preserved verbatim.
No run is automatically qualified for a timing comparison.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parse_qe import parse


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--attempt", type=Path, required=True)
    p.add_argument("--pw", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--model", choices=("one_core", "mpi8"), required=True)
    p.add_argument("--nk", type=int, default=1, help="QE k-point pools for the configuration scan")
    p.add_argument("--nd", type=int, default=1, help="QE diagonalization ranks for the configuration scan")
    p.add_argument("--coordination-url", required=True)
    p.add_argument("--signal-dir", type=Path, default=Path("/scr/mino/rustdft/signals"))
    p.add_argument("launcher", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if socket.gethostname().split(".")[0] != "dev08":
        raise SystemExit("QE reference runs are restricted to dev08")
    if not 0 < args.timeout <= 7200:
        raise SystemExit("timeout must be 1..7200 seconds")
    ranks = 1 if args.model == "one_core" else 8
    if args.nk < 1 or ranks % args.nk or args.nd not in (1, 4) or args.nd > ranks // args.nk:
        raise SystemExit("invalid pool/diagonalization layout for the declared model")
    if not args.coordination_url.startswith("https://github.com/chaeeundad/baandi/issues/31#issuecomment-"):
        raise SystemExit("record the coordination comment URL")
    launcher = args.launcher[1:] if args.launcher[:1] == ["--"] else args.launcher
    if not launcher:
        raise SystemExit("explicit CPU-binding launcher required")
    meta = json.loads((args.input_dir / "input-record.json").read_text())
    for potential in meta["potentials"].values():
        if sha(potential["path"]) != potential["sha256"]:
            raise SystemExit("potential hash changed: " + potential["path"])
    source = args.input_dir / "qe.in"
    if sha(source) != meta["qe_input_sha256"]:
        raise SystemExit("input differs from its manifest")
    args.attempt.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, args.attempt / "qe.in")
    pw = args.pw.resolve()
    command = [*launcher, str(pw), "-nk", str(args.nk), "-nd", str(args.nd), "-in", "qe.in"]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    record = {**meta, "host": socket.gethostname(), "command": command,
              "pw_sha256": sha(pw), "model": args.model,
              "qe_pools": args.nk, "qe_diagonalization_ranks": args.nd,
              "coordination_url": args.coordination_url,
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "environment": {k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
              "accuracy_qualified": False, "converged": False,
              "launcher_binding_must_be_verified": True}
    signal_id = "codex-c5-" + uuid.uuid4().hex
    args.signal_dir.mkdir(parents=True, exist_ok=True)
    record["signal_id"] = signal_id
    (args.signal_dir / (signal_id + ".started")).write_text(str(args.attempt.resolve()) + "\n")
    start = time.monotonic()
    timed = ["/usr/bin/time", "-f", "%e %M", "-o", "time-rss.txt", *command]
    with (args.attempt / "stdout.log").open("w") as stdout, (args.attempt / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(timed, cwd=args.attempt, env=env, stdout=stdout, stderr=stderr,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            # Only this runner's newly-created process group is terminated.
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    record.update(exit_code=code, wall_s=time.monotonic()-start)
    output = (args.attempt / "stdout.log").read_text(errors="replace")
    record["stdout_sha256"] = sha(args.attempt / "stdout.log")
    if code == 0:
        try:
            record.update(parse(output, meta["natoms"], require_derivatives=meta.get("derivatives_requested", True)))
        except ValueError as error:
            record["parse_error"] = str(error)
    timing = args.attempt / "time-rss.txt"
    if timing.exists():
        record["time_rss_raw"] = timing.read_text()
        record["rss_scope"] = "GNU time maximum child RSS in KiB; not aggregate MPI RSS"
        last = record["time_rss_raw"].strip().splitlines()
        if last and len(last[-1].split()) == 2:
            try:
                record["peak_child_rss_kib"] = int(last[-1].split()[1])
            except ValueError:
                pass
    (args.attempt / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    result_code = code if code else int(not record["converged"])
    suffix = ".done" if result_code == 0 else ".failed"
    (args.signal_dir / (signal_id + suffix)).write_text(f"{result_code} {args.attempt.resolve()}\n")
    return result_code


if __name__ == "__main__":
    raise SystemExit(main())
