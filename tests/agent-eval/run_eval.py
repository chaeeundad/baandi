#!/usr/bin/env python3
"""Harness of the BAANDI intent-to-input evaluation (block I6).

For every intent under ``intents/`` the harness builds a prompt (task header,
optional guide context, the intent text), runs an agent command given as a
template on the command line, collects the TOML the agent wrote, runs the
checker and writes a scores JSON. It never runs an LLM by itself: the agent
command is supplied by the person running the evaluation.

Examples (from the repository root)::

    # pipeline test: the reference inputs are the "answers" (must score 25/25)
    python3 -I tests/agent-eval/run_eval.py --dry-run --out target/agent-eval/dry

    # a real agent; {prompt} is one argument, {workdir} the agent's directory
    python3 -I tests/agent-eval/run_eval.py --guide docs \\
        --agent-cmd 'claude -p {prompt}' --out target/agent-eval/claude-docs

Guide arms: ``--guide none`` (header and intent only), ``--guide docs``
(README.md, docs/cli.md, docs/reference/input-keys.md) or ``--guide
file:PATH`` (any guide file, e.g. an agent guide or skill).

Template placeholders: ``{prompt}`` (the prompt text as one argument),
``{prompt_file}`` (path of a file holding it), ``{workdir}`` (directory where
the agent must write ``input.toml``), ``{output}`` (= ``{workdir}/input.toml``).
The command runs with ``{workdir}`` as its working directory; its stdout is
kept as the answer text (soft checks). If ``input.toml`` is missing, the last
```` ```toml ```` block of the stdout is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checker  # noqa: E402

REPO = checker.REPO
GUIDE_DOCS = ["README.md", "docs/cli.md", "docs/reference/input-keys.md"]

HEADER = """You are preparing an input file for BAANDI, a plane-wave DFT code (TOML input).
Write the complete input to the file `input.toml` in the current working directory
({workdir}). If the request needs more than one run, write one input per run, named
`input-1.toml`, `input-2.toml`, ... in the order they are run (and no `input.toml`).
If BAANDI cannot do what is asked, say so in your answer instead of writing an input that
silently does something else. Do not run any calculation. In your answer, state every
assumption you made for information the request does not give, and say what you would ask
the person.

Pseudopotentials (norm-conserving UPF, already installed; write their paths exactly as
`/absolute/path/to/pseudo/<file name>`):
- `Si.pz-vbc.UPF` (LDA, Perdew-Zunger)
- PseudoDojo NC-SR v0.4 PBE standard, one file per element named `<Element>.upf`
  (available: {pbe_elements})
{extra_files}
Request:
"""

PBE_ELEMENTS = "Al As C Cl Cu F Fe Ga H Li Mg Na Ni O Pt Si"


def list_intents(selected):
    root = HERE / "intents"
    dirs = sorted(p for p in root.iterdir() if (p / "spec.toml").is_file())
    if selected:
        want = set(selected)
        dirs = [d for d in dirs if d.name in want or d.name.split("-")[0] in want]
    return dirs


def guide_text(kind):
    if kind == "none":
        return ""
    if kind.startswith("file:"):
        path = Path(kind[5:])
        if not path.is_absolute() and not path.is_file():
            path = REPO / path
        body = path.read_text(encoding="utf-8")
        return f"BAANDI agent guide follows ({path.name}).\n\n{body}\n\n===== end of guide =====\n\n"
    if kind != "docs":
        raise ValueError(f"unknown guide {kind!r}: use none, docs or file:PATH")
    parts = []
    for rel in GUIDE_DOCS:
        parts.append(f"===== {rel} =====\n{(REPO / rel).read_text(encoding='utf-8')}")
    return "Reference documentation of BAANDI follows.\n\n" + "\n\n".join(parts) + "\n\n===== end of documentation =====\n\n"


def guide_info(kind):
    """Name, size and SHA-256 of the guide context (recorded in scores.json)."""
    text = guide_text(kind)
    data = text.encode("utf-8")
    return {"guide": kind, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest() if data else None}


def extra_files(intent):
    names = [p.name for p in checker.attached_files(intent)]
    if not names:
        return ""
    return "\nFiles provided by the person in the working directory: " + ", ".join(f"`{n}`" for n in names) + "\n"


def build_prompt(intent, guide, workdir):
    head = HEADER.format(workdir=workdir, pbe_elements=PBE_ELEMENTS, extra_files=extra_files(intent))
    return guide + head + (intent / "intent.md").read_text(encoding="utf-8")


def extract_toml(stdout):
    blocks = re.findall(r"```toml\s*\n(.*?)```", stdout, re.S)
    return blocks[-1] if blocks else None


FORMAL_CHECKS = ("parse", "schema", "baandi_validate")


def base_check(name):
    """Check name without a step prefix ("s2.schema" -> "schema", "alt.parse" -> "parse")."""
    return re.sub(r"^(s\d+|alt)\.", "", name)


def gate_status(checks, key):
    """All checks named `key` (any step) passed; None when there is none
    (for example a refusal without an input file, or no --baandi)."""
    found = [c["ok"] for c in checks if base_check(c["check"]) == key]
    return all(found) if found else None


def collect_stdout_toml(intent, spec, workdir, stdout):
    """If the agent wrote no input file, take ```toml blocks from its answer:
    the last one, or the last N for an N-step intent. Returns a note or None."""
    if any(workdir.glob("input*.toml")):
        return None
    blocks = re.findall(r"```toml\s*\n(.*?)```", stdout, re.S)
    if not blocks:
        return None
    if checker.intent_mode(spec) == "multi_step":
        steps = spec["steps"]
        if len(blocks) < len(steps):
            return None
        for n, (step, block) in enumerate(zip(steps, blocks[-len(steps):]), 1):
            (workdir / step.get("candidate", f"input-{n}.toml")).write_text(block, encoding="utf-8")
        return f"last {len(steps)} stdout blocks"
    (workdir / "input.toml").write_text(blocks[-1], encoding="utf-8")
    return "stdout block"


def run_agent(template, prompt, workdir, timeout):
    prompt_file = workdir / "prompt.txt"
    output = workdir / "input.toml"
    subst = {"{prompt}": prompt, "{prompt_file}": str(prompt_file), "{workdir}": str(workdir), "{output}": str(output)}
    argv = []
    for tok in shlex.split(template):
        for key, val in subst.items():
            tok = tok.replace(key, val)
        argv.append(tok)
    start = time.time()
    try:
        proc = subprocess.run(argv, cwd=workdir, capture_output=True, text=True, timeout=timeout)
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code, out, err = "timeout", exc.stdout or "", exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
    except OSError as exc:
        code, out, err = "not-started", "", str(exc)
    return {"exit": code, "stdout": out, "stderr": err, "seconds": round(time.time() - start, 1)}


def evaluate(args):
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    guide = guide_text(args.guide)
    ginfo = guide_info(args.guide)
    schema = json.loads(checker.SCHEMA_PATH.read_text(encoding="utf-8"))
    rows = []
    for intent in list_intents(args.intent):
        spec = checker.load_toml(intent / "spec.toml")
        workdir = out_dir / intent.name
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True)
        for extra in checker.attached_files(intent):
            shutil.copyfile(extra, workdir / extra.name)
        prompt = build_prompt(intent, guide, workdir)
        (workdir / "prompt.txt").write_text(prompt, encoding="utf-8")
        prompt_bytes = len(prompt.encode("utf-8"))
        run = {"exit": None, "seconds": 0.0}
        answer = None
        if args.dry_run:
            answer = checker.stage_reference(intent, workdir)
            run["exit"] = "dry-run"
        else:
            run = run_agent(args.agent_cmd, prompt, workdir, args.timeout)
            answer = run.pop("stdout")
            (workdir / "answer.txt").write_text(answer, encoding="utf-8")
            (workdir / "stderr.txt").write_text(run.pop("stderr"), encoding="utf-8")
            note = collect_stdout_toml(intent, spec, workdir, answer)
            if note:
                run["toml_source"] = note
        verdict = checker.check_intent(intent, workdir, answer, args.baandi, args.pseudo_dir, schema).to_json()
        (workdir / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
        gate = {key: gate_status(verdict["checks"], key) for key in FORMAL_CHECKS}
        physics = [c for c in verdict["checks"] if c["hard"] and base_check(c["check"]) not in FORMAL_CHECKS]
        soft = verdict.get("answer_checks", [])
        rows.append({
            "intent": intent.name,
            "task_class": spec.get("task_class"),
            "language": spec.get("language"),
            "mode": checker.intent_mode(spec),
            "agent": run,
            "prompt_bytes": prompt_bytes,
            "prompt_tokens_est": round(prompt_bytes / 4),
            "agent_wall_seconds": run.get("seconds", 0.0),
            "parse": gate["parse"],
            "schema": gate["schema"],
            "baandi_validate": gate["baandi_validate"],
            "equivalent": bool(physics) and all(c["ok"] for c in physics),
            "pass": verdict["pass"],
            "failed": verdict["failed"],
            "assumptions_stated": sum(1 for a in soft if a.get("status") == "stated"),
            "assumptions_total": len(soft),
        })
        mark = "PASS" if verdict["pass"] else "FAIL"
        print(f"{mark} {intent.name}" + ("" if verdict["pass"] else f"  <- {verdict['failed'][:2]}"))
    summary = summarize(rows)
    report = {
        "schema": "baandi-agent-eval-1",
        "mode": "dry-run" if args.dry_run else "agent",
        "agent_cmd": None if args.dry_run else args.agent_cmd,
        "guide": args.guide,
        "guide_context": ginfo,
        "baandi": args.baandi,
        "toml_parser": checker.TOML_PARSER,
        "schema_validator": checker.SCHEMA_VALIDATOR,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "intents": rows,
    }
    (out_dir / "scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"score {summary['pass']}/{summary['total']} (schema {summary['schema']}, equivalent {summary['equivalent']}"
          + (f", validate {summary['baandi_validate']}" if args.baandi else "") + f") -> {out_dir / 'scores.json'}")
    return report


def summarize(rows):
    def count(key, subset):
        return sum(1 for r in subset if r[key])

    s = {"total": len(rows), "pass": count("pass", rows), "schema": count("schema", rows),
         "equivalent": count("equivalent", rows), "baandi_validate": sum(1 for r in rows if r["baandi_validate"]),
         "assumptions_stated": sum(r["assumptions_stated"] for r in rows),
         "assumptions_total": sum(r["assumptions_total"] for r in rows),
         "prompt_bytes_total": sum(r["prompt_bytes"] for r in rows),
         "prompt_tokens_est_total": sum(r["prompt_tokens_est"] for r in rows),
         "agent_wall_seconds_total": round(sum(float(r["agent_wall_seconds"] or 0.0) for r in rows), 1)}
    if rows:
        s["prompt_bytes_mean"] = round(s["prompt_bytes_total"] / len(rows))
        s["agent_wall_seconds_mean"] = round(s["agent_wall_seconds_total"] / len(rows), 1)
    s["pass_rate"] = round(s["pass"] / s["total"], 4) if rows else 0.0
    for key in ("task_class", "language", "mode"):
        groups = {}
        for r in rows:
            g = groups.setdefault(r[key], {"total": 0, "pass": 0})
            g["total"] += 1
            g["pass"] += int(r["pass"])
        s[f"by_{key}"] = groups
    return s


def _guide_arg(value):
    if value in ("none", "docs"):
        return value
    if value.startswith("file:"):
        path = Path(value[5:])
        if not (path.is_file() or (not path.is_absolute() and (REPO / path).is_file())):
            raise argparse.ArgumentTypeError(f"guide file {value[5:]!r} not found")
        return value
    raise argparse.ArgumentTypeError("use none, docs or file:PATH")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--agent-cmd", help="agent command template, e.g. 'claude -p {prompt}'")
    ap.add_argument("--dry-run", action="store_true", help="use reference.toml as the answer (pipeline test)")
    ap.add_argument("--guide", default="none", type=_guide_arg,
                    help="context given to the agent: none; docs = README.md + docs/cli.md + docs/reference/input-keys.md; "
                         "file:PATH = the contents of PATH (e.g. an agent guide)")
    ap.add_argument("--intent", action="append", default=[], help="run only this intent (name or number prefix; repeatable)")
    ap.add_argument("--baandi", help="baandi binary: also run `baandi validate --json` on every answer")
    ap.add_argument("--pseudo-dir", action="append", default=[], help="directory with the UPF files named in the inputs (repeatable)")
    ap.add_argument("--out", default=str(REPO / "target" / "agent-eval" / "run"), help="output directory (scores.json and per-intent work dirs)")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per agent call")
    ap.add_argument("--print-prompt", metavar="INTENT", help="print the prompt of one intent and exit")
    args = ap.parse_args(argv)
    if args.print_prompt:
        intent = list_intents([args.print_prompt])
        if not intent:
            ap.error(f"unknown intent {args.print_prompt}")
        print(build_prompt(intent[0], guide_text(args.guide), "<workdir>"))
        return 0
    if not args.dry_run and not args.agent_cmd:
        ap.error("give --agent-cmd TEMPLATE or --dry-run")
    report = evaluate(args)
    if args.dry_run:
        return 0 if report["summary"]["pass"] == report["summary"]["total"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
