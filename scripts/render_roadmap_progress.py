#!/usr/bin/env python3
"""Validate the per-milestone roadmap records and produce README graphics."""
import argparse
import collections
import json
import re
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
RECORDS = Path("docs/roadmap/progress")
CATEGORIES = ("dft", "response", "cli", "deployment", "multiscale", "mixed-basis", "validation")
STATES = ("done", "active", "planned", "retired")
COLORS = ("#16845b", "#c47d00", "#798697")
LOCALES = {
    "en": ("Roadmap progress", "Core DFT|Electronic response|CLI & user environment|Build & deployment|Multiscale|Mixed basis (PW+AO)|Validation & performance", "Merged|In progress|Planned"),
    "ko": ("로드맵 진행률", "DFT 기본|전자 응답|CLI와 사용자 환경|빌드와 배포|멀티스케일|혼합 기저 (PW+AO)|검증과 성능", "머지 완료|진행 중|예정"),
    "ja": ("ロードマップの進捗", "DFT 基盤|電子応答|CLI と利用環境|ビルドと配布|マルチスケール|混合基底 (PW+AO)|検証と性能", "マージ済み|進行中|予定"),
    "zh": ("路线图进度", "DFT 基础|电子响应|CLI 与使用环境|构建与部署|跨尺度|混合基组 (PW+AO)|验证与性能", "已合并|进行中|已规划"),
    "es": ("Progreso de la hoja de ruta", "DFT básico|Respuesta electrónica|CLI y entorno de usuario|Compilación y despliegue|Multiescala|Base mixta (PW+AO)|Validación y rendimiento", "Fusionado|En curso|Previsto"),
    "pt": ("Progresso do plano de trabalho", "DFT básico|Resposta eletrônica|CLI e ambiente de uso|Compilação e implantação|Multiescala|Base mista (PW+AO)|Validação e desempenho", "Mesclado|Em andamento|Planejado"),
}
KEY = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
EVIDENCE = re.compile(r"https://github\.com/chaeeundad/baandi/(?:pull/\d+|issues/\d+|blob/[a-z0-9]+/[\w./-]+)(?:#[\w.-]+)?")
FIELDS = {"id", "category", "label", "status", "evidence"}


def unique_fields(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field: {key}")
        obj[key] = val
    return obj


def load_records(directory):
    if not directory.is_dir():
        raise ValueError(f"missing milestone directory: {directory}")
    records = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.is_symlink() or path.suffix != ".json":
            raise ValueError(f"expected one JSON file per milestone: {path}")
        try:
            rec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
            if not isinstance(rec, dict) or set(rec) != FIELDS or any(
                not isinstance(v, str) or not v or any(ord(c) < 32 for c in v) for v in rec.values()
            ):
                raise ValueError("expected exactly id/category/label/status/evidence as nonempty strings")
            key, category = rec["id"], rec["category"]
            if not KEY.fullmatch(key) or key != path.stem:
                raise ValueError("id must equal the stable filename")
            if category not in CATEGORIES or not key.startswith(category + "-"):
                raise ValueError("invalid category or category prefix")
            if rec["status"] not in STATES:
                raise ValueError("unknown status")
            if not EVIDENCE.fullmatch(rec["evidence"]):
                raise ValueError("evidence must link to a BAANDI PR, issue or source file")
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        records.append(rec)
    if {r["category"] for r in records if r["status"] != "retired"} != set(CATEGORIES):
        raise ValueError("no active-scope milestones in one or more required categories")
    return records


def prevent_removal(base, records):
    output = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", base, "--", str(RECORDS)],
        cwd=ROOT, text=True,
    )
    missing = {Path(p).stem for p in output.splitlines()} - {r["id"] for r in records}
    if missing:
        raise ValueError(f"mark out-of-scope items retired instead of removing them: {', '.join(sorted(missing))}")


def counts(records):
    results = collections.Counter((r["category"], r["status"]) for r in records)
    return {k: tuple(results[k, state] for state in STATES[:3]) for k in CATEGORIES}


def svg(summary, locale):
    title, names, legend = LOCALES[locale]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="330" viewBox="0 0 840 330" role="img" aria-labelledby="title desc">',
           f'<title id="title">{escape(title)}</title>',
           f'<desc id="desc">{escape(legend.replace("|", ", "))}</desc>',
           '<rect x="0" y="0" width="840" height="330" rx="14" fill="#f4f7fa"/>',
           '<g font-family="system-ui, sans-serif" fill="#152637">',
           f'<text x="24" y="34" font-weight="700" font-size="22">{escape(title)}</text>']
    overall = tuple(sum(row[i] for row in summary.values()) for i in range(3))
    for i, (label, color, n) in enumerate(zip(legend.split("|"), COLORS, overall)):
        x = 24 + 186 * i
        out += [f'<rect x="{x}" y="49" width="11" height="11" fill="{color}" rx="2"/>',
                f'<text x="{x+17}" y="59" font-size="13">{escape(label)}: {n}</text>']
    for i, (key, label) in enumerate(zip(CATEGORIES, names.split("|"))):
        y = 84 + 32*i
        row = summary[key]
        total = sum(row)
        x = 258.0
        out.append(f'<text x="24" y="{y+13}" font-size="15">{escape(label)}</text>')
        for n, color in zip(row, COLORS):
            width = 436 * n / total
            if n:
                out.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="15" fill="{color}"/>')
            x += width
        pct = (200 * row[0] + total) // (2 * total)
        out.append(f'<text x="714" y="{y+13}" font-size="15" font-weight="600">{row[0]}/{total} · {pct}%</text>')
    out.extend(["</g>", "</svg>"])
    return "\n".join(out) + "\n"


def write_outputs(records, dest, revision):
    dest.mkdir(parents=True, exist_ok=True)
    summary = counts(records)
    for locale in LOCALES:
        (dest / f"progress-{locale}.svg").write_text(svg(summary, locale), encoding="utf-8")
    lines = ["# BAANDI roadmap snapshot", "",
             f"Source: [BAANDI main at {revision}](https://github.com/chaeeundad/baandi/tree/{revision}).",
             "", "Counts track named milestones, not engineering effort or release readiness. Completed means the declared slice is merged. Retired items do not count.",
             "", "| Area | Milestone | State | Evidence |", "|---|---|---|---|"]
    for rec in sorted(records, key=lambda r: (CATEGORIES.index(r["category"]), r["id"])):
        label = rec["label"].replace("|", "&#124;").replace("[", "&#91;").replace("]", "&#93;").replace("<", "&lt;")
        lines.append(f'| {rec["category"]} | {label} | {rec["status"]} | [Source]({rec["evidence"]}) |')
    (dest / "ROADMAP-SNAPSHOT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(" ".join(f"{k}:{s[0]}/{sum(s)}" for k, s in summary.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", help="Reject deletion of milestones already present in this revision.")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if not re.fullmatch(r"(?:main|[a-f0-9]{7,40})", args.revision):
        parser.error("revision must be a Git SHA or main")
    try:
        records = load_records(ROOT / RECORDS)
        if args.base:
            prevent_removal(args.base, records)
        write_outputs(records, args.output, args.revision)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Roadmap progress: {exc}\n")


if __name__ == "__main__":
    main()
