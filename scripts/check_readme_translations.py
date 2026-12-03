#!/usr/bin/env python3
"""Parity check between README.md and its full translations (AGENTS.md, "README languages").

Each README.<lang>.md must carry the same structure and data as README.md:
same number of headings and table rows, the same fenced code blocks, and the
same multisets of numeric tokens, link targets and inline code spans. The
translated copies of the generated blocks carry one dated note each
(a blockquote line inside the translated-status/translated-validation
markers); those note lines are ignored. Standard library only.

Usage: python3 -I scripts/check_readme_translations.py [ROOT] [LANG ...]
Exit status 0 when every translation matches, 1 otherwise.
"""
import os
import re
import sys
from collections import Counter

LANGS = ("ko", "ja", "zh", "es", "pt")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FENCE = re.compile(r"^```.*?^```[ \t]*$", re.S | re.M)
NUM = re.compile(r"[-+]?\d[\d.,]*(?:e[-+]?\d+)?")
LINK = re.compile(r"\]\(([^)\s]+)\)")
IMG_SRC = re.compile(r"<img [^>]*src=\"([^\"]+)\"")
ROADMAP_IMAGE = re.compile(
    r"https://raw\.githubusercontent\.com/chaeeundad/baandi/roadmap-progress/progress-(?:en|ko|ja|zh|es|pt)\.svg"
)
SPAN = re.compile(r"`[^`\n]+`")
GENERATOR_MARKERS = ("<!-- status:begin -->", "<!-- validation:begin -->")
TRANSLATED_MARKERS = ("<!-- translated-status:begin -->", "<!-- translated-status:end -->",
                      "<!-- translated-validation:begin -->", "<!-- translated-validation:end -->")


def strip_notes(text):
    """Drop the dated note lines (blockquotes inside translated blocks) and anchor lines."""
    out, inside = [], False
    for line in text.splitlines():
        s = line.strip()
        if s in TRANSLATED_MARKERS:
            inside = s.endswith(":begin -->")
            continue
        if inside and s.startswith(">"):
            continue
        if re.fullmatch(r'<a id="[^"]+"></a>', s):
            continue
        out.append(line)
    return "\n".join(out)


def profile(text):
    fences = FENCE.findall(text)
    prose = FENCE.sub("", text)
    lines = prose.splitlines()
    return {
        "headings": sum(1 for l in lines if re.match(r"#{1,6} ", l)),
        "table rows": sum(1 for l in lines if l.lstrip().startswith("|")),
        "code blocks": Counter(fences),
        "numbers": Counter(n.rstrip(".,") for n in NUM.findall(prose)),
        "link targets": Counter(
            ROADMAP_IMAGE.sub("https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress.svg", url)
            for url in LINK.findall(prose) + IMG_SRC.findall(prose)
        ),
        "inline code": Counter(SPAN.findall(prose)),
    }


def compare(en_text, tr_text):
    """Return a list of human-readable differences (empty when the texts match)."""
    problems = []
    for m in GENERATOR_MARKERS:
        if m in tr_text:
            problems.append(f"contains generator marker {m}; use the translated-* markers")
    for m in TRANSLATED_MARKERS:
        if m not in tr_text:
            problems.append(f"missing marker {m}")
    a, b = profile(en_text), profile(strip_notes(tr_text))
    for key in ("headings", "table rows"):
        if a[key] != b[key]:
            problems.append(f"{key}: English {a[key]}, translation {b[key]}")
    for key in ("code blocks", "numbers", "link targets", "inline code"):
        missing, extra = a[key] - b[key], b[key] - a[key]
        if key == "link targets":
            extra.pop("README.md", None)  # language switcher links
            for lang in LANGS:
                extra.pop(f"README.{lang}.md", None)
                missing.pop(f"README.{lang}.md", None)
        if missing or extra:
            problems.append(f"{key}: missing {dict(missing)}, extra {dict(extra)}")
    return problems


def main(argv):
    root = argv[1] if len(argv) > 1 and os.path.isdir(argv[1]) else ROOT
    langs = [a for a in argv[1:] if a in LANGS] or list(LANGS)
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        en = f.read()
    failed = False
    for lang in langs:
        path = os.path.join(root, f"README.{lang}.md")
        with open(path, encoding="utf-8") as f:
            problems = compare(en, f.read())
        print(f"README.{lang}.md: {'ok' if not problems else 'MISMATCH'}")
        for p in problems:
            print(f"  {p}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
