#!/usr/bin/env python3
"""Choose the PR test tier for the exact GitHub merge candidate.

Only known Markdown paths and the single audited phonon help line can enter
the light tiers. Unknown files, nonregular files, CI/toolchain changes and
numerical crates retain full regression. Never use PR labels or claimed
off-runner results to select a lighter tier.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

CLI_MAIN = "crates/dft-cli/src/main.rs"
# Keep this exception limited to the Clap Command::Phonon description.
PHONON_HELP = re.compile(rb"(?m)^    /// [A-Za-z0-9][A-Za-z0-9 .,;:()\[\]/+=-]{1,160}\n(?=    Phonon \{\n)")
DOC_PREFIXES = ("docs/agent-guide/", "docs/reference/", "docs/user/", "skills/baandi/")
DOC_FILES = {"README.md", "README.ko.md", "README.ja.md", "README.zh.md",
             "README.es.md", "README.pt.md", "docs/cli.md", "llms.txt"}
CLI_CRATES = {"dft-cli", "baandi-mcp", "baandi-py"}
REGULAR = {"000000", "100644"}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)


def docs_path(path):
    return path in DOC_FILES or (path.endswith(".md") and path.startswith(DOC_PREFIXES))


def only_phonon_help(old, new):
    before, nold = PHONON_HELP.subn(b"    /// PLACEHOLDER\n", old)
    after, nnew = PHONON_HELP.subn(b"    /// PLACEHOLDER\n", new)
    return nold == nnew == 1 and before == after and old != new


def classify(repo, base, head, tested):
    if not base or not head:
        return "full", False, "manual or non-PR run"
    # An outdated, conflicted, or otherwise unidentifiable tested commit
    # cannot claim the reduced gate.
    parents = git(repo, "rev-list", "--parents", "-n", "1", tested).decode().split()
    if len(parents) != 3 or parents[1:] != [base, head]:
        return "full", False, "tested merge parents do not match PR base and head"

    raw = git(repo, "diff", "--raw", "-z", "--no-renames", base, tested)
    parts = raw.split(b"\0")
    if len(parts) % 2 != 1 or parts[-1] != b"":
        raise ValueError("unexpected git diff format")
    tier = "docs"
    qm_changes = False
    for raw_meta, raw_path in zip(parts[:-1:2], parts[1::2]):
        oldmode, newmode, _old, _new, status = raw_meta.decode("ascii").removeprefix(":").split()
        path = raw_path.decode("utf-8")
        if {oldmode, newmode} - REGULAR or status not in {"A", "M", "D"}:
            return "full", False, "file type or diff status requires full validation"
        if docs_path(path):
            continue
        if path == CLI_MAIN and status == "M":
            if only_phonon_help(git(repo, "show", f"{base}:{path}"),
                                git(repo, "show", f"{tested}:{path}")):
                if tier == "docs":
                    tier = "help"
                continue
        fields = path.split("/")
        if len(fields) > 2 and fields[0] == "crates" and fields[1] in CLI_CRATES:
            tier = "affected"
            qm_changes |= fields[1] == "baandi-py"
        elif path.startswith("python/baandi/") and path.endswith(".py"):
            tier = "affected"
            qm_changes = True
        else:
            return "full", False, "numerical, CI, workspace or unclassified change"
    return tier, qm_changes, "classified exact PR merge tree"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="")
    p.add_argument("--head", default="")
    p.add_argument("--tested", default="HEAD")
    args = p.parse_args()
    try:
        tier, qm, reason = classify(Path(__file__).resolve().parents[1],
                                    args.base, args.head, args.tested)
    except (OSError, subprocess.CalledProcessError, UnicodeError, ValueError):
        tier, qm, reason = "full", True, "could not reliably classify the Git diff"
    print(f"Regression tier: {tier} ({reason})", file=sys.stderr)
    print(f"tier={tier}")
    print(f"qmmm={str(qm or tier == 'full').lower()}")


if __name__ == "__main__":
    main()
