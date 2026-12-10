"""Rewrites, in place, the two-factor descriptions of the bootstrap ("two-way", "pilots x days") in the texts of the frozen JSONs of the three-factor freeze.

The numbers of these files are those of the three-factor run (their `params.factors` says so); only some texts were written before the writers called `freeze.stamp`,
which now rewrites them (`freeze.relabel`). Re-running the heavy writers only for a text would change their `git_sha` for nothing, so this tool applies the same rewrite to the files
that stay as they are. Only strings change: the tool checks that every number and every key is identical, and that the file reads back byte for byte before the rewrite.

    XC_FREEZE=1 common/memguard.sh 1 uv run python -m analyses.motion.paper.relabel_freeze [file ...]     # default: every JSON of out/freeze with a stale text
"""

import json
import sys
from pathlib import Path

from analyses.motion import freeze as fz

FREEZE_DIR = fz.PAPER_OUT / "freeze"
SCHEME_FILES = {"deciding_takeoff_cluster.json", "deciding_takeoff_rate.json", "bootstrap_audit.json"}  # compare two-factor schemes on purpose


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


def same_but_strings(a, b):
    """True if a and b have the same keys, lengths and non-string leaves (strings may differ)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same_but_strings(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same_but_strings(x, y) for x, y in zip(a, b))
    if isinstance(a, str):
        return isinstance(b, str)
    return a == b or (a != a and b != b)  # NaN


def dumps(obj, indent):
    return json.dumps(obj, indent=indent)


def stale(obj):
    return [s for s in strings(obj) if fz.STALE.search(s)]


def relabel_file(path, write=True):
    """Number of strings changed in the JSON `path` (0: nothing to do). Raises if the file does not read back byte for byte or if anything but strings would change."""
    path = Path(path)
    text = path.read_text()
    obj = json.loads(text)
    indent = 1 if text[:3] == "{\n " else None
    if dumps(obj, indent) != text:
        raise RuntimeError(f"{path.name}: does not read back byte for byte (indent {indent})")
    new = fz.relabel(obj)
    changed = sum(a != b for a, b in zip(strings(obj), strings(new)))
    if not changed:
        return 0
    assert same_but_strings(obj, new), path.name
    if write:
        path.write_text(dumps(new, indent))
    return changed


def main(argv):
    assert fz.FREEZE and "site" in fz.FACTORS, "run with XC_FREEZE=1 (three-factor freeze)"
    files = [Path(a) for a in argv] or sorted(FREEZE_DIR.glob("**/*.json"))
    for f in files:
        if f.name in SCHEME_FILES:
            continue
        try:
            n = relabel_file(f)
        except RuntimeError as e:
            print("SKIP", e)
            continue
        if n:
            print(f"{f.name}: {n} strings rewritten")


if __name__ == "__main__":
    main(sys.argv[1:])
