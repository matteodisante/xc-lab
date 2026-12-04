#!/usr/bin/env python3
"""PreToolUse hook (Bash): python/uv runs of scripts must go through common/memguard.sh.

Blocks (exit 2) a command segment that runs a python script, `python -m <module>` or `uv run ...`
without memguard.sh in the same segment. Allowed without it: `python -c`, pytest, ruff,
`--version`, and uv subcommands other than `run`. Escape hatch: prefix the command with
MEMGUARD_OFF=1 (only for runs known to be light).
"""
import json
import re
import shlex
import sys

PYTHON = re.compile(r"(^|/)python[0-9.]*$")
WRAPPERS = {"nohup", "time", "/usr/bin/time", "-l", "-p", "-v", "env", "caffeinate", "-i"}
OK_TOKENS = {"-c", "pytest", "ruff", "--version", "-V", "mypy"}


def needs_guard(segment: str) -> bool:
    if "memguard.sh" in segment or "MEMGUARD_OFF=1" in segment:
        return False
    try:
        toks = shlex.split(segment)
    except ValueError:
        toks = segment.split()
    while toks and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]) or toks[0] in WRAPPERS):
        toks = toks[1:]
    if not toks:
        return False
    head, rest = toks[0], toks[1:]
    if PYTHON.search(head):
        return not (OK_TOKENS & set(rest))
    if head == "uv" and rest[:1] == ["run"]:
        return not (OK_TOKENS & set(rest))
    return False


def main() -> int:
    try:
        cmd = json.load(sys.stdin)["tool_input"]["command"]
    except Exception:
        return 0
    for seg in re.split(r"&&|\|\||;|\||\n", cmd):
        if needs_guard(seg.strip()):
            print(
                "Blocked: run python/uv scripts through "
                "/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh <GB> <cmd> "
                "(see 'CPU and RAM' in ~/.claude/CLAUDE.md for the GB). "
                "Prefix the command with MEMGUARD_OFF=1 only if the run is known to be light.",
                file=sys.stderr,
            )
            return 2
    return 0


sys.exit(main())
