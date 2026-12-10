"""The flight manifest of the papers: the sorted flight ids of motion's population (departure.population(): relief80 flights with both departures), one per line,
and the sha256 of that file. Motion and groups stamp the hash into the params of every frozen JSON (freeze.stamp), so a test can check that they ran on the same flights.

    common/memguard.sh 2 uv run python -m analyses.motion.manifest           # writes paper/out/freeze/manifest_flights.txt and .sha256
    common/memguard.sh 1 uv run python -m analyses.motion.manifest --stamp paper/out/freeze/relief80dep_summary.json   # adds the hash to the params of an existing JSON
"""

import hashlib
import json
import sys
from pathlib import Path

MANIFEST = Path(__file__).parent / "paper" / "out" / "freeze" / "manifest_flights.txt"
SHA_FILE = MANIFEST.with_name(MANIFEST.name + ".sha256")
KEY = "flights_manifest_sha256"


def flight_ids():
    """Sorted list of the flight ids of motion's population (departure.population())."""
    from analyses.motion.paper import departure as dp
    return sorted(int(i) for i in dp.population())


def text_of(ids):
    return "".join(f"{i}\n" for i in ids)


def write():
    """Write the manifest and its hash; returns (sha256, number of flights)."""
    ids = flight_ids()
    text = text_of(ids)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    SHA_FILE.write_text(f"{sha}  {MANIFEST.name}\n")
    return sha, len(ids)


def sha256():
    """The hash written by `write` (None if there is no manifest yet)."""
    return SHA_FILE.read_text().split()[0] if SHA_FILE.exists() else None


def stamp_json(path):
    """Add the manifest hash to the params of an existing JSON (frozen before the stamp existed); numbers are not touched."""
    p = Path(path)
    d = json.loads(p.read_text())
    d.setdefault("params", {})[KEY] = sha256()
    p.write_text(json.dumps(d))


if __name__ == "__main__":
    if "--stamp" in sys.argv:
        for f in sys.argv[sys.argv.index("--stamp") + 1:]:
            stamp_json(f)
    else:
        print(write())
