"""086 C6b over independent runs (scensim #36): embedded_15 and boulder_35 in one
`fixture_drive --fixtures c6b` process (they repeat to the digit), and each loose fixture
REPEATS times, run k from a start k * OFFSET_STEP further back, every run a process of its own.

The runs must be independent: RockStream writes a moved rock's pose back into the road's rock
data, and issue 122 saw a case's outcome change with the runs before it in the process
(loose_15 moved 1.67 m in the full set, 6.6 cm alone). A process of its own is a clean world with
the rock where the record puts it, so only the start differs (133, 2026-12-04).

Each run's directory is `<out>/<name>`; `<out>/runs.json` keeps each run's command, exit code and
wall time (the per-run cost of an Isaac start). Then `rock_check <out>/*/` judges them as one.
Run with Isaac's python, as `fixture_drive`; arguments it does not know go to every run:

    python -m scensim_isaac_world.course.c6b_runs --map <map dir> --out <dir>
        [--query raycast|sweep] [fixture_drive's other arguments]
"""
import argparse
import json
import os
import subprocess
import sys
import time

from scensim_isaac_world.course.fixture_drive import CASES_C6B

REPEATS = 10
LOOSE = ("loose_15", "loose_8")


def plan(repeats=REPEATS):
    """[(run dir name, fixture_drive's --cases)]: the fixed rocks in one run, then each loose
    fixture's runs one by one."""
    speed = {c.split("@")[0]: c.split("@")[1] for c in CASES_C6B}
    fixed = ",".join(c for c in CASES_C6B if c.split("@")[0] not in LOOSE)
    return [("fixed", fixed)] + [(f"{n}-{k}", f"{n}@{speed[n]}#{k}")
                                 for n in LOOSE for k in range(repeats)]


def command(map_dir, out, query, run, extra):
    name, cases = run
    return [sys.executable, "-m", "scensim_isaac_world.course.fixture_drive",
            "--map", map_dir, "--out", os.path.join(out, name), "--query", query,
            "--fixtures", "c6b", "--cases", cases] + list(extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--query", choices=("raycast", "sweep"), default="raycast")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a, extra = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)
    log, rc = [], 0
    for run in plan(a.repeats):
        argv = command(a.map, a.out, a.query, run, extra)
        t0 = time.monotonic()
        code = subprocess.call(argv)
        log.append({"run": run[0], "cases": run[1], "argv": argv, "exit": code,
                    "wall_s": round(time.monotonic() - t0, 1)})
        with open(os.path.join(a.out, "runs.json"), "w") as f:
            json.dump(log, f, indent=1)
        print(json.dumps(log[-1]), flush=True)
        rc = rc or code
    return rc


if __name__ == "__main__":
    sys.exit(main())
