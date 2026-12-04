"""scensim issue 36 (doc-141): the loose-rock fixtures are judged over N runs, each from a start
k * OFFSET_STEP further back, not on one run. The user's ruling (2026-12-04): `moves` is
measured (k/n reported, no pass or fail) until the Isaac runs show its spread; not_lost,
no_faster_than_the_car and no_rigid_limit hold in every run; fewer than MIN_STARTED started
runs refuse the fixture. A case without `#k` is judged as before. Each run is a process of
its own (133). No Isaac."""
import csv
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world.course import c6b_runs as c6b  # noqa: E402
from scensim_isaac_world.course import fixture_drive as fd  # noqa: E402
from scensim_isaac_world.course import rock_check as rc  # noqa: E402

PX = 0.2  # the wheels' travel; a jounce within RIGID of it is a rigid-limit step


def rows(case, moved, jounce=0.05, rock_speed=1.0, car=11.11):
    """Two PhysX steps of a loose case: the rock first seen at (0, 0), last at (moved, 0)."""
    out = []
    for x in (0.0, moved):
        r = {"case": case, "load0": "3000", "rock_x": str(x), "rock_y": "0", "rock_z": "0.1",
             "rock_speed": str(rock_speed), "speed": str(car), "rocks_loaded": "1",
             "rock_prims": "1", "rocks_awake": "1"}
        r.update({f"jounce{i}": str(jounce) for i in range(4)})
        out.append(r)
    return out


def info(case, start_s, started=True):
    name = case.split("@")[0]
    return {"case": case, "fixture": name, "start_ok": started, "start_s": start_s,
            "start_speed": 11.11 if started else 9.0}


def group(moved, refused=(), rigid=(), name="loose_15"):
    """N runs of one fixture: run k moves the rock moved[k] m from a start 0.07 m further back."""
    meta = {"query": "raycast", "physics_hz": 60, "px_travel": PX, "cases": []}
    by = {}
    for k, m in enumerate(moved):
        case = f"{name}@11.11#{k}"
        meta["cases"].append(info(case, 200.0 - 30.0 - k * fd.OFFSET_STEP, k not in refused))
        if k not in refused:
            by[case] = rows(case, m, jounce=PX if k in rigid else 0.05)
    return meta, by


MOVED = [1.67, 0.066, 0.02, 0.3, 0.01, 0.5, 0.08, 0.03, 0.9, 0.12]  # 7 of 10 at least 5 cm


class Runs(unittest.TestCase):
    """133 (2026-12-04): the runs must be independent. RockStream writes a moved rock's pose
    back to the data, and issue 122 saw a case's outcome change with the runs before it, so
    every loose run is a fixture_drive process of its own: a clean world, the rock in place."""

    def test_each_loose_run_is_a_process_of_its_own_on_the_start_step(self):
        self.assertEqual((c6b.REPEATS, fd.OFFSET_STEP), (10, 0.07))
        plan = c6b.plan()
        self.assertEqual(plan[0], ("fixed", "embedded_15@11.11,boulder_35@2.78"))
        loose = plan[1:]
        self.assertEqual(loose, [(f"{n}-{k}", f"{n}@11.11#{k}")
                                 for n in ("loose_15", "loose_8") for k in range(10)])
        self.assertTrue(all("," not in cases for _, cases in loose))

    def test_a_run_is_fixture_drive_on_c6b_with_its_cases_and_dir(self):
        argv = c6b.command("/m", "/o", "sweep", ("loose_8-3", "loose_8@11.11#3"), ["--hz", "120"])
        self.assertEqual(argv[1:3], ["-m", "scensim_isaac_world.course.fixture_drive"])
        self.assertEqual(argv[3:], ["--map", "/m", "--out", os.path.join("/o", "loose_8-3"),
                                    "--query", "sweep", "--fixtures", "c6b",
                                    "--cases", "loose_8@11.11#3", "--hz", "120"])


def write_run(d, cases, by, hz=60, query="raycast"):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "cases.json"), "w") as f:
        json.dump({"query": query, "physics_hz": hz, "px_travel": PX, "aib": "a1",
                   "cases": cases}, f)
    rs = [r for c in cases for r in by.get(c["case"], [])]
    with open(os.path.join(d, "fixture.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


class ReadMany(unittest.TestCase):
    def test_the_run_dirs_are_judged_as_one(self):
        meta, by = group(MOVED)
        with tempfile.TemporaryDirectory() as t:
            dirs = []
            for c in meta["cases"]:
                dirs.append(os.path.join(t, c["case"].replace("@", "_")))
                write_run(dirs[-1], [c], by)
            out = rc.judge(*rc.read_many(dirs))
        f, = out["fixtures"]
        self.assertEqual((f["moves"], f["verdict"]), ("7/10", "measured"))

    def test_runs_that_disagree_or_repeat_a_case_are_refused(self):
        meta, by = group(MOVED[:2])
        a, b = meta["cases"]
        with tempfile.TemporaryDirectory() as t:
            write_run(os.path.join(t, "a"), [a], by)
            write_run(os.path.join(t, "b"), [b], by, hz=120)
            write_run(os.path.join(t, "c"), [a], by)
            with self.assertRaisesRegex(SystemExit, "physics_hz"):
                rc.read_many([os.path.join(t, "a"), os.path.join(t, "b")])
            with self.assertRaisesRegex(SystemExit, "loose_15@11.11#0.*twice"):
                rc.read_many([os.path.join(t, "a"), os.path.join(t, "c")])


class Share(unittest.TestCase):
    def fixture(self, out, name="loose_15"):
        got = [f for f in out["fixtures"] if f["fixture"] == name]
        self.assertEqual(len(got), 1)
        return got[0]

    def test_moves_is_measured_with_its_share_and_spread(self):
        out = rc.judge(*group(MOVED))
        f = self.fixture(out)
        self.assertEqual(f["verdict"], "measured")
        self.assertEqual((f["runs"], f["started"], f["moves"]), (10, 10, "7/10"))
        self.assertAlmostEqual(f["moves_share"], 0.7)
        self.assertEqual(f["moved_m"], [round(m, 3) for m in MOVED])           # by k
        self.assertEqual(f["start_s"], [round(170.0 - k * 0.07, 3) for k in range(10)])
        self.assertEqual((f["moved_min"], f["moved_median"], f["moved_max"]), (0.01, 0.1, 1.67))
        self.assertEqual(f["items_every_run"], {"not_lost": True, "no_faster_than_the_car": True,
                                                "no_rigid_limit": True})
        self.assertEqual(out["verdict"], "measured")

    def test_no_share_passes_or_fails_the_fixture(self):
        for moved in ([0.01] * 10, [1.0] * 10):
            with self.subTest(moved=moved[0]):
                self.assertEqual(self.fixture(rc.judge(*group(moved)))["verdict"], "measured")

    def test_one_run_at_the_rigid_limit_fails_the_fixture(self):
        out = rc.judge(*group(MOVED, rigid={4}))
        f = self.fixture(out)
        self.assertEqual(f["verdict"], "failed")
        self.assertFalse(f["items_every_run"]["no_rigid_limit"])
        self.assertEqual(out["verdict"], "failed")

    def test_a_refused_run_leaves_the_denominator(self):
        f = self.fixture(rc.judge(*group(MOVED, refused={1, 2})))
        self.assertEqual(f["verdict"], "measured")
        self.assertEqual((f["started"], f["moves"]), (8, "6/8"))
        self.assertEqual(len(f["moved_m"]), 8)

    def test_fewer_than_eight_started_refuses_the_fixture(self):
        self.assertEqual(rc.MIN_STARTED, 8)
        out = rc.judge(*group(MOVED, refused={1, 2, 3}))
        f = self.fixture(out)
        self.assertEqual((f["verdict"], f["started"]), ("refused", 7))
        self.assertEqual(out["verdict"], "failed")

    def test_two_fixtures_are_two_verdicts(self):
        m1, b1 = group(MOVED)
        m2, b2 = group([0.01] * 10, name="loose_8")
        m1["cases"] += m2["cases"]
        b1.update(b2)
        out = rc.judge(m1, b1)
        self.assertEqual(self.fixture(out, "loose_8")["moves"], "0/10")
        self.assertEqual(self.fixture(out, "loose_15")["moves"], "7/10")

    def test_a_case_without_k_is_judged_on_its_one_run_as_before(self):
        meta = {"query": "raycast", "physics_hz": 60, "px_travel": PX,
                "cases": [info("loose_15@11.11", 170.0)]}
        for moved, want in ((0.3, "passed"), (0.02, "failed")):
            with self.subTest(moved=moved):
                out = rc.judge(meta, {"loose_15@11.11": rows("loose_15@11.11", moved)})
                self.assertEqual(out["cases"][0]["verdict"], want)
                self.assertEqual(out["fixtures"], [])
                self.assertEqual(out["verdict"], want)


if __name__ == "__main__":
    unittest.main()
