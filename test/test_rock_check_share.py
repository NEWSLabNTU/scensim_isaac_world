"""scensim issue 36 (doc-141): the loose-rock fixtures are judged over N runs, each from a start
k * OFFSET_STEP further back, not on one run. The user's ruling (2026-12-04): `moves` is
measured (k/n reported, no pass or fail) until the Isaac runs show its spread; not_lost,
no_faster_than_the_car and no_rigid_limit hold in every run; fewer than MIN_STARTED started
runs refuse the fixture. A case without `#k` is judged as before. No Isaac."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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


class Cases(unittest.TestCase):
    def test_c6b_runs_each_loose_fixture_ten_times_on_the_start_step(self):
        self.assertEqual(fd.REPEATS, 10)
        self.assertEqual(fd.OFFSET_STEP, 0.07)
        for name in ("loose_15", "loose_8"):
            self.assertEqual([c for c in fd.CASES_C6B if c.startswith(name + "@")],
                             [f"{name}@11.11#{k}" for k in range(10)])
        self.assertIn("embedded_15@11.11", fd.CASES_C6B)    # single run: it repeats to the digit
        self.assertIn("boulder_35@2.78", fd.CASES_C6B)
        self.assertEqual(len(fd.CASES_C6B), 22)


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
