"""scensim issue 141: embedded_15's rock lies on the front-left wheel's line.

fixture_c6b.yaml placed it 0.80 m left of the lane's middle, the "left wheels' track", but aib's
Model 3 rig has a half tread of 0.8335 m, so the wheel passed 3.35 cm outboard of the rock's
centre (#141 v2: 4.5 cm with the car's own 1.1 cm, measured). The rock goes on the wheel's line:
the lane's middle plus the rig's half tread. Pure data, no Isaac.
"""
import sys
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
COURSE = HERE / "scensim_isaac_world/courses/fixture_c6b.yaml"
RIG = HERE / "deps/autoware_isaac_bridge/src/aib/config/tesla_model3.rig.yaml"
sys.path.insert(0, str(HERE))

HALF_TREAD = 1.667 / 2  # tesla_model3.rig.yaml's wheel_tread, the rig fixture_drive drives
TOL = 0.001  # m


def course():
    with open(COURSE) as f:
        return yaml.safe_load(f)


def rock_v(c, s):
    rows = [r for r in c["fixture"]["features"]["rocks"]["at"] if r[0] == s]
    assert len(rows) == 1, rows
    return rows[0][1]


def lane_middle(c):
    """The left lane's middle, v from the road's centreline (2 lanes: half a lane width)."""
    road = c["road"]
    assert road["lanes"] == 2, road
    return road["lane_width"] / 2


class EmbeddedOnTheWheelLine(unittest.TestCase):
    def test_embedded_15_on_the_front_left_wheels_line(self):
        c = course()
        self.assertAlmostEqual(rock_v(c, 100.0) - lane_middle(c), HALF_TREAD, delta=TOL)

    @unittest.skipUnless(RIG.is_file(), "deps/autoware_isaac_bridge not initialised")
    def test_the_half_tread_is_the_rigs(self):
        with open(RIG) as f:
            rig = yaml.safe_load(f)
        tread = rig["vehicle"]["wheel_tread"] if "vehicle" in rig else rig["wheel_tread"]
        self.assertAlmostEqual(tread / 2, HALF_TREAD, delta=TOL)


if __name__ == "__main__":
    unittest.main()
