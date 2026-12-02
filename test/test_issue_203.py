"""Issue 203: a wheel that rolls over a rock leaves no contact record.

A tyre meets the world through the vehicle's suspension query, not a contact report, so a wheel
on a rock reached nothing a judge reads. `contacts.WheelRocks` reads each wheel's ground shape
(aib's `Vehicle.contacts[i].shape`, PhysX's VEHICLE_WHEEL_STATE_GROUND_SHAPE) every substep and
keeps each stretch in which a wheel stands on a rock (a collider under /World/RoadRocks): the
wheel, the rock, its first and last simulation time, its substeps, its largest load, and the
impulse the rock carried (the load times the substep, summed). Expectations are 241's plan
(W1 to W4) and the arithmetic of the stubs. No Isaac: stub contacts."""
import math
import os
import sys
import unittest
from collections import namedtuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world import contacts  # noqa: E402

C = namedtuple("C", "on_ground shape load")
ROCK = "/World/RoadRocks/s_6_0_1573"
ROCK2 = "/World/RoadRocks/s_6_0_1580"
ROAD = "/World/RoadCollision/tile_3_4"
OFF = C(False, "", 0.0)
DT = 1.0 / 120.0


def on(shape, load=4000.0):
    return C(True, shape, load)


def ground(*wheels):
    """Four wheels: those given, the rest on the road."""
    return list(wheels) + [on(ROAD)] * (4 - len(wheels))


class Stretches(unittest.TestCase):
    def run_substeps(self, frames, handle=7, t0=10.0):
        t = contacts.WheelRocks()
        for k, wheels in enumerate(frames):
            t.substep(handle, t0 + k * DT, DT, wheels)
        return t.close()

    def test_w1_one_wheel_on_one_rock(self):
        frames = ([ground()] * 3 + [ground(on(ROCK, 3000.0)), ground(on(ROCK, 5200.0)),
                                    ground(on(ROCK, 4100.0))] + [ground()] * 2)
        (s,) = self.run_substeps(frames)
        self.assertEqual((s["handle"], s["wheel"], s["rock"]), (7, 0, ROCK))
        self.assertAlmostEqual(s["first_sim_time"], 10.0 + 3 * DT)
        self.assertAlmostEqual(s["last_sim_time"], 10.0 + 5 * DT)
        self.assertEqual(s["substeps"], 3)
        self.assertEqual(s["max_load_n"], 5200.0)
        self.assertTrue(math.isclose(s["impulse"], (3000.0 + 5200.0 + 4100.0) * DT))

    def test_w2_the_road_and_its_tiles_give_none(self):
        frames = [ground(on(ROAD)), ground(on("/World/Road/base")),
                  ground(on("/World/RoadRocksNot/x"))]   # a sibling name, not under the root
        self.assertEqual(self.run_substeps(frames), [])

    def test_w3_a_wheel_off_the_ground_gives_none(self):
        # off the ground: no shape, even if the last hit was a rock
        frames = [ground(C(False, ROCK, 0.0))] * 4 + [ground(OFF)]
        self.assertEqual(self.run_substeps(frames), [])

    def test_w4_two_wheels_one_rock_and_one_wheel_two_rocks(self):
        frames = [[on(ROCK), on(ROCK), on(ROAD), on(ROAD)],
                  [on(ROAD), on(ROAD), on(ROCK), on(ROAD)],
                  [on(ROAD), on(ROAD), on(ROCK2), on(ROAD)]]
        got = sorted((s["wheel"], s["rock"]) for s in self.run_substeps(frames))
        self.assertEqual(got, [(0, ROCK), (1, ROCK), (2, ROCK), (2, ROCK2)])

    def test_back_on_the_same_rock_after_leaving_it_is_a_second_stretch(self):
        frames = [ground(on(ROCK)), ground(), ground(on(ROCK))]
        self.assertEqual(len(self.run_substeps(frames)), 2)

    def test_two_egos_are_kept_apart(self):
        t = contacts.WheelRocks()
        t.substep(1, 0.0, DT, ground(on(ROCK)))
        t.substep(2, 0.0, DT, ground(on(ROCK)))
        self.assertEqual(sorted(s["handle"] for s in t.close()), [1, 2])

    def test_close_ends_an_open_stretch_and_empties_the_tracker(self):
        t = contacts.WheelRocks()
        t.substep(7, 0.0, DT, ground(on(ROCK)))
        self.assertEqual(len(t.close()), 1)
        self.assertEqual(t.close(), [])



class AsContacts(unittest.TestCase):
    """Route A (the user's policy (b), 2026-12-03): each stretch reaches the bridge as an
    ordinary environment contact, other 0, the rock's path, other_type wheel_on_rock:<wheel>,
    and the stretch's impulse, so physical_verdict's static floor judges it."""

    def test_each_stretch_is_an_environment_contact_naming_its_wheel(self):
        t = contacts.WheelRocks()
        t.substep(7, 0.0, DT, [on(ROAD), on(ROAD), on(ROCK, 3000.0), on(ROAD)])
        t.substep(7, DT, DT, [on(ROAD), on(ROAD), on(ROCK, 4200.0), on(ROAD)])
        (c,) = contacts.as_contacts(t.close())
        self.assertEqual(c[:3] + c[4:], (7, 0, ROCK, "wheel_on_rock:2"))
        self.assertTrue(math.isclose(c[3], (3000.0 + 4200.0) * DT))

    def test_one_substep_at_a_cars_wheel_load_is_over_the_static_floor(self):
        # a quarter of a 1.8 t car, 4400 N, for one 1/120 s substep: 36.7 N*s against 10
        t = contacts.WheelRocks()
        t.substep(7, 0.0, DT, ground(on(ROCK, 4400.0)))
        (c,) = contacts.as_contacts(t.close())
        self.assertGreater(c[3], 10.0)

if __name__ == "__main__":
    unittest.main()
