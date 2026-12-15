"""The recorder's per-wheel friction (scensim #265, the town01_wet agreement): each wheel's row
in state.jsonl carries the friction the layer decided for it (`friction_layer`, the surface
rule's value before the load share), the load share it was scaled by (`load_scale`: the
anti-roll bars' or, with road detail, the road's) and the friction the wheel was given
(`friction_applied`, read back from the car's own table). `mu` stays the surface's mu relative
to dry, as before. No Isaac: a recorder without its cameras, a vehicle and a layer stand-in."""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world import recorder  # noqa: E402

PATH = "/World/ego"


def stand_in(values, layer_mu, scale, road=None):
    n = len(values)
    vehicle = SimpleNamespace(
        path=PATH, wheel_paths=[f"{PATH}/w{i}" for i in range(n)],
        wheel_friction=SimpleNamespace(values=list(values)),
        wheel_states=None, contacts=None, torques=None,
        ecu=SimpleNamespace(debug={}))
    state = SimpleNamespace(quat=(1.0, 0.0, 0.0, 0.0), position=(1.0, 2.0, 0.3),
                            velocity=(5.0, 0.0, 0.0), acceleration=(0.0, 0.0, 0.0),
                            tire_angle=0.0)
    ego = SimpleNamespace(state=state, vehicle=vehicle)
    bars = SimpleNamespace(scale=lambda path, i: scale[i])
    surface = SimpleNamespace(
        wheels={}, soil_out={}, side_force={}, road=road, bars=bars,
        mu={(PATH, i): m for i, m in enumerate(layer_mu) if m is not None})
    rec = recorder.Recorder.__new__(recorder.Recorder)
    rec.ego, rec.ecu_in = ego, None
    return rec, surface


class WheelFrictionRowTest(unittest.TestCase):
    def test_each_wheel_carries_layer_scale_and_applied(self):
        layer = [0.81, 0.81, 0.79, 0.80]
        scale = [1.0, 0.94, 1.0, 1.06]
        applied = [m * s for m, s in zip(layer, scale)]
        rec, surface = stand_in(applied, layer, scale)
        row = rec._state(7, 1.25, surface, None)
        self.assertEqual(len(row["wheels"]), 4)
        for i, w in enumerate(row["wheels"]):
            self.assertAlmostEqual(w["friction_layer"], layer[i], places=5)
            self.assertAlmostEqual(w["load_scale"], scale[i], places=5)
            self.assertAlmostEqual(w["friction_applied"], applied[i], places=5)

    def test_road_detail_gives_the_road_share(self):
        road = SimpleNamespace(scale=lambda path, i: 0.5)
        rec, surface = stand_in([0.4] * 4, [0.8] * 4, [9.0] * 4, road=road)
        row = rec._state(0, 0.0, surface, None)
        self.assertTrue(all(w["load_scale"] == 0.5 for w in row["wheels"]))

    def test_a_wheel_the_layer_has_not_decided_has_no_layer_value(self):
        rec, surface = stand_in([0.9] * 4, [0.9, None, 0.9, 0.9], [1.0] * 4)
        row = rec._state(0, 0.0, surface, None)
        self.assertNotIn("friction_layer", row["wheels"][1])
        self.assertIn("friction_applied", row["wheels"][1])

    def test_no_layer_still_records_the_applied_friction(self):
        rec, _ = stand_in([0.9] * 4, [0.9] * 4, [1.0] * 4)
        row = rec._state(0, 0.0, None, None)
        for w in row["wheels"]:
            self.assertAlmostEqual(w["friction_applied"], 0.9, places=5)
            self.assertNotIn("load_scale", w)


if __name__ == "__main__":
    unittest.main()
