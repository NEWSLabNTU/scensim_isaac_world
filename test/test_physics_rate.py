"""The default physics rate, one value everywhere: 60 Hz, three substeps of a 20 Hz frame
(scensim issue 196 tried 40 Hz and reverted it: vehicle_check's drive and brake steps failed).
Pure."""
import importlib.util
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps" / "autoware_isaac_bridge" / "src" / "aib"))

from scensim_isaac_world import world_server  # noqa: E402


def launch_args():
    spec = importlib.util.spec_from_file_location(
        "world_server_launch_rate", ROOT / "launch" / "world_server.launch.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError:   # ROS 2's launch not importable here: read the literal
        text = (ROOT / "launch" / "world_server.launch.py").read_text()
        return {"physics_hz": re.search(r'"physics_hz": "([^"]+)"', text).group(1)}
    return mod.ARGS


class PhysicsRateTest(unittest.TestCase):
    def test_the_server_defaults_to_60_hz(self):
        self.assertEqual(world_server.PHYSICS_HZ, 60.0)

    def test_it_is_aib_runners_step(self):
        from aib import runner
        self.assertAlmostEqual(world_server.PHYSICS_HZ, 1 / runner.PHYSICS_DT)

    def test_the_launches_name_the_same_default(self):
        want = f"{world_server.PHYSICS_HZ:g}"
        self.assertEqual(launch_args()["physics_hz"], want)
        xml = (ROOT / "launch" / "scensim_isaac_world.launch.xml").read_text()
        self.assertRegex(xml, r'<arg name="physics_hz" default="' + want + '"')
        self.assertIn(f"[physics_hz:={want}]", xml)


if __name__ == "__main__":
    unittest.main()
