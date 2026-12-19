"""scensim issue 148, the Isaac half: between requests the world server spins the ego's node
(aib's EgoRos.spin_idle), so a `ros2 param set ... gnss_noise_seed` sent between runs is taken
before the next ego is built; until now the node spun only while frames stepped. Pure: the
world and its node are stand-ins."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from scensim_isaac_world.world_server import between_requests  # noqa: E402


class _Ego:
    def __init__(self):
        self.spins = 0

    def spin_idle(self):
        self.spins += 1


class Issue148(unittest.TestCase):
    def test_the_check_spins_the_ego_node_and_keeps_serving_while_the_app_runs(self):
        ego = _Ego()
        check = between_requests(NS(ego_ros=ego), lambda: True)
        self.assertFalse(check())
        self.assertFalse(check())
        self.assertEqual(ego.spins, 2)

    def test_a_closing_app_stops_without_spinning(self):
        ego = _Ego()
        self.assertTrue(between_requests(NS(ego_ros=ego), lambda: False)())
        self.assertEqual(ego.spins, 0)

    def test_a_world_without_an_ego_only_checks_the_app(self):
        self.assertFalse(between_requests(NS(ego_ros=None), lambda: True)())
        self.assertFalse(between_requests(NS(), lambda: True)())

    def test_main_serves_with_it(self):
        src = (HERE.parents[1] / "scensim_isaac_world" / "world_server.py").read_text()
        calls = [n for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "run"]
        self.assertEqual(len(calls), 1)
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertIn("should_stop", kw)
        self.assertEqual(getattr(kw["should_stop"].func, "id", None), "between_requests")


if __name__ == "__main__":
    unittest.main()
