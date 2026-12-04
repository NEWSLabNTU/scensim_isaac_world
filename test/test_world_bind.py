"""The Isaac world server's bind host, world.bind (scensim #86), as the CARLA world server's
(scensim issue 261, scensim_carla_world 9526534): one setting, the `world_bind` launch argument,
else WORLD_BIND, else 127.0.0.1. A non-loopback bind is warned about: the world protocol has no
authentication. Pure: no Isaac, no ROS."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deps" / "autoware_isaac_bridge" / "src" / "aib"))

from scensim_isaac_world import world_server  # noqa: E402


class BindHost(unittest.TestCase):
    def test_the_argument_then_world_bind_then_loopback(self):
        bh = world_server.bind_host
        self.assertEqual(bh(None, None), "127.0.0.1")
        self.assertEqual(bh("", "  "), "127.0.0.1")
        self.assertEqual(bh(None, "0.0.0.0"), "0.0.0.0")
        self.assertEqual(bh("", "0.0.0.0"), "0.0.0.0")
        self.assertEqual(bh("192.168.71.1", "0.0.0.0"), "192.168.71.1")
        self.assertEqual(bh(" 192.168.71.1 ", None), "192.168.71.1")

    def test_loopback_is_this_host_only(self):
        lo = world_server.is_loopback
        for host in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
            self.assertTrue(lo(host), host)
        for host in ("0.0.0.0", "*", "192.168.71.1", "::"):
            self.assertFalse(lo(host), host)

    def test_a_bind_beyond_this_host_is_warned_about(self):
        self.assertIsNone(world_server.bind_warning("127.0.0.1"))
        warn = world_server.bind_warning("0.0.0.0")
        self.assertIn("0.0.0.0", warn)
        self.assertIn("authentication", warn)

    def test_the_server_takes_world_bind_and_binds_it(self):
        args = world_server.parser().parse_args([])
        self.assertEqual(args.world_bind, "")
        args = world_server.parser().parse_args(["--world-bind", "192.168.71.1"])
        self.assertEqual(args.world_bind, "192.168.71.1")
        src = (ROOT / "scensim_isaac_world" / "world_server.py").read_text()
        self.assertIn('bind_host(args.world_bind, os.environ.get("WORLD_BIND"))', src)
        self.assertIn("bind(args.port, host)", src)
        self.assertNotIn("socket = bind(args.port)\n", src)


class Launch(unittest.TestCase):
    def test_the_entry_script_passes_it_on(self):
        src = (ROOT / "scripts" / "scensim_isaac_world_server.in").read_text()
        self.assertIn('--world-bind=*) world_bind="${1#--world-bind=}"; shift ;;', src)
        self.assertIn('[ -n "$world_bind" ] && args+=(--world-bind "$world_bind")', src)

    def test_the_launches_take_world_bind_default_empty(self):
        py = (ROOT / "launch" / "world_server.launch.py").read_text()
        self.assertRegex(py, r'"world_bind": ""')
        self.assertIn("f\"--world-bind={var['world_bind']}\"", py)
        xml = (ROOT / "launch" / "scensim_isaac_world.launch.xml").read_text()
        self.assertTrue(re.search(r'<arg name="world_bind" default=""', xml))
        self.assertIn('<arg name="world_bind" value="$(var world_bind)"/>', xml)
        self.assertIn("[world_bind:=<host>]", xml)


if __name__ == "__main__":
    unittest.main()
