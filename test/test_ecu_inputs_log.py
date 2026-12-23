"""The ECU inputs log (scensim #366): with `--ecu-inputs-dir` every ego the world server spawns
writes its onboard computers' inputs, a row per frame, to a file of its own in that directory,
without the picture recorder, so a project's runs can replay a drive through the ECU (#196 A7).
No Isaac: the log's listener and a vehicle stand-in, and the launch files' text."""
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world import ecu_inputs_log  # noqa: E402
from scensim_isaac_world import world_server  # noqa: E402

from aib.ecu_inputs import from_json, step_ecu  # noqa: E402
from sim_vehicle_ecu import Calibration, Request, Sensors  # noqa: E402
from sim_vehicle_ecu.ecu import Ecu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def bits(act):
    return [struct.pack("<d", float(x)).hex() for x in (*act.drive, *act.brake, act.tire_angle)]


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


class EcuInputsLogTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name) / "ecu_inputs"   # made by the log

    def drive(self, log, vehicle, live, want, frames, sub=4, k0=0):
        for frame in range(frames):
            for s in range(sub):
                k = k0 + sub * frame + s
                sens = None if k == 0 else Sensors((k / 7.0,) * 4, 0.01, 1.0 / 3.0, -0.2)
                want.append(bits(step_ecu(live, Request(1.5, 10.0 / 3.0, 0.02 * (k % 5)), sens,
                                          1.0 / 60.0, vehicle.ecu_inputs)))
            log.frame(1000.0 + 0.05 * (frame + 1))

    def test_a_file_per_ego_whose_rows_replay_bit_for_bit_warm_up_included(self):
        vehicle = SimpleNamespace(ecu_inputs=None)
        log = ecu_inputs_log.EcuInputsLog(self.dir, vehicle, "ego")
        live, want = Ecu(Calibration()), []
        # the warm-up's steps, before the first frame: the ECU's state starts there
        for k in range(6):
            sens = None if k == 0 else Sensors((0.0,) * 4, 0.0, 0.0, 0.0)
            want.append(bits(step_ecu(live, Request(0.0, 0.0, 0.0), sens, 1.0 / 60.0,
                                      vehicle.ecu_inputs)))
        log.warmed_up()
        self.drive(log, vehicle, live, want, frames=30, k0=6)
        log.close()
        files = sorted(self.dir.iterdir())
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0].name, r"^\d{8}T\d{6}\.\d{3}Z_ego\.jsonl$")
        rows = lines(files[0])
        self.assertEqual(rows[0]["type"], "start")
        self.assertEqual(rows[0]["ego"], "ego")
        self.assertEqual(rows[1]["type"], "warm_up")
        self.assertEqual(len(rows[1]["ecu_in"]), 6)
        frames = [r for r in rows if r["type"] == "frame"]
        self.assertEqual([r["frame"] for r in frames], list(range(1, 31)))
        self.assertTrue(all(len(r["ecu_in"]) == 4 for r in frames))
        self.assertAlmostEqual(frames[0]["t"], 1000.05)
        self.assertEqual(rows[-1], {"type": "end", "frames": 30})
        again = Ecu(Calibration())
        got = [bits(again.step(*from_json(s))) for r in rows for s in r.get("ecu_in", ())]
        self.assertEqual(got, want)

    def test_a_faulted_step_keeps_its_faults(self):
        """#196 A7 replays the window's faulted steps: they carry `actuator_faults` (#241)."""
        from sim_vehicle_ecu.signals import ActuatorFaults
        vehicle = SimpleNamespace(ecu_inputs=None)
        log = ecu_inputs_log.EcuInputsLog(self.dir, vehicle, "ego")
        log.warmed_up()
        live, want = Ecu(Calibration()), []
        for frame in range(20):
            for s in range(3):
                k = 3 * frame + s
                sens = None if k == 0 else Sensors((k / 7.0,) * 4, 0.01, 1.0 / 3.0, -0.2)
                f = ActuatorFaults(drive_factor=0.0) if 12 <= k < 36 else None
                want.append(bits(step_ecu(live, Request(1.5, 10.0 / 3.0, 0.0), sens, 1.0 / 60.0,
                                          vehicle.ecu_inputs, faults=f)))
            log.frame(0.05 * (frame + 1))
        log.close()
        rows = lines(next(self.dir.iterdir()))
        steps = [s for r in rows for s in r.get("ecu_in", ())]
        self.assertEqual(sum("actuator_faults" in s for s in steps), 24)
        again = Ecu(Calibration())
        self.assertEqual([bits(again.step(*from_json(s))) for s in steps], want)

    def test_closing_stops_listening_and_ends_the_file_once(self):
        vehicle = SimpleNamespace(ecu_inputs=None)
        log = ecu_inputs_log.EcuInputsLog(self.dir, vehicle, "ego")
        self.assertIsNotNone(vehicle.ecu_inputs)
        log.close()
        log.close()
        self.assertIsNone(vehicle.ecu_inputs)
        rows = lines(next(self.dir.iterdir()))
        self.assertEqual([r["type"] for r in rows], ["start", "end"])

    def test_two_egos_and_odd_names_get_files_of_their_own(self):
        a, b = SimpleNamespace(ecu_inputs=None), SimpleNamespace(ecu_inputs=None)
        la = ecu_inputs_log.EcuInputsLog(self.dir, a, "ego")
        lb = ecu_inputs_log.EcuInputsLog(self.dir, b, "bg av/1")
        la.close()
        lb.close()
        names = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(len(names), 2)
        self.assertTrue(any(n.endswith("_bg_av_1.jsonl") for n in names), names)

    def test_the_same_second_does_not_overwrite_an_earlier_file(self):
        v = SimpleNamespace(ecu_inputs=None)
        first = ecu_inputs_log.EcuInputsLog(self.dir, v, "ego")
        first.close()
        second = ecu_inputs_log.EcuInputsLog(self.dir, v, "ego", now=lambda: first.started)
        second.close()
        self.assertEqual(len(list(self.dir.iterdir())), 2)


class ServerArgumentsTest(unittest.TestCase):
    def test_it_is_off_unless_a_directory_is_given(self):
        ap = world_server.parser()
        self.assertEqual(ap.parse_args([]).ecu_inputs_dir, "")
        self.assertEqual(ap.parse_args(["--ecu-inputs-dir", "/x"]).ecu_inputs_dir, "/x")

    def test_the_recorders_own_ecu_inputs_and_the_log_are_refused_together(self):
        """One listener per vehicle (aib's `Vehicle.ecu_inputs`): the two cannot both have it."""
        ap = world_server.parser()
        self.assertIsNone(world_server.ecu_inputs_problem(ap.parse_args(["--ecu-inputs-dir", "/x"])))
        self.assertIsNone(world_server.ecu_inputs_problem(
            ap.parse_args(["--record", "/r", "--record-ecu-inputs"])))
        why = world_server.ecu_inputs_problem(
            ap.parse_args(["--record", "/r", "--record-ecu-inputs", "--ecu-inputs-dir", "/x"]))
        self.assertIn("--ecu-inputs-dir", why)
        self.assertIn("--record-ecu-inputs", why)


class LaunchTextTest(unittest.TestCase):
    """The argument reaches the server through both launch files and the start script."""

    def test_both_launch_files_declare_it_default_empty(self):
        xml = (ROOT / "launch" / "scensim_isaac_world.launch.xml").read_text()
        self.assertRegex(xml, r'<arg name="ecu_inputs_dir" default=""')
        self.assertIn('<arg name="ecu_inputs_dir" value="$(var ecu_inputs_dir)"/>', xml)
        py = (ROOT / "launch" / "world_server.launch.py").read_text()
        self.assertIn('"ecu_inputs_dir": ""', py)
        self.assertIn("f\"--ecu-inputs-dir={var['ecu_inputs_dir']}\"", py)

    def test_the_start_script_passes_it_on(self):
        sh = (ROOT / "scripts" / "scensim_isaac_world_server.in").read_text()
        self.assertIn('--ecu-inputs-dir=*) ecu_inputs_dir="${1#--ecu-inputs-dir=}"', sh)
        self.assertTrue(re.search(r'\[ -n "\$ecu_inputs_dir" \] && args\+=\(--ecu-inputs-dir '
                                  r'"\$ecu_inputs_dir"\)', sh), "the script drops it")


if __name__ == "__main__":
    unittest.main()
