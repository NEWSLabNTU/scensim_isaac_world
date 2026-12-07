"""The recorder's ECU inputs (scensim #25): with `--record-ecu-inputs` the recorder listens to
the ego's onboard computers (aib.ecu_inputs) and writes each frame's physics steps to its
state.jsonl row as `ecu_in`, so a recorded drive replays through the ECU bit for bit. Off by
default. No Isaac: the recorder's listener and a vehicle stand-in."""
import json
import os
import struct
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world import recorder  # noqa: E402
from scensim_isaac_world import world_server  # noqa: E402

from aib.ecu_inputs import from_json, step_ecu  # noqa: E402
from sim_vehicle_ecu import Calibration, Request, Sensors  # noqa: E402
from sim_vehicle_ecu.ecu import Ecu  # noqa: E402


def bits(act):
    return [struct.pack("<d", float(x)).hex() for x in (*act.drive, *act.brake, act.tire_angle)]


class EcuInputsTest(unittest.TestCase):
    def test_each_frame_holds_its_steps_and_they_replay_bit_for_bit(self):
        vehicle = SimpleNamespace(ecu_inputs=None)
        inputs = recorder.EcuInputs(vehicle)
        live, rows, want = Ecu(Calibration()), [], []
        for frame in range(50):
            for sub in range(4):  # four physics steps a frame
                k = 4 * frame + sub
                sens = None if k == 0 else Sensors((k / 7.0,) * 4, 0.01, 1.0 / 3.0, -0.2)
                act = step_ecu(live, Request(1.5, 10.0 / 3.0, 0.02), sens, 1.0 / 60.0,
                               vehicle.ecu_inputs)
                want.append(bits(act))
            rows.append(json.loads(json.dumps({"frame": frame, "ecu_in": inputs.drain()})))
        self.assertTrue(all(len(r["ecu_in"]) == 4 for r in rows))
        again = Ecu(Calibration())
        got = [bits(again.step(*from_json(s))) for r in rows for s in r["ecu_in"]]
        self.assertEqual(got, want)

    def test_a_drive_with_actuator_faults_replays_bit_for_bit(self):
        """scensim #241: inside an actuator fault's window (#196) the listener is told the faults
        too, and they reach the row, so the faulted steps replay."""
        from sim_vehicle_ecu.signals import ActuatorFaults
        vehicle = SimpleNamespace(ecu_inputs=None)
        inputs = recorder.EcuInputs(vehicle)
        live, rows, want = Ecu(Calibration()), [], []
        for frame in range(50):
            for sub in range(4):
                k = 4 * frame + sub
                sens = None if k == 0 else Sensors((k / 7.0,) * 4, 0.01, 1.0 / 3.0, -0.2)
                f = None
                if 40 <= k < 90:
                    f = ActuatorFaults(drive_hold=True, steer_hold=True)
                elif 130 <= k < 170:
                    f = ActuatorFaults(brake_factor=(0.0, 0.0, 1.0, 1.0), drive_factor=0.5)
                req = Request(1.5 if k < 120 else -4.0, 10.0 / 3.0, 0.02 * (k % 9))
                act = step_ecu(live, req, sens, 1.0 / 60.0, vehicle.ecu_inputs, faults=f)
                want.append(bits(act))
            rows.append(json.loads(json.dumps({"frame": frame, "ecu_in": inputs.drain()})))
        self.assertEqual(sum("actuator_faults" in s for r in rows for s in r["ecu_in"]), 90)
        again = Ecu(Calibration())
        got = [bits(again.step(*from_json(s))) for r in rows for s in r["ecu_in"]]
        self.assertEqual(got, want)

    def test_closing_stops_listening(self):
        vehicle = SimpleNamespace(ecu_inputs=None)
        inputs = recorder.EcuInputs(vehicle)
        self.assertIsNotNone(vehicle.ecu_inputs)
        inputs.close()
        self.assertIsNone(vehicle.ecu_inputs)

    def test_it_is_off_unless_asked(self):
        ap = world_server.parser()
        self.assertFalse(ap.parse_args([]).record_ecu_inputs)
        self.assertTrue(ap.parse_args(["--record-ecu-inputs"]).record_ecu_inputs)


if __name__ == "__main__":
    unittest.main()
