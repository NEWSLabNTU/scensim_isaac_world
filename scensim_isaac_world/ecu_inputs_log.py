"""Each ego's onboard-computer inputs, a row per frame, without the picture recorder (scensim
#366).

With `--ecu-inputs-dir <dir>` the world server gives every ego it spawns a log of its own,
`<dir>/<UTC time>_<ego>.jsonl`, through the vehicle's listener (aib.ecu_inputs, the same one the
recorder's `--record-ecu-inputs` uses, so the two are not taken together). One JSON line each:

- `{"type": "start", "ego": <name>}`, when the ego is spawned, before its warm-up;
- `{"type": "warm_up", "ecu_in": [...]}`, the warm-up's steps, which the ECU's state starts
  from (the recorder's state.jsonl leaves them out);
- `{"type": "frame", "frame": n, "t": <sim time at the frame's end, s>, "ecu_in": [...]}`,
  one per world step, n from 1, its physics steps in order;
- `{"type": "end", "frames": n}`, when the ego is despawned.

Each step is aib.ecu_inputs' `to_json` (with `actuator_faults` inside an actuator fault's
window, scensim #241), so every `ecu_in` step of a file, in order, replays through a fresh
`sim_vehicle_ecu.Ecu` bit for bit. scensim points the directory at its stack's
`episodes/ecu_inputs/` and moves each run's files into `runs/<id>/ecu_inputs/`
(`isaac.record_ecu_inputs` in testbench.yaml). About 330 B per physics step: 1.2 MB per minute
of a run at 60 Hz. Pure (no Isaac)."""
import json
import os
import re
import time

from .recorder import EcuInputs


def _stamp(t):
    """`t` (time.time()) as `20261223T135901.123Z`."""
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + f".{int(t * 1000) % 1000:03d}Z"


class EcuInputsLog:
    def __init__(self, directory, vehicle, name, now=time.time):
        os.makedirs(directory, exist_ok=True)
        self.started = now()
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        base = os.path.join(directory, f"{_stamp(self.started)}_{safe}")
        path, n = base + ".jsonl", 1
        while os.path.exists(path):   # never over an earlier file
            n += 1
            path = f"{base}.{n}.jsonl"
        self.path = path
        self.out = open(path, "w")
        self.inputs = EcuInputs(vehicle)
        self.frames = 0
        self._line({"type": "start", "ego": name})

    def _line(self, row):
        self.out.write(json.dumps(row) + "\n")

    def warmed_up(self):
        """The warm-up's steps, before the first frame."""
        self._line({"type": "warm_up", "ecu_in": self.inputs.drain()})

    def frame(self, t):
        """The steps of the frame that ended at sim time `t` (s)."""
        self.frames += 1
        self._line({"type": "frame", "frame": self.frames, "t": t,
                    "ecu_in": self.inputs.drain()})
        self.out.flush()

    def close(self):
        if self.out is None:
            return
        self.inputs.close()
        self._line({"type": "end", "frames": self.frames})
        self.out.close()
        self.out = None
