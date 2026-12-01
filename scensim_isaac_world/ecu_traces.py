"""The egos' ECU traces on the world server (scensim issue 222): the ego config's `ecu_trace`
(aib.ecu_trace, a JSON line per frame) is a file name, and every ego the server spawns writes
its own beside it, `<stem>.<ego>.<n>.jsonl`, n counting the server's ego spawns, so a stack that
respawns its ego per scenario keeps each run's trace. Empty: no trace. Pure."""
import re
from pathlib import Path


class EcuTraces:
    def __init__(self, base):
        self.base = str(base or "")
        self.n = 0

    def next(self, ego):
        """The trace file of the next ego spawned, named `ego`; "" when none is asked for."""
        if not self.base:
            return ""
        self.n += 1
        p = Path(self.base)
        stem = p.name[:-len(".jsonl")] if p.name.endswith(".jsonl") else p.name
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", ego)
        return str(p.with_name(f"{stem}.{safe}.{self.n}.jsonl"))
