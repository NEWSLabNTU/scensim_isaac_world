"""The ego's ECU trace on the world server (scensim issue 222): the ego config's `ecu_trace`
names a file, and every ego the server spawns writes its own, `<stem>.<ego>.<n>.jsonl`, n
counting the server's ego spawns, so a stack that respawns its ego per scenario keeps each
run's trace instead of truncating one file. Empty: no trace. No Isaac."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from scensim_isaac_world.ecu_traces import EcuTraces  # noqa: E402


class EcuTracesTest(unittest.TestCase):
    def test_no_file_named_no_trace(self):
        t = EcuTraces("")
        self.assertEqual(t.next("ego"), "")
        self.assertEqual(t.next("ego"), "")

    def test_each_spawn_its_own_file(self):
        t = EcuTraces("/x/b4/ecu.jsonl")
        self.assertEqual(t.next("ego"), "/x/b4/ecu.ego.1.jsonl")
        self.assertEqual(t.next("ego"), "/x/b4/ecu.ego.2.jsonl")
        self.assertEqual(t.next("npc_av"), "/x/b4/ecu.npc_av.3.jsonl")

    def test_a_name_without_the_suffix_keeps_its_own(self):
        self.assertEqual(EcuTraces("/x/trace").next("ego"), "/x/trace.ego.1.jsonl")

    def test_an_ego_name_is_made_safe_for_a_file(self):
        self.assertEqual(EcuTraces("/x/e.jsonl").next("ego/a b"), "/x/e.ego_a_b.1.jsonl")


if __name__ == "__main__":
    unittest.main()
