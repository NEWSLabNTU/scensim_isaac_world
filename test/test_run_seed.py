"""The run's world seed on Isaac (scensim #29). LoadWorld carries the sample record's world seed;
the Isaac world server draws nothing at random per run (its rocks and road detail take fixed
seeds, part of the world's definition), so it reports seed_source "none" whatever the request
carries, and the conformance check accepts that. IsaacWorld.load needs Kit, so its report is
read from `run_seed.report` and the load's own source."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scensim_isaac_world import run_seed  # noqa: E402


class RunSeed(unittest.TestCase):
    def test_the_world_reports_none_whatever_the_request_carries(self):
        for req in (SimpleNamespace(seed=7, has_seed=True), SimpleNamespace(seed=0, has_seed=False),
                    None):
            self.assertEqual(run_seed.report(req), {"seed": 0, "seed_source": "none"})

    def test_isaac_worlds_load_returns_the_report(self):
        tree = ast.parse((ROOT / "scensim_isaac_world" / "world.py").read_text())
        load = next(f for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
                    for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "load"
                    and [a.arg for a in f.args.args][:2] == ["self", "usd"])
        last = load.body[-1]
        self.assertIsInstance(last, ast.Return)
        self.assertEqual(ast.unparse(last.value), "run_seed.report(request)")


if __name__ == "__main__":
    unittest.main()
