"""INITIAL_SPEED on Isaac (scensim issue 204), under the real shell: the start speed is held
before the start and handed to the ego at its start step (the first Step once SSv2's NPC logic
has started), not at the request; only an ego (the aib car, autoware interface) takes one; a
refusal from the car (not landed, too steep) fails that frame by name. No Isaac."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve()
SHELL = HERE.parents[1] / "deps" / "scensim_world_protocol" / "scensim_world_server"
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(SHELL))
sys.path.insert(0, str(SHELL / "test"))

from scensim_isaac_world.initial_speed import InitialSpeeds  # noqa: E402
from scensim_world_server import protocol as pb  # noqa: E402
from scensim_world_server.server import WorldServer  # noqa: E402
from test_server import Clock, FakeWorld, call, hello, spawn  # noqa: E402


class StubEgo:
    def __init__(self, name, world, profile="autoware", refuse=None):
        self.name, self.world, self.refuse = name, world, refuse
        self.ros = SimpleNamespace(profile=profile)
        self.vehicle = SimpleNamespace(t=0.75)
        self.starts = []

    def start_at(self, speed, physx, since_spawn):
        self.starts.append((speed, physx, since_spawn, len(self.world.steps)))
        return self.refuse


class IsaacLike(InitialSpeeds, FakeWorld):
    capabilities = FakeWorld.capabilities + ("INITIAL_SPEED", "COMMANDS", "AUTOPILOT",
                                             "AGENT_VEHICLES")

    def __init__(self, **ego):
        super().__init__()
        self.egos, self.physx, self.ego_args = {}, "physx", ego

    def spawn(self, handle, name, kind, *a, **k):
        r = super().spawn(handle, name, kind, *a, **k)
        if kind == "EGO":
            self.egos[handle] = StubEgo(name, self, **self.ego_args)
        return r


def initial_speed(server, handle, speed):
    return call(server, set_initial_speed=pb.SetInitialSpeed(handle=handle, speed=speed))


class InitialSpeedOnIsaac(unittest.TestCase):
    def make(self, **ego):
        self.world = IsaacLike(**ego)
        self.server = WorldServer(self.world, clock=Clock())
        hello(self.server)
        call(self.server, load_world=pb.LoadWorld())

    def frame(self, started):
        r = call(self.server, apply=pb.Apply(npc_logic_started=started))
        self.assertTrue(r.ok, r.error)
        return call(self.server, step=pb.Step(substeps=1, dt=0.05))

    def test_the_ego_starts_at_its_start_step_not_at_the_request(self):
        self.make()
        h = spawn(self.server, "ego", "EGO", 0.0, motion="EXTERNAL").spawn.handle
        self.assertTrue(initial_speed(self.server, h, 8.0).ok)
        self.assertTrue(self.frame(False).ok)
        self.assertTrue(self.frame(False).ok)
        ego = self.world.egos[h]
        self.assertEqual(ego.starts, [], "held before the start")
        self.assertTrue(self.frame(True).ok)
        self.assertEqual(ego.starts, [(8.0, "physx", 0.75, 2)])   # before the start step's step
        self.assertTrue(self.frame(True).ok)
        self.assertEqual(len(ego.starts), 1)

    def test_only_an_ego_takes_a_start_speed(self):
        """A commanded or autopilot body is not the aib car: it starts at rest on Isaac, so
        issue 175's refusal stays there."""
        self.make()
        for i, motion in enumerate(("COMMANDED", "AUTOPILOT")):
            h = spawn(self.server, f"v{i}", "VEHICLE", 10.0 * (i + 1), motion=motion).spawn.handle
            r = initial_speed(self.server, h, 7.5)
            self.assertFalse(r.ok, motion)
            self.assertIn("issue 204", r.error)
            self.assertIn("starts at rest", r.error)

    def test_another_interface_is_refused_at_the_request(self):
        self.make(profile="ackermann")
        h = spawn(self.server, "ego", "EGO", 0.0, motion="EXTERNAL").spawn.handle
        r = initial_speed(self.server, h, 8.0)
        self.assertFalse(r.ok)
        self.assertIn("ackermann", r.error)

    def test_the_cars_refusal_fails_the_start_frame_by_name(self):
        self.make(refuse="the car has not landed from its spawn: ...")
        h = spawn(self.server, "ego", "EGO", 0.0, motion="EXTERNAL").spawn.handle
        self.assertTrue(initial_speed(self.server, h, 8.0).ok)
        r = self.frame(True)
        self.assertFalse(r.ok)
        self.assertIn("'ego'", r.error)
        self.assertIn("not landed", r.error)


if __name__ == "__main__":
    unittest.main()
