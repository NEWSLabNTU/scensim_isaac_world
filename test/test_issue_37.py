"""scensim #37: rocks are seen out to SEE_REACH (96 m), physical within ROCK_REACH (32 m).

The user's ruling (2026-12-04, option B): the collision tiles and each loose rock's rigid body
stay within 32 m of a car; a tile's rocks between 32 and 96 m are drawn as one render-only mesh
(no collider, in no collision group), so the sensors see a rock before a stopping distance
(62.5 m at 50 km/h, 82.2 m at 60). A loose rock becomes its own prim as its tile enters 32 m,
at the pose it was drawn at, and is drawn where it lies when its tile leaves. The tile worker is
asked for the tiles out to SEE_REACH, so their rocks are placed in time.

The stage parts run where pxr is (Isaac's Python, the gate's Isaac lane), with an in-memory
stage; PhysX's own schemas need the app, so a loose rock's prim is a stand-in collider at the
pose `_rock_prim` takes (the rock data's). No Isaac app."""
import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world import road_detail as rd  # noqa: E402
from scensim_isaac_world import road_layer, rock_layer  # noqa: E402
from scensim_isaac_world import rocks as rk  # noqa: E402

try:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: F401
except ImportError:
    Usd = None

T = 16.0  # the tile, m
LOOSE = rk.scaled(0, 0.10)
HEAVY = rk.scaled(1, 0.60)


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def posed(rock, pos, quat):
    return rock.verts @ quat_matrix(quat).T + np.asarray(pos)


class Reach(unittest.TestCase):
    def test_the_reaches(self):
        self.assertEqual(rock_layer.SEE_REACH, 96.0)
        self.assertEqual((rock_layer.ROCK_REACH, rock_layer.COLLISION_REACH), (32.0, 32.0))

    def test_the_pool_is_still_sized_for_the_physical_window(self):
        """Render-only rocks need no prim of their own: the pool's reserve stays the 32 m
        window's (`expected_window`'s default reach)."""
        c = rd.Corridor(np.stack([np.arange(0, 300, 0.5), np.zeros(600), np.zeros(600)], axis=1),
                        rocks=rk.Zones(shoulder=0.01, runoff=0.01, ditch=0.03))
        d = rd.Detail([c], workers=0)
        try:
            self.assertEqual(rock_layer.expected_window(d),
                             rock_layer.expected_window(d, reach=rock_layer.ROCK_REACH))
        finally:
            d.close()


def straight(n=1200, step=0.5):
    return np.stack([np.arange(n) * step, np.zeros(n), np.zeros(n)], axis=1)


def car(x, y, vel=(10.0, 0.0)):
    return SimpleNamespace(last=((x, y, 0.0), (1.0, 0.0, 0.0, 0.0), (vel[0], vel[1], 0.0)))


class Ahead(unittest.TestCase):
    def layer(self, rocks):
        lay = road_layer.RoadLayer([rd.Corridor(straight())], workers=0)
        if rocks:
            lay.detail.extras_name = "scensim_isaac_world.rocks:place"
        return lay

    def test_with_rocks_the_worker_is_asked_for_the_tiles_out_to_see_reach(self):
        lay = self.layer(True)
        d = lay.detail
        try:
            for x in (100.0, 300.0, 450.0):
                want = {q for q in d.tiles_near([x], [0.0], rock_layer.SEE_REACH)
                        if d.touches(*q)}
                self.assertLessEqual(want, lay._ahead(car(x, 0.0)), x)
        finally:
            d.close()

    def test_without_rocks_the_tiles_behind_past_the_frame_ends_reach_are_not(self):
        lay = self.layer(False)
        d = lay.detail
        try:
            x = 300.0
            behind = {q for q in d.tiles_near([x - 90.0], [0.0], 1.0) if d.touches(*q)}
            self.assertFalse(behind & lay._ahead(car(x, 0.0)))
        finally:
            d.close()


class Detail:
    """Tiles (i, 0) along +x, each with one loose rock (dynamic, in the band) at its middle and
    one heavy static rock; every tile made."""

    def __init__(self, n=14):
        self.tile = T
        self.extras = {(i, 0): [(LOOSE, np.array([i * T + 8.0, 2.0, 0.05]), 0.3, True),
                                (HEAVY, np.array([i * T + 10.0, 6.0, 0.2]), 1.1, False)]
                       for i in range(n)}

    def tiles_near(self, x, y, reach):
        return rd.Detail.tiles_near(self, x, y, reach)

    def extra(self, i, j):
        return self.extras.get((i, j))

    def touches(self, i, j):
        return (i, j) in self.extras


@unittest.skipIf(Usd is None, "no pxr (Isaac's Python runs these)")
class Stream(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        d = Detail()
        rocks = rk.RockSet([], np.zeros((0, 3)), np.zeros((0, 4)))
        layer = SimpleNamespace(detail=d, rocks=rocks, ox=0.0, oy=0.0)
        s = rock_layer.RockStream.__new__(rock_layer.RockStream)
        s.stage, s.layer = self.stage, layer
        s.loaded, s.win, s.seen, s.handover = {}, {}, {}, {}
        s.paths, s.dyn, s.mass, s.tall = [], [], [], np.zeros(0)
        s.active, s.settling, s.queue, s.pool, s.pending = {}, {}, [], {}, {}
        s.ints, s.prim_ms, s.serial = {}, [], 0
        s.rock_g, s.static_g = "/G/rocks", "/G/rockTiles"
        s.colliders = SimpleNamespace(coll=set())
        s._in_band = lambda p: True
        s.physx = SimpleNamespace(get_rigidbody_transformation=self.physx_pose)
        s.moved = {}  # the test's: rock -> (pos, quat) PhysX reports
        s.vel, s.read_at, s.reads = {}, {}, 0
        s._rock_prim = lambda i: self.rock_prim(s, i)
        self.s = s

    def physx_pose(self, path):
        i = self.s.paths.index(path)
        pos, (w, x, y, z) = self.s.moved.get(i, (self.s.layer.rocks.pos[i],
                                                  self.s.layer.rocks.quat[i]))
        return {"position": tuple(pos), "rotation": (x, y, z, w)}

    def rock_prim(self, s, i):
        """`_rock_prim`'s stand-in: a collider prim at the rock data's pose, as it places one."""
        rs = s.layer.rocks
        s.serial += 1
        path = f"{rock_layer.ROOT}/r{s.serial}"
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in rs.rocks[i].verts])
        m.AddTranslateOp().Set(Gf.Vec3d(*map(float, rs.pos[i])))
        m.AddOrientOp().Set(Gf.Quatf(*map(float, rs.quat[i])))
        UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.RigidBodyAPI.Apply(m.GetPrim()).CreateRigidBodyEnabledAttr(False)
        s.paths[i] = path

    def drive(self, x, frames=20):
        """The car at (x, 0): the collision tiles within COLLISION_REACH, then the stream."""
        d = self.s.layer.detail
        self.s.colliders.coll = {k for k in d.tiles_near([x], [0.0], rock_layer.COLLISION_REACH)
                                 if d.touches(*k)}
        for _ in range(frames):
            self.s._stream_rocks([x], [0.0], [(x, 0.0, 0.0)])

    def world_points(self, path):
        prim = self.stage.GetPrimAtPath(path)
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array([list(m.Transform(Gf.Vec3d(*p))) for p in UsdGeom.Mesh(prim)
                         .GetPointsAttr().Get()])

    def rock_ids(self, tile):
        return self.s.loaded[tile]

    def loose_of(self, tile):
        return [i for i in self.rock_ids(tile) if self.s.dyn[i]]

    def expected(self, ids):
        rs = self.s.layer.rocks
        return np.concatenate([posed(rs.rocks[i], rs.pos[i], rs.quat[i]) for i in ids])

    def assert_drawn(self, path, ids):
        """The mesh at `path` holds exactly the rocks `ids` at their data poses."""
        got = self.world_points(path)
        want = self.expected(ids)
        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(np.sort(got, axis=0), np.sort(want, axis=0), atol=1e-4)

    def test_a_rock_between_32_and_96_m_is_render_only(self):
        self.drive(8.0)
        near = {k for k in self.s.layer.detail.tiles_near([8.0], [0.0], 32.0)
                if self.s.layer.detail.touches(*k)}
        seen = {k for k in self.s.layer.detail.tiles_near([8.0], [0.0], 96.0)
                if self.s.layer.detail.touches(*k)} - near
        self.assertEqual(set(self.s.win), near)
        self.assertEqual(set(self.s.seen), seen)
        for k in seen:
            prim = self.stage.GetPrimAtPath(self.s.seen[k])
            self.assertTrue(prim.IsValid(), k)
            self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI), k)
            self.assertFalse(prim.HasAPI(UsdPhysics.RigidBodyAPI), k)
            self.assert_drawn(self.s.seen[k], self.rock_ids(k))  # the loose rock and the heavy
            for i in self.loose_of(k):
                self.assertIsNone(self.s.paths[i], k)  # no prim of its own yet
        for k in near:
            for i in self.loose_of(k):
                prim = self.stage.GetPrimAtPath(self.s.paths[i])
                self.assertTrue(prim.HasAPI(UsdPhysics.CollisionAPI), k)
        far = (int((8.0 + 96.0) // T) + 1, 0)
        self.assertNotIn(far, self.s.seen)
        self.assertNotIn(far, self.s.loaded)

    def test_no_seen_tile_is_in_a_collision_group(self):
        self.drive(8.0)
        grouped = {p for adds, _ in self.s.pending.values() for p in adds}
        self.assertFalse(grouped & {str(p) for p in self.s.seen.values() if p})

    def test_a_rock_entering_32_m_becomes_physics_where_it_was_drawn(self):
        self.drive(8.0)
        k = (3, 0)
        self.assertIn(k, self.s.seen)
        (i,) = self.loose_of(k)
        before = self.world_points(self.s.seen[k])
        drawn = posed(self.s.layer.rocks.rocks[i], self.s.layer.rocks.pos[i],
                      self.s.layer.rocks.quat[i])
        self.assertTrue(all(np.isclose(before, v, atol=1e-4).all(axis=1).any() for v in drawn))
        with mock.patch.object(rock_layer, "PRIMS_PER_FRAME", 0):  # the prim not made yet
            self.drive(40.0, frames=1)
        self.assertIn(k, self.s.win)
        self.assertNotIn(k, self.s.seen)
        self.assertIsNone(self.s.paths[i])
        self.assert_drawn(self.s.handover[k], [i])  # still drawn while it waits for its prim
        self.drive(40.0)
        self.assertNotIn(k, self.s.handover)
        np.testing.assert_allclose(np.sort(self.world_points(self.s.paths[i]), axis=0),
                                   np.sort(drawn, axis=0), atol=1e-4)

    def test_a_rock_leaving_32_m_is_drawn_where_it_lies(self):
        self.drive(40.0)
        k = (3, 0)
        (i,) = self.loose_of(k)
        self.assertIsNotNone(self.s.paths[i])
        self.s.active[i] = True  # awake, so its release reads PhysX
        moved = (np.array([3 * T + 9.3, 2.4, 0.04]), (math.cos(0.6), 0.0, math.sin(0.6), 0.0))
        self.s.moved[i] = moved
        self.drive(120.0)  # tile 3 is 64 to 72 m behind: seen, not physics
        self.assertNotIn(k, self.s.win)
        self.assertIn(k, self.s.seen)
        np.testing.assert_allclose(self.s.layer.rocks.pos[i], moved[0])
        self.assert_drawn(self.s.seen[k], self.rock_ids(k))
        got = self.world_points(self.s.seen[k])
        for v in posed(self.s.layer.rocks.rocks[i], *moved):
            self.assertTrue(np.isclose(got, v, atol=1e-4).all(axis=1).any())

    def test_a_tile_beyond_96_m_is_dropped(self):
        self.drive(8.0)
        k = (5, 0)
        self.assertIn(k, self.s.seen)
        path = self.s.seen[k]
        self.drive(200.0)
        self.assertNotIn(k, self.s.seen)
        self.assertFalse(self.stage.GetPrimAtPath(path).IsValid())

    def test_the_budget_counts_what_is_seen(self):
        self.drive(8.0)
        n_seen = sum(len(self.rock_ids(k)) for k in self.s.seen)
        self.assertEqual(self.s.seen_rocks, n_seen)
        self.assertEqual(self.s.seen_tiles, len([p for p in self.s.seen.values() if p]))

    def test_remove_takes_the_seen_meshes(self):
        self.drive(8.0)
        paths = [p for p in self.s.seen.values() if p]
        self.s.colliders = SimpleNamespace(remove=lambda: None)
        self.s.own_colliders = False
        with mock.patch("pxr.UsdPhysics.CollisionGroup.Get") as g:
            g.return_value.GetCollidersCollectionAPI.return_value.GetIncludesRel.return_value \
                .SetTargets = lambda t: None
            self.s.remove()
        self.assertEqual(self.s.seen, {})
        self.assertTrue(all(not self.stage.GetPrimAtPath(p).IsValid() for p in paths))


if __name__ == "__main__":
    unittest.main()
