"""Scensim issue 265: Corridor.uv's two paths (the per-segment loop `_uv` and the block path
`_uv_block`) projected a point onto a segment with different arithmetic: the loop as `rel @ dir`
(a BLAS call, fused multiply-adds on a CPU and BLAS kernel that have them), the block path as two
products and a sum. So the "bit for bit" tests of issues 128 and 142 held or failed by host:
on GitHub's hosted CPUs 457 of 6724 elements differed by 1 ulp; on newslab-server139 they fail
under numpy 1.21's OpenBLAS default kernel and pass with OPENBLAS_CORETYPE=Prescott (no FMA).

The fix: both paths project through one function, `road_detail.along`. These tests force another
rounding into it, an FMA's (the products summed in extended precision, rounded once), and
require the two paths still to agree bit for bit: they can only when the projection is shared.
No Isaac."""
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scensim_isaac_world import road_detail as rd  # noqa: E402
from test_issue_128 import full, grid, winding  # noqa: E402


def fused(rel, d):
    """rel . d as a fused multiply-add rounds it: exact products, one rounding at the end."""
    ld = np.longdouble
    s = (rel[..., 0].astype(ld) * np.asarray(d[..., 0], ld)
         + rel[..., 1].astype(ld) * np.asarray(d[..., 1], ld))
    return s.astype(np.float64)


class OneProjection(unittest.TestCase):
    def test_the_fused_rounding_differs_from_the_plain_one(self):
        """The forced rounding is another rounding: without it these tests would prove nothing."""
        rng = np.random.default_rng(265)
        rel, d = rng.normal(size=(6724, 2)) * 50.0, np.array([0.6, 0.8])
        plain = rel[:, 0] * d[0] + rel[:, 1] * d[1]
        if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
            self.skipTest("no extended precision on this platform to emulate a fused rounding")
        self.assertGreater(int((fused(rel, d) != plain).sum()), 100)

    def test_both_paths_project_through_one_function(self):
        """Under a forced FMA rounding the block path (a tile, 6724 points) and the loop agree
        bit for bit, as they do under the plain one."""
        c = winding()
        k = int(c.centreline[1500, 0] // 16), int(c.centreline[1500, 1] // 16)
        x, y = grid(c, *k)
        for along in (rd.along, fused):
            with mock.patch.object(rd, "along", along):
                got, want = c.uv(x, y), full(c, x, y)
            for g, w in zip(got, want):
                np.testing.assert_array_equal(g, w)


if __name__ == "__main__":
    unittest.main()
