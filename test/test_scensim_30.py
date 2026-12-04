"""scensim #30: the Isaac world server declares SURFACE_MAP_APPLIED, with what it needs, so the
road read-back's `surface_map` reaches the bridge (its shell clears the field without it)."""
import unittest

from test_issue_161 import declared, pb


class Scensim30(unittest.TestCase):
    def test_the_surface_map_read_back_is_declared_with_what_it_needs(self):
        caps = declared()
        self.assertIn("SURFACE_MAP_APPLIED", caps)
        self.assertIn("ROAD_CONDITION_APPLIED", caps)   # SURFACE_MAP_APPLIED needs it

    def test_the_protocol_pin_knows_it(self):
        self.assertIn("SURFACE_MAP_APPLIED", pb.CAPABILITY)


if __name__ == "__main__":
    unittest.main()
