import unittest

from scripts.audit_v5_1_shared_probe_separability import _jaccard


class V51SharedProbeSeparabilityTests(unittest.TestCase):
    def test_jaccard(self):
        self.assertAlmostEqual(_jaccard({"a", "b"}, {"b", "c"}), 1.0 / 3.0)
        self.assertEqual(_jaccard(set(), set()), 1.0)


if __name__ == "__main__":
    unittest.main()
