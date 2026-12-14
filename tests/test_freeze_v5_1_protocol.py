import unittest

from scripts.freeze_v5_1_protocol import FORMAL_SEEDS, _canonical_family


class FreezeV51ProtocolTests(unittest.TestCase):
    def test_formal_seed_set_is_the_pre_specified_three_seed_design(self):
        self.assertEqual(FORMAL_SEEDS, (0, 1, 2))

    def test_blank_naca_family_is_canonicalized(self):
        self.assertEqual(
            _canonical_family({"family": "", "library_source": "naca4"}),
            "naca4",
        )

    def test_explicit_family_is_preserved(self):
        self.assertEqual(
            _canonical_family({"family": "drela_ag", "library_source": "expanded"}),
            "drela_ag",
        )


if __name__ == "__main__":
    unittest.main()
