import unittest

import numpy as np

from scripts.audit_v5_1_policy_support_domain import cst_geometry_metrics
from scripts.pilot_naca4_area_first_selector import fit_naca4


class V51PolicySupportDomainTests(unittest.TestCase):
    def test_fitted_naca2412_is_geometry_valid(self):
        params, _ = fit_naca4(0.02, 0.4, 0.12)
        metrics = cst_geometry_metrics(params)
        self.assertTrue(metrics["valid"])
        self.assertGreater(metrics["maximum_thickness"], 0.10)

    def test_crossed_surfaces_are_rejected(self):
        params = np.r_[-np.ones(7), np.ones(7)]
        self.assertFalse(cst_geometry_metrics(params)["valid"])


if __name__ == "__main__":
    unittest.main()
