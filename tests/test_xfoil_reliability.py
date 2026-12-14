import subprocess
import tempfile
import unittest
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.aerodynamics.xfoil_interface import (
    DEFAULT_PANEL_NODES,
    XFOILAnalyzer,
    XFOILExecutionError,
    XFOILUnavailableError,
    _read_xfoil_coordinate_file,
)


class XFOILReliabilityTests(unittest.TestCase):
    def test_coordinate_export_reader_accepts_label_and_fortran_exponents(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "prepared.dat"
            rows = ["PREPARED_AIRFOIL"]
            for x in np.linspace(1.0, 0.0, 6):
                rows.append(f"{x:.8E} {0.08 * np.sin(np.pi * x):.8E}")
            for x in np.linspace(0.2, 1.0, 5):
                rows.append(
                    f"{x:.8E} {-0.08 * np.sin(np.pi * x):.8E}"
                )
            path.write_text(
                "\n".join(rows).replace("E", "D") + "\n",
                encoding="utf-8",
            )

            parsed = _read_xfoil_coordinate_file(str(path))

        self.assertEqual(parsed.shape, (11, 2))
        self.assertTrue(np.isfinite(parsed).all())

    def test_trusted_analyzer_skips_redundant_probe_process(self):
        with patch(
            "src.aerodynamics.xfoil_interface.subprocess.run"
        ) as run_mock:
            analyzer = XFOILAnalyzer(check_available=False)

        self.assertTrue(analyzer.available)
        run_mock.assert_not_called()

    def test_failed_availability_probe_preserves_root_cause(self):
        with patch(
            "src.aerodynamics.xfoil_interface.subprocess.run",
            side_effect=FileNotFoundError("xfoil missing"),
        ):
            analyzer = XFOILAnalyzer(check_available=True)

        self.assertFalse(analyzer.available)
        with self.assertRaisesRegex(
            XFOILUnavailableError,
            "FileNotFoundError: xfoil missing",
        ):
            analyzer.analyze(0.02, 0.4, 0.12)

    def test_process_launch_failure_has_distinct_exception_type(self):
        analyzer = XFOILAnalyzer(check_available=False)
        with patch(
            "src.aerodynamics.xfoil_interface.subprocess.run",
            side_effect=OSError("synthetic resource exhaustion"),
        ):
            with self.assertRaisesRegex(
                XFOILUnavailableError,
                "synthetic resource exhaustion",
            ):
                analyzer.analyze(0.02, 0.4, 0.12)

    def test_access_violation_exit_code_becomes_nonblocking_failure(self):
        analyzer = XFOILAnalyzer(check_available=False)
        crashed = subprocess.CompletedProcess(
            args=["xfoil"],
            returncode=-1073741819,
            stdout=b"",
            stderr=b"",
        )
        with patch(
            "src.aerodynamics.xfoil_interface.subprocess.run",
            return_value=crashed,
        ):
            with self.assertRaisesRegex(
                XFOILExecutionError,
                "0xC0000005",
            ):
                analyzer.analyze(0.02, 0.4, 0.12)

    def test_coordinate_run_uses_reproducible_v5_paneling_and_source_cadd(self):
        analyzer = XFOILAnalyzer(check_available=False)
        completed = subprocess.CompletedProcess(
            args=["xfoil"],
            returncode=0,
            stdout=(
                b"WARNING: Poor input coordinate distribution\n"
                b"Excessive panel angle 45.2 at i = 7\n"
            ),
            stderr=b"",
        )
        x_upper = np.linspace(1.0, 0.0, 6)
        x_lower = np.linspace(0.2, 1.0, 5)
        coords = np.column_stack(
            [
                np.concatenate([x_upper, x_lower]),
                np.concatenate(
                    [
                        0.08 * np.sin(np.pi * x_upper),
                        -0.08 * np.sin(np.pi * x_lower),
                    ]
                ),
            ]
        )
        parsed = {
            "Cl": 1.0,
            "Cd": 0.01,
            "Cm": -0.05,
            "L/D": 100.0,
            "source": "XFOIL",
            "converged": True,
        }

        with patch(
            "src.aerodynamics.xfoil_interface.subprocess.run",
            return_value=completed,
        ) as run_mock, patch.object(analyzer, "_parse_polar", return_value=parsed):
            result = analyzer.analyze_coords(
                coords,
                input_cadd_angle_deg=10.0,
            )

        command_text = run_mock.call_args.kwargs["input"].decode()
        self.assertIn("GDES\nCADD 10 1 -0.1 1.1\n\nPPAR", command_text)
        self.assertIn(f"N {DEFAULT_PANEL_NODES}\n", command_text)
        self.assertIn("P 1\nT 0.15\nR 0.2\n\n\nPANE", command_text)
        self.assertIn("ITER\n300", command_text)
        self.assertNotIn("PLOP", command_text)
        self.assertTrue(result["input_panel_warning"])
        self.assertAlmostEqual(result["max_input_panel_angle_deg"], 45.2)
        self.assertEqual(result["panel_nodes"], DEFAULT_PANEL_NODES)

    def test_prepare_coords_exports_cadd_pane_current_airfoil(self):
        analyzer = XFOILAnalyzer(
            xfoil_path=str(Path("tools") / "xfoil.exe"),
            check_available=False,
        )
        x_upper = np.linspace(1.0, 0.0, 6)
        x_lower = np.linspace(0.2, 1.0, 5)
        coords = np.column_stack(
            [
                np.concatenate([x_upper, x_lower]),
                np.concatenate(
                    [
                        0.08 * np.sin(np.pi * x_upper),
                        -0.08 * np.sin(np.pi * x_lower),
                    ]
                ),
            ]
        )
        completed = subprocess.CompletedProcess(
            args=["xfoil"],
            returncode=0,
            stdout=(
                b"WARNING: Poor input coordinate distribution\n"
                b"Excessive panel angle 44.1 at i = 7\n"
            ),
            stderr=b"",
        )

        def fake_run(*args, **kwargs):
            command_text = kwargs["input"].decode()
            match = re.search(r"^PSAV\s+(.+)$", command_text, flags=re.MULTILINE)
            self.assertIsNotNone(match)
            output_path = Path(kwargs["cwd"]) / match.group(1).strip()
            np.savetxt(output_path, coords, fmt="%.10f")
            return completed

        with patch(
            "src.aerodynamics.xfoil_interface.subprocess.run",
            side_effect=fake_run,
        ) as run_mock:
            result = analyzer.prepare_coords(
                coords,
                input_cadd_angle_deg=10.0,
            )

        command_text = run_mock.call_args.kwargs["input"].decode()
        self.assertTrue(Path(run_mock.call_args.args[0][0]).is_absolute())
        self.assertIn("LOAD airfoil.dat\n", command_text)
        self.assertIn("GDES\nCADD 10 1 -0.1 1.1\n\nPPAR", command_text)
        self.assertIn(f"N {DEFAULT_PANEL_NODES}\n", command_text)
        self.assertIn("P 1\nT 0.15\nR 0.2\n\n\nPANE", command_text)
        self.assertIn("PSAV prepared_airfoil.dat\n", command_text)
        self.assertTrue(Path(run_mock.call_args.kwargs["cwd"]).is_absolute())
        self.assertNotIn("OPER", command_text)
        self.assertNotIn("VISC", command_text)
        self.assertTrue(result["input_panel_warning"])
        self.assertAlmostEqual(result["max_input_panel_angle_deg"], 44.1)
        self.assertEqual(result["panel_nodes"], DEFAULT_PANEL_NODES)
        np.testing.assert_allclose(result["coordinates"], coords, atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
