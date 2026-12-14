"""
XFOIL Interface - Production Grade (extended with coordinate-based analysis)

This version preserves the original NACA-parameter workflow and adds
`analyze_coords(...)` so arbitrary airfoil coordinates (e.g. CST-generated)
can be evaluated directly with XFOIL.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np


class XFOILUnavailableError(RuntimeError):
    """Raised when the XFOIL executable cannot be launched or becomes unavailable."""


class XFOILExecutionError(RuntimeError):
    """Raised when XFOIL launches but exits abnormally."""


DEFAULT_PANEL_NODES = 200
DEFAULT_PANEL_BUNCHING = 1.0
DEFAULT_TE_LE_PANEL_DENSITY_RATIO = 0.15
DEFAULT_REFINED_AREA_LE_PANEL_DENSITY_RATIO = 0.20
DEFAULT_MAX_ITERATIONS = 300

_EXCESSIVE_PANEL_ANGLE_RE = re.compile(
    r"Excessive\s+panel\s+angle\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+))",
    flags=re.IGNORECASE,
)


def _configure_windows_error_mode() -> None:
    """Prevent child-process crash dialogs from blocking unattended runs."""

    if os.name != "nt":
        return
    sem_fail_critical_errors = 0x0001
    sem_no_gp_fault_error_box = 0x0002
    sem_no_open_file_error_box = 0x8000
    desired = (
        sem_fail_critical_errors
        | sem_no_gp_fault_error_box
        | sem_no_open_file_error_box
    )
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        current = int(kernel32.GetErrorMode())
    except AttributeError:
        current = 0
    kernel32.SetErrorMode(current | desired)


def _subprocess_platform_kwargs() -> Dict[str, int]:
    if os.name == "nt":
        return {"creationflags": int(subprocess.CREATE_NO_WINDOW)}
    return {}


def _format_process_exit(returncode: int) -> str:
    code = int(returncode)
    if os.name == "nt":
        return f"{code} (0x{code & 0xFFFFFFFF:08X})"
    return str(code)


def _raise_for_xfoil_returncode(returncode: int) -> None:
    if int(returncode) != 0:
        raise XFOILExecutionError(
            "XFOIL exited abnormally with code "
            f"{_format_process_exit(returncode)}"
        )


def _decode_process_output(completed: subprocess.CompletedProcess) -> str:
    chunks: list[str] = []
    for stream in (completed.stdout, completed.stderr):
        if isinstance(stream, bytes):
            chunks.append(stream.decode(errors="replace"))
        elif stream:
            chunks.append(str(stream))
    return "\n".join(chunks)


def _parse_xfoil_diagnostics(output: str) -> Dict[str, object]:
    match = _EXCESSIVE_PANEL_ANGLE_RE.search(output)
    angle = float(match.group(1)) if match else None
    warning = "poor input coordinate distribution" in output.lower()
    return {
        "input_panel_warning": bool(warning),
        "max_input_panel_angle_deg": angle,
    }


def _diagnostic_suffix(diagnostics: Dict[str, object]) -> str:
    angle = diagnostics.get("max_input_panel_angle_deg")
    angle_text = "unknown" if angle is None else f"{float(angle):.1f} deg"
    return (
        f"input_panel_warning={bool(diagnostics.get('input_panel_warning'))}, "
        f"max_input_panel_angle={angle_text}"
    )


def _ensure_te_to_upper_le_lower(coords: np.ndarray) -> np.ndarray:
    """Return coordinates ordered TE(upper) -> LE -> TE(lower) for XFOIL LOAD."""
    arr = np.asarray(coords, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("coords must be an (N, 2) array")
    if len(arr) < 10:
        raise ValueError("coords must contain at least 10 points")

    # Keep both trailing-edge endpoints even when they coincide.  Removing the
    # lower-surface endpoint leaves the contour terminating one panel upstream;
    # for cambered airfoils this can create a reversed apparent trailing-edge
    # gap and make XFOIL stall during paneling or viscous iteration.

    # Split by leading-edge index (minimum x).
    le_idx = int(np.argmin(arr[:, 0]))
    upper = arr[: le_idx + 1]
    lower = arr[le_idx:]

    # Heuristic: if first point is not near TE, reorder from an open upper/lower pair.
    if not (upper[0, 0] > 0.8 and lower[-1, 0] > 0.8):
        x = arr[:, 0]
        y = arr[:, 1]
        sort_idx = np.argsort(x)
        xs = x[sort_idx]
        ys = y[sort_idx]
        # Build simple upper/lower split by duplicate x buckets.
        uniq = np.unique(np.round(xs, 8))
        xu, yu, xl, yl = [], [], [], []
        for ux in uniq:
            mask = np.isclose(xs, ux, atol=1e-8)
            yv = ys[mask]
            xu.append(float(ux)); yu.append(float(np.max(yv)))
            xl.append(float(ux)); yl.append(float(np.min(yv)))
        upper = np.column_stack([xu, yu])[::-1]
        lower = np.column_stack([xl, yl])[1:]
        arr = np.vstack([upper, lower])
        return arr

    return arr


def _read_xfoil_coordinate_file(filename: str) -> np.ndarray:
    """Read a coordinate file written by XFOIL ``SAVE``/``PSAV``.

    XFOIL builds in circulation write either plain numeric rows or a labelled
    first line, and some Fortran runtimes use ``D`` exponents. Parse only the
    first two numeric fields so that a harmless label or trailing columns do
    not make an otherwise valid export unreadable.
    """

    rows: list[tuple[float, float]] = []
    with open(filename, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            fields = line.replace(",", " ").split()
            if len(fields) < 2:
                continue
            try:
                x = float(fields[0].replace("D", "E").replace("d", "e"))
                y = float(fields[1].replace("D", "E").replace("d", "e"))
            except ValueError:
                continue
            if np.isfinite(x) and np.isfinite(y):
                rows.append((x, y))

    if len(rows) < 10:
        raise ValueError(
            f"only {len(rows)} numeric coordinate rows were found"
        )
    return _ensure_te_to_upper_le_lower(np.asarray(rows, dtype=float))


def _coords_to_equivalent_mpt(coords: np.ndarray) -> Tuple[float, float, float]:
    """Estimate equivalent NACA-like (m, p, t) from arbitrary airfoil coordinates."""
    arr = _ensure_te_to_upper_le_lower(coords)
    le_idx = int(np.argmin(arr[:, 0]))
    upper = arr[: le_idx + 1][::-1]  # LE->TE in ascending x-ish
    lower = arr[le_idx:]

    # Interpolate upper/lower onto common x grid.
    xg = np.linspace(0.0, 1.0, 301)
    xu, yu = upper[:, 0], upper[:, 1]
    xl, yl = lower[:, 0], lower[:, 1]

    # Guard against slight non-monotonicity.
    u_idx = np.argsort(xu)
    l_idx = np.argsort(xl)
    xu, yu = xu[u_idx], yu[u_idx]
    xl, yl = xl[l_idx], yl[l_idx]

    yu_i = np.interp(xg, xu, yu)
    yl_i = np.interp(xg, xl, yl)
    yc = 0.5 * (yu_i + yl_i)
    thickness = yu_i - yl_i

    t = float(np.max(thickness))
    m = float(np.max(yc))
    p = float(xg[int(np.argmax(yc))]) if m > 1e-10 else 0.4

    t = float(np.clip(t, 0.01, 0.40))
    m = float(np.clip(m, 0.0, 0.20))
    p = float(np.clip(p, 0.05, 0.95))
    return m, p, t


class XFOILAnalyzer:
    """
    XFOIL CFD analyzer for airfoil performance.

    Features:
    - Automatic XFOIL detection
    - Explicit, opt-in surrogate fallback for development only
    - Polar sweep capability
    - Coordinate-based analysis for arbitrary airfoils
    """

    def __init__(
        self,
        xfoil_path: str = "xfoil",
        timeout: int = 30,
        allow_surrogate: bool = False,
        *,
        check_available: bool = True,
        panel_nodes: int = DEFAULT_PANEL_NODES,
        panel_bunching: float = DEFAULT_PANEL_BUNCHING,
        te_le_panel_density_ratio: float = DEFAULT_TE_LE_PANEL_DENSITY_RATIO,
        refined_area_le_panel_density_ratio: float = DEFAULT_REFINED_AREA_LE_PANEL_DENSITY_RATIO,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ):
        if int(panel_nodes) < 40:
            raise ValueError("panel_nodes must be at least 40")
        if float(panel_bunching) < 0.0:
            raise ValueError("panel_bunching must be non-negative")
        if float(te_le_panel_density_ratio) <= 0.0:
            raise ValueError("te_le_panel_density_ratio must be positive")
        if float(refined_area_le_panel_density_ratio) <= 0.0:
            raise ValueError("refined_area_le_panel_density_ratio must be positive")
        if int(max_iterations) < 1:
            raise ValueError("max_iterations must be positive")
        self.xfoil_path = xfoil_path
        self.timeout = timeout
        self.allow_surrogate = bool(allow_surrogate)
        self.panel_nodes = int(panel_nodes)
        self.panel_bunching = float(panel_bunching)
        self.te_le_panel_density_ratio = float(te_le_panel_density_ratio)
        self.refined_area_le_panel_density_ratio = float(
            refined_area_le_panel_density_ratio
        )
        self.max_iterations = int(max_iterations)
        self.availability_error = ""
        _configure_windows_error_mode()
        self.available = self._check_available() if check_available else True

    def _check_available(self) -> bool:
        try:
            completed = subprocess.run(
                [self.xfoil_path],
                input=b"QUIT\n",
                capture_output=True,
                timeout=5,
                **_subprocess_platform_kwargs(),
            )
            _raise_for_xfoil_returncode(completed.returncode)
            return True
        except Exception as exc:
            self.availability_error = f"{type(exc).__name__}: {exc}"
            return False

    def _unavailable_error(self) -> XFOILUnavailableError:
        detail = (
            f" Availability check failed with {self.availability_error}."
            if self.availability_error
            else ""
        )
        return XFOILUnavailableError(
            "XFOIL is unavailable and surrogate fallback is disabled."
            + detail
        )

    def analyze(
        self,
        m: float,
        p: float,
        t: float,
        alpha: float = 4.0,
        reynolds: float = 1e6,
        mach: float = 0.0,
        ncrit: float = 9.0,
    ) -> Dict:
        """Analyze a NACA airfoil parameterized by (m, p, t)."""
        if self.available:
            return self._run_xfoil_naca(m, p, t, alpha, reynolds, mach, ncrit)
        if self.allow_surrogate:
            return self._surrogate(m, p, t, alpha, reynolds)
        raise self._unavailable_error()

    def analyze_coords(
        self,
        coords: np.ndarray,
        alpha: float = 4.0,
        reynolds: float = 1e6,
        mach: float = 0.0,
        ncrit: float = 9.0,
        *,
        input_cadd_angle_deg: Optional[float] = None,
    ) -> Dict:
        """Analyze arbitrary airfoil coordinates with XFOIL LOAD or surrogate fallback."""
        coords = _ensure_te_to_upper_le_lower(coords)
        if self.available:
            return self._run_xfoil_coords(
                coords,
                alpha,
                reynolds,
                mach,
                ncrit,
                input_cadd_angle_deg=input_cadd_angle_deg,
            )
        if self.allow_surrogate:
            m, p, t = _coords_to_equivalent_mpt(coords)
            result = self._surrogate(m, p, t, alpha, reynolds)
            result["source"] = "surrogate(coords)"
            return result
        raise self._unavailable_error()

    def prepare_coords(
        self,
        coords: np.ndarray,
        *,
        input_cadd_angle_deg: Optional[float] = None,
    ) -> Dict:
        """Return the current-airfoil coordinates produced by XFOIL paneling.

        The input is loaded into XFOIL, optionally repaired with ``GDES/CADD``,
        repaneled with the analyzer's frozen ``PPAR`` settings, and exported
        with ``PSAV``.  The returned coordinates are therefore the exact
        current-airfoil geometry used as the source reference in matched
        representation audits.

        Unlike aerodynamic analysis, geometry preparation has no meaningful
        surrogate fallback.  An unavailable or failed XFOIL process therefore
        always raises an exception.
        """

        coords = _ensure_te_to_upper_le_lower(coords)
        if not self.available:
            raise self._unavailable_error()
        return self._run_xfoil_prepare_coords(
            coords,
            input_cadd_angle_deg=input_cadd_angle_deg,
        )

    def _run_xfoil_naca(self, m, p, t, alpha, reynolds, mach, ncrit=9.0) -> Dict:
        m_int = int(round(m * 100))
        p_int = int(round(p * 10))
        t_int = int(round(t * 100))
        naca = f"{m_int}{p_int}{t_int:02d}"

        with tempfile.TemporaryDirectory() as tmpdir:
            polar_file = os.path.join(tmpdir, "polar.txt")
            commands = f"""
NACA {naca}
PPAR
N {self.panel_nodes}
P {self.panel_bunching:.6g}
T {self.te_le_panel_density_ratio:.6g}
R {self.refined_area_le_panel_density_ratio:.6g}


PANE
OPER
VISC {reynolds:.0f}
MACH {mach}
VPAR
N {float(ncrit):.6g}

ITER
{self.max_iterations}
PACC
{polar_file}

ALFA {alpha}

QUIT
"""
            try:
                completed = subprocess.run(
                    [self.xfoil_path],
                    input=commands.encode(),
                    capture_output=True,
                    timeout=self.timeout,
                    **_subprocess_platform_kwargs(),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                if self.allow_surrogate:
                    return self._surrogate(m, p, t, alpha, reynolds)
                raise XFOILUnavailableError(
                    f"XFOIL process launch or execution failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            _raise_for_xfoil_returncode(completed.returncode)
            diagnostics = _parse_xfoil_diagnostics(
                _decode_process_output(completed)
            )
            try:
                result = self._parse_polar(polar_file, alpha)
                result.update(diagnostics)
                result["panel_nodes"] = self.panel_nodes
                return result
            except Exception as exc:
                if self.allow_surrogate:
                    return self._surrogate(m, p, t, alpha, reynolds)
                raise ValueError(
                    f"{exc}; {_diagnostic_suffix(diagnostics)}"
                ) from exc

    def _run_xfoil_coords(
        self,
        coords: np.ndarray,
        alpha: float,
        reynolds: float,
        mach: float,
        ncrit: float = 9.0,
        *,
        input_cadd_angle_deg: Optional[float] = None,
    ) -> Dict:
        if input_cadd_angle_deg is not None and float(input_cadd_angle_deg) <= 0.0:
            raise ValueError("input_cadd_angle_deg must be positive when provided")
        with tempfile.TemporaryDirectory() as tmpdir:
            coord_file = os.path.join(tmpdir, "airfoil.dat")
            polar_file = os.path.join(tmpdir, "polar.txt")

            with open(coord_file, "w", encoding="utf-8") as f:
                f.write("CST_AIRFOIL\n")
                for x, y in coords:
                    f.write(f"{x:.10f} {y:.10f}\n")

            cadd_commands = ""
            if input_cadd_angle_deg is not None:
                cadd_commands = f"""GDES
CADD {float(input_cadd_angle_deg):.6g} 1 -0.1 1.1

"""

            commands = f"""
LOAD {coord_file}
CST_AIRFOIL
{cadd_commands}PPAR
N {self.panel_nodes}
P {self.panel_bunching:.6g}
T {self.te_le_panel_density_ratio:.6g}
R {self.refined_area_le_panel_density_ratio:.6g}


PANE
OPER
VISC {reynolds:.0f}
MACH {mach}
VPAR
N {float(ncrit):.6g}

ITER
{self.max_iterations}
PACC
{polar_file}

ALFA {alpha}

QUIT
"""
            try:
                completed = subprocess.run(
                    [self.xfoil_path],
                    input=commands.encode(),
                    capture_output=True,
                    timeout=self.timeout,
                    **_subprocess_platform_kwargs(),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                if self.allow_surrogate:
                    m, p, t = _coords_to_equivalent_mpt(coords)
                    result = self._surrogate(m, p, t, alpha, reynolds)
                    result["source"] = "surrogate(coords)"
                    return result
                raise XFOILUnavailableError(
                    f"XFOIL process launch or execution failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            _raise_for_xfoil_returncode(completed.returncode)
            diagnostics = _parse_xfoil_diagnostics(
                _decode_process_output(completed)
            )
            try:
                result = self._parse_polar(polar_file, alpha)
                result["source"] = "XFOIL(coords)"
                result.update(diagnostics)
                result["panel_nodes"] = self.panel_nodes
                result["input_cadd_angle_deg"] = input_cadd_angle_deg
                return result
            except Exception as exc:
                if self.allow_surrogate:
                    m, p, t = _coords_to_equivalent_mpt(coords)
                    result = self._surrogate(m, p, t, alpha, reynolds)
                    result["source"] = "surrogate(coords)"
                    return result
                raise ValueError(
                    f"{exc}; {_diagnostic_suffix(diagnostics)}"
                ) from exc

    def _run_xfoil_prepare_coords(
        self,
        coords: np.ndarray,
        *,
        input_cadd_angle_deg: Optional[float] = None,
    ) -> Dict:
        if input_cadd_angle_deg is not None and float(input_cadd_angle_deg) <= 0.0:
            raise ValueError("input_cadd_angle_deg must be positive when provided")

        xfoil_executable = self.xfoil_path
        if os.path.dirname(xfoil_executable):
            # ``cwd`` below is intentionally changed to the temporary export
            # directory, so a caller-supplied path such as ``.\\xfoil.exe``
            # must first be anchored to the original process directory.
            xfoil_executable = os.path.abspath(xfoil_executable)

        with tempfile.TemporaryDirectory() as tmpdir:
            coord_file = os.path.join(tmpdir, "airfoil.dat")
            prepared_file = os.path.join(tmpdir, "prepared_airfoil.dat")
            # Use short filenames inside the temporary working directory for
            # XFOIL commands. Several Windows/Fortran XFOIL builds silently
            # fail to create SAVE/PSAV output when given a long absolute path.
            coord_command_file = os.path.basename(coord_file)
            prepared_command_file = os.path.basename(prepared_file)

            with open(coord_file, "w", encoding="utf-8") as f:
                f.write("SOURCE_AIRFOIL\n")
                for x, y in coords:
                    f.write(f"{x:.10f} {y:.10f}\n")

            cadd_commands = ""
            if input_cadd_angle_deg is not None:
                cadd_commands = f"""GDES
CADD {float(input_cadd_angle_deg):.6g} 1 -0.1 1.1

"""

            commands = f"""
LOAD {coord_command_file}
SOURCE_AIRFOIL
{cadd_commands}PPAR
N {self.panel_nodes}
P {self.panel_bunching:.6g}
T {self.te_le_panel_density_ratio:.6g}
R {self.refined_area_le_panel_density_ratio:.6g}


PANE
PSAV {prepared_command_file}
QUIT
"""
            try:
                completed = subprocess.run(
                    [xfoil_executable],
                    input=commands.encode(),
                    capture_output=True,
                    timeout=self.timeout,
                    cwd=tmpdir,
                    **_subprocess_platform_kwargs(),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise XFOILUnavailableError(
                    "XFOIL coordinate preparation failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            _raise_for_xfoil_returncode(completed.returncode)
            process_output = _decode_process_output(completed)
            diagnostics = _parse_xfoil_diagnostics(process_output)
            try:
                prepared = _read_xfoil_coordinate_file(prepared_file)
            except Exception as exc:
                export_exists = os.path.exists(prepared_file)
                export_bytes = (
                    os.path.getsize(prepared_file) if export_exists else 0
                )
                output_lines = [
                    line.strip()
                    for line in process_output.splitlines()
                    if line.strip()
                ]
                output_tail = " | ".join(output_lines[-12:]) or "<empty>"
                raise ValueError(
                    "XFOIL did not export readable prepared coordinates "
                    f"({type(exc).__name__}: {exc}); "
                    f"export_exists={export_exists}, "
                    f"export_bytes={export_bytes}; "
                    f"{_diagnostic_suffix(diagnostics)}; "
                    f"output_tail={output_tail}"
                ) from exc

            return {
                "coordinates": prepared,
                "panel_nodes": self.panel_nodes,
                "input_cadd_angle_deg": input_cadd_angle_deg,
                **diagnostics,
            }

    def _parse_polar(self, filename: str, alpha: float) -> Dict:
        try:
            if not os.path.exists(filename):
                raise FileNotFoundError
            with open(filename, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            for line in lines:
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        a = float(parts[0])
                        if abs(a - alpha) < 0.15:
                            cl = float(parts[1])
                            cd = float(parts[2])
                            cm = float(parts[4]) if len(parts) > 4 else 0.0
                            return {
                                "Cl": cl,
                                "Cd": cd,
                                "Cm": cm,
                                "L/D": cl / (cd + 1e-8),
                                "source": "XFOIL",
                                "converged": True,
                            }
                    except ValueError:
                        continue
            raise ValueError("No valid data found")
        except Exception:
            if self.allow_surrogate:
                return self._surrogate(0.02, 0.4, 0.12, alpha, 1e6)
            raise

    def _surrogate(self, m: float, p: float, t: float, alpha: float, reynolds: float) -> Dict:
        cl_alpha = 2 * np.pi * (1 + 0.77 * t)
        alpha_zl = -1.15 * m * 100
        cl = cl_alpha * np.radians(alpha - alpha_zl)
        if alpha > 10 + 4 * t / max(0.12, 1e-8):
            cl *= np.exp(-0.15 * (alpha - 10 - 4 * t / max(0.12, 1e-8)))
        cl = np.clip(cl, -0.5, 1.8)

        cf = 0.074 / (reynolds ** 0.2)
        cd = 2 * cf * (1 + 2 * t + 60 * t**4)
        cd += cl**2 / (np.pi * 6 * 0.95)
        cd += 0.001 * (m / 0.01) ** 2
        cd = max(cd, 0.005)
        cm = -0.025 - 0.1 * m
        return {
            "Cl": float(cl),
            "Cd": float(cd),
            "Cm": float(cm),
            "L/D": float(cl / cd),
            "source": "surrogate",
            "converged": True,
        }

    def polar_sweep(self, m: float, p: float, t: float, alphas: Optional[List[float]] = None, reynolds: float = 1e6) -> Dict[str, List]:
        if alphas is None:
            alphas = list(np.arange(-4, 16, 1))
        results = {"alpha": [], "Cl": [], "Cd": [], "L/D": [], "source": []}
        for alpha in alphas:
            data = self.analyze(m, p, t, alpha, reynolds)
            results["alpha"].append(alpha)
            results["Cl"].append(data["Cl"])
            results["Cd"].append(data["Cd"])
            results["L/D"].append(data["L/D"])
            results["source"].append(data["source"])
        return results


_analyzer: Optional[XFOILAnalyzer] = None


def get_analyzer() -> XFOILAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = XFOILAnalyzer()
    return _analyzer


def quick_analysis(m, p, t, alpha=4.0, re=1e6):
    analyzer = get_analyzer()
    result = analyzer.analyze(m, p, t, alpha, re)
    return result["Cl"], result["Cd"], result["L/D"]


if __name__ == "__main__":
    analyzer = XFOILAnalyzer()
    print(f"XFOIL available: {analyzer.available}")
    result = analyzer.analyze(0.02, 0.4, 0.12, alpha=4.0)
    print(result)
