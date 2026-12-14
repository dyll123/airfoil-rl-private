"""
Aerodynamic Coefficients Module (extended with coordinate-based interfaces).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AeroCoefficients:
    cl: float
    cd: float
    cm: float
    ld: float
    alpha: float
    reynolds: float
    mach: float
    source: str
    converged: bool


class AeroSolver:
    """Unified aerodynamic solver interface supporting both NACA params and coordinates."""

    def __init__(self, preferred_solver: str = "xfoil", allow_surrogate: bool = False):
        self.preferred = preferred_solver
        self.allow_surrogate = bool(allow_surrogate)
        self.solvers = self._detect_solvers()

    def _detect_solvers(self) -> Dict[str, bool]:
        return {
            "xfoil": self._check_xfoil(),
            "su2": self._check_su2(),
            "pinn": True,
            "surrogate": True,
        }

    def _check_xfoil(self) -> bool:
        try:
            from src.aerodynamics.xfoil_interface import XFOILAnalyzer

            return bool(
                XFOILAnalyzer(
                    xfoil_path=os.environ.get("XFOIL_PATH", "xfoil"),
                    timeout=2,
                    check_available=True,
                ).available
            )
        except Exception:
            return False

    def _check_su2(self) -> bool:
        try:
            import subprocess
            subprocess.run(["SU2_CFD", "--help"], capture_output=True, timeout=2)
            return True
        except Exception:
            return False

    def _select_solver(self) -> str:
        if self.preferred != "auto":
            if self.solvers.get(self.preferred, False):
                return self.preferred
            if not self.allow_surrogate:
                raise RuntimeError(
                    f"Required aerodynamic solver '{self.preferred}' is unavailable. "
                    "Surrogate fallback is disabled for reproducible experiments."
                )
        for solver in ["xfoil", "su2", "pinn", "surrogate"]:
            if self.solvers.get(solver, False):
                if solver in {"pinn", "surrogate"} and not self.allow_surrogate:
                    continue
                return solver
        raise RuntimeError("No permitted aerodynamic solver is available")

    def analyze(
        self,
        m: float,
        p: float,
        t: float,
        alpha: float = 4.0,
        reynolds: float = 1e6,
        mach: float = 0.0,
    ) -> AeroCoefficients:
        solver = self._select_solver()
        if solver == "xfoil":
            return self._run_xfoil(m, p, t, alpha, reynolds, mach)
        if solver == "su2":
            return self._run_su2(m, p, t, alpha, reynolds, mach)
        if solver == "pinn":
            return self._run_pinn(m, p, t, alpha, reynolds)
        return self._run_surrogate(m, p, t, alpha, reynolds)

    def analyze_coords(
        self,
        coords: np.ndarray,
        alpha: float = 4.0,
        reynolds: float = 1e6,
        mach: float = 0.0,
    ) -> AeroCoefficients:
        solver = self._select_solver()
        if solver == "xfoil":
            return self._run_xfoil_coords(coords, alpha, reynolds, mach)
        if solver == "su2":
            return self._run_su2_coords(coords, alpha, reynolds, mach)
        # PINN model is parameter-based only, so fall back to equivalent-geometry surrogate.
        return self._run_surrogate_from_coords(coords, alpha, reynolds)

    def _coords_to_equivalent_mpt(self, coords: np.ndarray) -> Tuple[float, float, float]:
        arr = np.asarray(coords, dtype=float)
        if np.linalg.norm(arr[0] - arr[-1]) < 1e-10:
            arr = arr[:-1]
        le_idx = int(np.argmin(arr[:, 0]))
        upper = arr[: le_idx + 1][::-1]
        lower = arr[le_idx:]
        xg = np.linspace(0.0, 1.0, 301)
        xu, yu = upper[:, 0], upper[:, 1]
        xl, yl = lower[:, 0], lower[:, 1]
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
        return float(np.clip(m, 0.0, 0.20)), float(np.clip(p, 0.05, 0.95)), float(np.clip(t, 0.01, 0.40))

    def _run_xfoil(self, m, p, t, alpha, reynolds, mach) -> AeroCoefficients:
        try:
            from src.aerodynamics.xfoil_interface import XFOILAnalyzer
            # AeroSolver already verified XFOIL when it was constructed.  Do
            # not launch a second probe process before every real evaluation;
            # long PPO runs otherwise double their process-launch count and a
            # transient probe failure is misreported as a geometry failure.
            analyzer = XFOILAnalyzer(
                xfoil_path=os.environ.get("XFOIL_PATH", "xfoil"),
                check_available=False,
            )
            result = analyzer.analyze(m, p, t, alpha, reynolds, mach)
            return AeroCoefficients(
                cl=result["Cl"],
                cd=result["Cd"],
                cm=result.get("Cm", 0.0),
                ld=result["L/D"],
                alpha=alpha,
                reynolds=reynolds,
                mach=mach,
                source=result.get("source", "xfoil"),
                converged=result.get("converged", True),
            )
        except Exception:
            if self.allow_surrogate:
                return self._run_surrogate(m, p, t, alpha, reynolds)
            raise

    def _run_xfoil_coords(self, coords, alpha, reynolds, mach) -> AeroCoefficients:
        try:
            from src.aerodynamics.xfoil_interface import XFOILAnalyzer
            analyzer = XFOILAnalyzer(
                xfoil_path=os.environ.get("XFOIL_PATH", "xfoil"),
                check_available=False,
            )
            result = analyzer.analyze_coords(coords, alpha, reynolds, mach)
            return AeroCoefficients(
                cl=result["Cl"],
                cd=result["Cd"],
                cm=result.get("Cm", 0.0),
                ld=result["L/D"],
                alpha=alpha,
                reynolds=reynolds,
                mach=mach,
                source=result.get("source", "xfoil(coords)"),
                converged=result.get("converged", True),
            )
        except Exception:
            if self.allow_surrogate:
                return self._run_surrogate_from_coords(coords, alpha, reynolds)
            raise

    def _run_su2(self, m, p, t, alpha, reynolds, mach) -> AeroCoefficients:
        try:
            from src.aerodynamics.su2_interface import SU2Config, SU2Interface
            from src.aerodynamics.airfoil_gen import naca4
            su2 = SU2Interface()
            xu, yu, xl, yl = naca4(m, p, t)
            coords = np.column_stack([
                np.concatenate([xu[::-1], xl[1:]]),
                np.concatenate([yu[::-1], yl[1:]]),
            ])
            result = su2.run_analysis(coords, SU2Config(mach=mach, reynolds=reynolds, alpha=alpha))
            return AeroCoefficients(
                cl=result["cl"],
                cd=result["cd"],
                cm=result["cm"],
                ld=result["ld"],
                alpha=alpha,
                reynolds=reynolds,
                mach=mach,
                source=result.get("source", "su2"),
                converged=result.get("converged", True),
            )
        except Exception:
            return self._run_surrogate(m, p, t, alpha, reynolds)

    def _run_su2_coords(self, coords, alpha, reynolds, mach) -> AeroCoefficients:
        try:
            from src.aerodynamics.su2_interface import SU2Config, SU2Interface
            su2 = SU2Interface()
            result = su2.run_analysis(coords, SU2Config(mach=mach, reynolds=reynolds, alpha=alpha))
            return AeroCoefficients(
                cl=result["cl"],
                cd=result["cd"],
                cm=result["cm"],
                ld=result["ld"],
                alpha=alpha,
                reynolds=reynolds,
                mach=mach,
                source=result.get("source", "su2(coords)"),
                converged=result.get("converged", True),
            )
        except Exception:
            return self._run_surrogate_from_coords(coords, alpha, reynolds)

    def _run_pinn(self, m, p, t, alpha, reynolds) -> AeroCoefficients:
        try:
            from src.aerodynamics.pinn_surrogate import get_pretrained_pinn
            pinn = get_pretrained_pinn()
            cl, cd, ld = pinn.predict(m, p, t, alpha, reynolds)
            return AeroCoefficients(
                cl=cl,
                cd=cd,
                cm=-0.025 - 0.1 * m,
                ld=ld,
                alpha=alpha,
                reynolds=reynolds,
                mach=0.0,
                source="pinn",
                converged=True,
            )
        except Exception:
            return self._run_surrogate(m, p, t, alpha, reynolds)

    def _run_surrogate(self, m, p, t, alpha, reynolds) -> AeroCoefficients:
        cl_alpha = 2 * np.pi * (1 + 0.77 * t)
        alpha_zl = -1.15 * m * 100
        cl = cl_alpha * np.radians(alpha - alpha_zl)
        cl = np.clip(cl, -0.5, 1.8)
        cf = 0.074 / (reynolds ** 0.2)
        cd = 2 * cf * (1 + 2 * t + 60 * t**4)
        cd += cl**2 / (np.pi * 6 * 0.95)
        cd = max(cd, 0.005)
        return AeroCoefficients(
            cl=float(cl),
            cd=float(cd),
            cm=-0.025 - 0.1 * m,
            ld=float(cl / cd),
            alpha=alpha,
            reynolds=reynolds,
            mach=0.0,
            source="surrogate",
            converged=True,
        )

    def _run_surrogate_from_coords(self, coords, alpha, reynolds) -> AeroCoefficients:
        m, p, t = self._coords_to_equivalent_mpt(coords)
        result = self._run_surrogate(m, p, t, alpha, reynolds)
        result.source = "surrogate(coords)"
        return result

    def polar_sweep(self, m: float, p: float, t: float, alphas: Optional[List[float]] = None, reynolds: float = 1e6) -> List[AeroCoefficients]:
        if alphas is None:
            alphas = list(np.arange(-4, 16, 1))
        return [self.analyze(m, p, t, a, reynolds) for a in alphas]

    def polar_sweep_coords(self, coords: np.ndarray, alphas: Optional[List[float]] = None, reynolds: float = 1e6, mach: float = 0.0) -> List[AeroCoefficients]:
        if alphas is None:
            alphas = list(np.arange(-4, 16, 1))
        return [self.analyze_coords(coords, a, reynolds, mach) for a in alphas]


_solver: Optional[AeroSolver] = None


def get_solver() -> AeroSolver:
    global _solver
    if _solver is None:
        _solver = AeroSolver(preferred_solver="xfoil", allow_surrogate=False)
    return _solver


def configure_solver(preferred_solver: str = "xfoil", allow_surrogate: bool = False) -> AeroSolver:
    """Configure the global solver; formal experiments must disable fallback."""
    global _solver
    _solver = AeroSolver(preferred_solver=preferred_solver, allow_surrogate=allow_surrogate)
    return _solver


def compute_coefficients(m, p, t, alpha=4.0, re=1e6) -> Tuple[float, float, float]:
    result = get_solver().analyze(m, p, t, alpha, re)
    return result.cl, result.cd, result.ld


def compute_coefficients_coords(coords, alpha=4.0, re=1e6, mach=0.0) -> Tuple[float, float, float]:
    result = get_solver().analyze_coords(coords, alpha, re, mach)
    return result.cl, result.cd, result.ld
