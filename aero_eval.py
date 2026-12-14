"""
Aerodynamic Evaluation Module (Legacy Wrapper, extended for coordinate-based airfoils).
"""

from __future__ import annotations

import numpy as np

from src.aerodynamics.aero_coefficients import (
    compute_coefficients,
    compute_coefficients_coords,
    get_solver,
)


def aero_score(m, p, t, alpha=4.0):
    cl, cd, ld = compute_coefficients(m, p, t, alpha=alpha)
    return cl, cd


def aero_score_multi(m, p, t, alphas=None):
    if alphas is None:
        alphas = [0, 2, 4, 6]
    cls, cds, lds = [], [], []
    solver = get_solver()
    for alpha in alphas:
        res = solver.analyze(m, p, t, alpha=alpha)
        cls.append(res.cl)
        cds.append(res.cd)
        lds.append(res.ld)
    return cls, cds, lds


def aero_score_coords(coords, alpha=4.0, reynolds=1e6, mach=0.0):
    cl, cd, ld = compute_coefficients_coords(coords, alpha=alpha, re=reynolds, mach=mach)
    return cl, cd


def aero_score_multi_coords(coords, alphas=None, reynolds=1e6, mach=0.0, return_metadata=False):
    if alphas is None:
        alphas = [0, 2, 4, 6]
    cls, cds, lds, metadata = [], [], [], []
    solver = get_solver()
    for alpha in alphas:
        res = solver.analyze_coords(coords, alpha=alpha, reynolds=reynolds, mach=mach)
        cls.append(res.cl)
        cds.append(res.cd)
        lds.append(res.ld)
        metadata.append(
            {
                "alpha": float(alpha),
                "source": str(res.source),
                "converged": bool(res.converged),
                "reynolds": float(res.reynolds),
                "mach": float(res.mach),
            }
        )
    if return_metadata:
        return cls, cds, lds, metadata
    return cls, cds, lds


def _naca4_geometry(m: float, p: float, t: float, num_points: int = 400):
    x = np.linspace(0.0, 1.0, int(num_points), dtype=float)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.clip(x, 0.0, None))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if m > 0.0 and 0.0 < p < 1.0:
        mask1 = x < p
        mask2 = ~mask1
        yc[mask1] = m / (p**2) * (2.0 * p * x[mask1] - x[mask1] ** 2)
        dyc_dx[mask1] = 2.0 * m / (p**2) * (p - x[mask1])
        yc[mask2] = m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x[mask2] - x[mask2] ** 2)
        dyc_dx[mask2] = 2.0 * m / ((1.0 - p) ** 2) * (p - x[mask2])
    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)
    return x, xu, yu, xl, yl


def _trapz_compat(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    if hasattr(np, "trapz"):
        return np.trapz(y, x)
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1]))


def airfoil_area_unit_chord(m: float, p: float, t: float, num_points: int = 400) -> float:
    x, xu, yu, xl, yl = _naca4_geometry(m, p, t, num_points=num_points)
    thickness = yu - yl
    area = _trapz_compat(thickness, x)
    return float(max(area, 0.0))


fake_aero_score = aero_score
