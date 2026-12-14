"""
Publication-Quality Plot Configuration

This module provides matplotlib configuration for conference/journal-quality plots.
Use before generating figures for papers, presentations, or portfolio.

Targets:
- AIAA Journal format
- IEEE conference papers
- Stanford ADL style
- 300 DPI publication standards
"""

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler


def configure_publication_plots(style='aiaa'):
    """Configure matplotlib for publication-quality plots."""

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9
    plt.rcParams['figure.titlesize'] = 13

    try:
        import subprocess
        subprocess.run(['latex', '--version'], capture_output=True, check=True)
        plt.rcParams['text.usetex'] = True
        plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
    except (subprocess.CalledProcessError, FileNotFoundError):
        plt.rcParams['text.usetex'] = False
        plt.rcParams['mathtext.fontset'] = 'stix'

    if style == 'aiaa':
        plt.rcParams['figure.figsize'] = (6.5, 4.5)
    elif style == 'ieee':
        plt.rcParams['figure.figsize'] = (3.5, 2.5)
    elif style == 'stanford':
        plt.rcParams['figure.figsize'] = (7, 5)
    else:
        plt.rcParams['figure.figsize'] = (6, 4)

    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['savefig.pad_inches'] = 0.05

    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['lines.markersize'] = 6
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['grid.linewidth'] = 0.5
    plt.rcParams['grid.alpha'] = 0.3

    plt.rcParams['legend.frameon'] = True
    plt.rcParams['legend.framealpha'] = 0.9
    plt.rcParams['legend.fancybox'] = False
    plt.rcParams['legend.edgecolor'] = 'black'

    colors = [
        '#0173B2',
        '#DE8F05',
        '#029E73',
        '#CC78BC',
        '#CA9161',
        '#949494',
        '#ECE133',
        '#56B4E9',
    ]
    plt.rcParams['axes.prop_cycle'] = cycler('color', colors)
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['figure.autolayout'] = True


def create_multi_panel_figure(nrows=2, ncols=2, figsize=None, style='aiaa'):
    configure_publication_plots(style)

    if figsize is None:
        if style == 'aiaa':
            figsize = (6.5, 2.5 * nrows)
        elif style == 'ieee':
            figsize = (3.5, 2.0 * nrows)
        else:
            figsize = (4 * ncols, 3 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)

    if nrows * ncols > 1:
        axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        for idx, ax in enumerate(axes_flat):
            label = chr(97 + idx)
            ax.text(-0.1, 1.05, f'({label})', transform=ax.transAxes, fontsize=11, fontweight='bold', va='top')

    return fig, axes


def save_publication_figure(fig, filename, formats=('pdf', 'png', 'eps')):
    import os

    directory = os.path.dirname(filename)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)

    for fmt in formats:
        output_path = f"{filename}.{fmt}"
        fig.savefig(output_path, format=fmt, dpi=300, bbox_inches='tight')


def plot_airfoil_comparison(baseline_coords, optimized_coords,
                            baseline_name='NACA 2412',
                            optimized_name='RL-Optimized'):
    configure_publication_plots('aiaa')

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(baseline_coords[:, 0], baseline_coords[:, 1], 'k--', linewidth=1.5, label=baseline_name)
    ax.plot(optimized_coords[:, 0], optimized_coords[:, 1], 'r-', linewidth=2, label=optimized_name)

    ax.set_xlabel('$x/c$')
    ax.set_ylabel('$y/c$')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    ax.set_title('Airfoil Geometry Comparison')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.15, 0.15)
    return fig


def plot_polar_comparison(alpha_baseline, cl_baseline, cd_baseline,
                          alpha_optimized, cl_optimized, cd_optimized,
                          baseline_name='NACA 2412',
                          optimized_name='RL-Optimized'):
    configure_publication_plots('aiaa')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3))

    ax1.plot(alpha_baseline, cl_baseline, 'ko-', linewidth=1.5, markersize=4, label=baseline_name)
    ax1.plot(alpha_optimized, cl_optimized, 'rs-', linewidth=2, markersize=5, label=optimized_name)
    ax1.set_xlabel(r'Angle of Attack $\alpha$ (deg)')
    ax1.set_ylabel(r'Lift Coefficient $C_l$')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_title('(a) Lift Curve')

    ax2.plot(cd_baseline, cl_baseline, 'ko-', linewidth=1.5, markersize=4, label=baseline_name)
    ax2.plot(cd_optimized, cl_optimized, 'rs-', linewidth=2, markersize=5, label=optimized_name)
    ax2.set_xlabel(r'Drag Coefficient $C_d$')
    ax2.set_ylabel(r'Lift Coefficient $C_l$')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_title('(b) Drag Polar')

    plt.tight_layout()
    return fig


def plot_optimization_history(iterations, rewards, ld_ratios):
    configure_publication_plots('aiaa')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 5))
    ax1.plot(iterations, rewards, linewidth=1.5)
    ax1.set_xlabel('Training Iteration')
    ax1.set_ylabel('Mean Reward')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('(a) RL Training Convergence')

    ax2.plot(iterations, ld_ratios, linewidth=1.5)
    ax2.set_xlabel('Training Iteration')
    ax2.set_ylabel('Lift-to-Drag Ratio $L/D$')
    ax2.grid(True, alpha=0.3)
    ax2.set_title('(b) Aerodynamic Performance')

    plt.tight_layout()
    return fig


def plot_aircraft_benchmark(aircraft_names, ld_baseline, ld_optimized):
    configure_publication_plots('aiaa')

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(aircraft_names))
    width = 0.35

    ax.bar(x - width / 2, ld_baseline, width, label='Baseline', color='#0173B2')
    ax.bar(x + width / 2, ld_optimized, width, label='RL-Optimized', color='#DE8F05')

    for i, (b, o) in enumerate(zip(ld_baseline, ld_optimized)):
        if b != 0:
            improvement = ((o - b) / b) * 100
            ax.text(i, max(b, o) + 0.5, f'+{improvement:.1f}%', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Aircraft')
    ax.set_ylabel('Cruise Lift-to-Drag Ratio $L/D$')
    ax.set_title('Aerodynamic Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(aircraft_names, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig


def _pretty_objective_name(key: str) -> str:
    mapping = {
        'ld_mean': 'Mean $L/D$',
        'manufacturing_score': 'Manufacturing Score',
        'gate_total': 'Gate Score',
        'gate_area': 'Area Gate',
        'gate_cl': '$C_l$ Gate',
        'cl_cruise': 'Cruise $C_l$',
        'cd_cruise': 'Cruise $C_d$',
        'area_error_rel': 'Relative Area Error',
        'cl_error_rel': 'Relative $C_l$ Error',
        'reward': 'Reward',
    }
    return mapping.get(key, key.replace('_', ' ').title())


def plot_pareto_front(
    pareto_points: list,
    baseline_point: dict = None,
    objectives: list = None,
    color_by: str | None = 'gate_total',
    title: str = 'Pareto Front',
    style: str = 'aiaa',
    connect_front: bool = True,
    annotate_baseline: bool = True,
):
    """
    Create a publication-quality Pareto front plot for the current two-objective setup.

    Defaults are adapted to the current environment:
        x-axis: ld_mean
        y-axis: manufacturing_score
        color: gate_total
    """
    if objectives is None:
        objectives = ['ld_mean', 'manufacturing_score']

    if len(objectives) != 2:
        raise ValueError('objectives must contain exactly two keys: [x_key, y_key]')
    if not pareto_points:
        raise ValueError('pareto_points is empty, nothing to plot')

    x_key, y_key = objectives

    configure_publication_plots(style)
    fig, ax = plt.subplots(figsize=(6.5, 5))

    required_keys = {x_key, y_key}
    if color_by is not None:
        required_keys.add(color_by)

    for idx, point in enumerate(pareto_points):
        missing = [k for k in required_keys if k not in point]
        if missing:
            raise KeyError(f'pareto_points[{idx}] is missing keys: {missing}')

    points_sorted = sorted(pareto_points, key=lambda p: (float(p[x_key]), float(p[y_key])))
    x_vals = np.array([float(p[x_key]) for p in points_sorted])
    y_vals = np.array([float(p[y_key]) for p in points_sorted])

    if color_by is not None:
        c_vals = np.array([float(p[color_by]) for p in points_sorted])
        scatter = ax.scatter(
            x_vals,
            y_vals,
            c=c_vals,
            cmap='viridis',
            s=52,
            alpha=0.85,
            edgecolors='k',
            linewidth=0.5,
            zorder=3,
            label='Pareto-optimal solutions',
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label(_pretty_objective_name(color_by))
    else:
        ax.scatter(
            x_vals,
            y_vals,
            s=52,
            alpha=0.85,
            edgecolors='k',
            linewidth=0.5,
            zorder=3,
            label='Pareto-optimal solutions',
        )

    if connect_front and len(points_sorted) >= 2:
        ax.plot(x_vals, y_vals, '-', linewidth=1.2, alpha=0.8, zorder=2, label='Pareto front envelope')

    if baseline_point is not None:
        if x_key not in baseline_point or y_key not in baseline_point:
            raise KeyError(f'baseline_point must contain {x_key!r} and {y_key!r}')
        bx = float(baseline_point[x_key])
        by = float(baseline_point[y_key])
        ax.scatter(
            bx,
            by,
            c='red',
            marker='*',
            s=220,
            label='Baseline',
            edgecolors='k',
            linewidth=1.0,
            zorder=4,
        )
        if annotate_baseline:
            ax.annotate('Baseline', (bx, by), textcoords='offset points', xytext=(8, 8), fontsize=9)

    ax.set_xlabel(_pretty_objective_name(x_key))
    ax.set_ylabel(_pretty_objective_name(y_key))
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    return fig
