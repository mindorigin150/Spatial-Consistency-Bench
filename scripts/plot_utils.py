"""
Utility functions for plotting.
Handles auto-discovery of models/benchmarks/run-modes, styling, and
reusable chart helpers.

Data layout assumed:
    data/results/<model_name>/<benchmark>_<run_mode>.json

Each JSON has:
    { "benchmark": str, "model": str, "tasks": {...}, "overall": {"avg_score": float} }
"""
import json
import os
import re
import glob
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'data', 'results')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'data', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────
# Display-name registries (optional beautifiers)
# Unknown names pass through unchanged.
# ──────────────────────────────────────────────────────────────
_MODEL_DISPLAY = {
    'BAGEL-7B-MoT': 'BAGEL-7B-MoT',
    'bagel_co3d_v5_3000': 'BAGEL-CO3D-v5',
    'bagel_co3d_v5.1_3000': 'BAGEL-CO3D-v5.1',
}

_BENCH_DISPLAY = {
    'crosspoint': 'CrossPoint',
    'mindcube': 'MindCube',
    'mmsi_bench': 'MMSI-Bench',
}

_RUN_MODE_DISPLAY = {
    'qa': 'QA',
    'text_cot': 'Text-CoT',
    'interleaved_cot': 'Interleaved-CoT',
}

# ──────────────────────────────────────────────────────────────
# 10-colour palette (tab10) — auto-cycled for any number of models
# ──────────────────────────────────────────────────────────────
_TAB10 = [
    '#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3',
    '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD',
]


def build_color_map(models):
    """Return {model_name: hex_color} using tab10 cycling."""
    return {m: _TAB10[i % len(_TAB10)] for i, m in enumerate(models)}


# ──────────────────────────────────────────────────────────────
# Style
# ──────────────────────────────────────────────────────────────
def setup_style():
    """Apply global matplotlib style."""
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.2,
    })


# ──────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────
def _parse_run_mode(filename, benchmark):
    """
    Extract the run mode from a result filename.

    Filename convention: <benchmark>_<run_mode>.json
    Examples:
        crosspoint_qa.json         -> "qa"
        mindcube_text_cot.json     -> "text_cot"
        mmsi_bench_interleaved_cot.json -> "interleaved_cot"
    """
    stem = os.path.splitext(filename)[0]        # e.g. "crosspoint_qa"
    if stem.startswith(benchmark + '_'):
        return stem[len(benchmark) + 1:]        # e.g. "qa"
    # Fallback: cannot determine
    return 'unknown'


def load_all_results():
    """
    Load every JSON under data/results/ and return a nested dict:
        { run_mode: { model: { benchmark: data_dict } } }

    This allows grouping by run mode (qa / text_cot / interleaved_cot).
    """
    results = defaultdict(lambda: defaultdict(dict))
    json_files = glob.glob(os.path.join(RESULTS_DIR, '*', '*.json'))
    for fpath in json_files:
        with open(fpath) as f:
            data = json.load(f)
        model = data['model']
        benchmark = data['benchmark']
        filename = os.path.basename(fpath)
        run_mode = _parse_run_mode(filename, benchmark)
        results[run_mode][model][benchmark] = data
    return dict(results)


# ──────────────────────────────────────────────────────────────
# Auto-discovery helpers
# ──────────────────────────────────────────────────────────────
def auto_discover_models(mode_results):
    """Sorted list of model names from a single run_mode dict."""
    return sorted(mode_results.keys())


def auto_discover_benchmarks(mode_results):
    """Sorted list of benchmark names from a single run_mode dict."""
    benchmarks = set()
    for model_data in mode_results.values():
        benchmarks.update(model_data.keys())
    return sorted(benchmarks)


# ──────────────────────────────────────────────────────────────
# Display helpers
# ──────────────────────────────────────────────────────────────
def get_model_display(name):
    return _MODEL_DISPLAY.get(name, name)


def get_benchmark_display(name):
    return _BENCH_DISPLAY.get(name, name)


def get_run_mode_display(name):
    return _RUN_MODE_DISPLAY.get(name, name)


# ──────────────────────────────────────────────────────────────
# Save helper
# ──────────────────────────────────────────────────────────────
def savefig(fig, name):
    """Save figure to FIGURES_DIR as PNG."""
    path = os.path.join(FIGURES_DIR, f'{name}.png')
    fig.savefig(path)
    print(f'  Saved: {path}')


# ──────────────────────────────────────────────────────────────
# Reusable grouped bar chart
# ──────────────────────────────────────────────────────────────
def grouped_bar_chart(
    scores,          # np.ndarray shape (n_models, n_groups)
    group_labels,    # list[str] length n_groups
    model_labels,    # list[str] length n_models
    colors,          # list[str] length n_models
    *,
    ylabel='Accuracy (%)',
    title='',
    horizontal=False,
    figsize=None,
    ylim_max=None,
    value_fmt='{:.1f}%',
):
    """
    Draw a grouped bar chart (vertical or horizontal) and return (fig, ax).

    Parameters
    ----------
    scores : ndarray (n_models, n_groups)
    group_labels : x-tick labels (or y-tick labels if horizontal)
    model_labels : legend labels per model
    colors : bar colours per model
    horizontal : if True draw barh instead of bar
    """
    n_models, n_groups = scores.shape
    bar_total = 0.8
    bar_w = bar_total / max(n_models, 1)

    if figsize is None:
        if horizontal:
            figsize = (11, max(4, 1.2 * n_groups))
        else:
            figsize = (max(8, 2 * n_groups), 6)

    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(n_groups, dtype=float)

    for i in range(n_models):
        offset = (i - (n_models - 1) / 2) * bar_w
        pos = positions + offset

        if horizontal:
            bars = ax.barh(
                pos, scores[i], bar_w,
                label=model_labels[i], color=colors[i],
                edgecolor='white', linewidth=0.8, zorder=3,
            )
            for bar in bars:
                w = bar.get_width()
                ax.text(
                    w + 0.5, bar.get_y() + bar.get_height() / 2,
                    value_fmt.format(w),
                    ha='left', va='center', fontsize=9, fontweight='bold',
                )
        else:
            bars = ax.bar(
                pos, scores[i], bar_w,
                label=model_labels[i], color=colors[i],
                edgecolor='white', linewidth=0.8, zorder=3,
            )
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h + 0.5,
                    value_fmt.format(h),
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                )

    if horizontal:
        ax.set_yticks(positions)
        ax.set_yticklabels(group_labels, fontsize=11)
        ax.set_xlabel(ylabel, fontsize=13)
        ax.invert_yaxis()
        xlim = ylim_max if ylim_max else max(scores.max() * 1.25, 10)
        ax.set_xlim(0, xlim)
    else:
        ax.set_xticks(positions)
        ax.set_xticklabels(group_labels, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=13)
        top = ylim_max if ylim_max else max(scores.max() * 1.25, 10)
        ax.set_ylim(0, top)

    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, framealpha=0.9,
              loc='lower right' if horizontal else 'best')
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig, ax
