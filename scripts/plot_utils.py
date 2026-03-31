"""
Utility functions for plotting.
Handles auto-discovery of models/benchmarks/run-modes, styling, and
reusable chart helpers.

Data layout assumed:
    data/results/<model_name>/<benchmark>_<run_mode>.json                  (legacy)
    data/results/<model_name>/<experiment_id>/<benchmark>_<run_mode>.json  (new)

Each JSON has:
    { "benchmark": str, "model": str, "tasks": {...}, "overall": {"avg_score": float} }
"""
import json
import os
import re
import glob
from collections import defaultdict

import numpy as np
import yaml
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

# ── Per-run output subdirectory ──
# Call set_figures_subdir() at the start of each run to avoid overwriting
# previous outputs.  If never called, figures go directly into FIGURES_DIR
# (backward-compatible).
_figures_output_dir: str = FIGURES_DIR


def set_figures_subdir(label: str = '') -> str:
    """Create and activate a named subdirectory under FIGURES_DIR.

    Parameters
    ----------
    label : str
        A human-readable tag (e.g. config title or run-mode).  Non-filesystem
        characters are replaced with underscores.  Same label → same folder
        (intentional overwrite is fine).

    Returns
    -------
    str  – the absolute path of the output directory.
    """
    global _figures_output_dir
    safe_label = re.sub(r'[^\w\-]+', '_', label).strip('_') if label else 'default'
    _figures_output_dir = os.path.join(FIGURES_DIR, safe_label)
    os.makedirs(_figures_output_dir, exist_ok=True)
    return _figures_output_dir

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
# Data loading — legacy (backward compatible)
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
# Data loading — config-based (new)
# ──────────────────────────────────────────────────────────────
def _resolve_experiment_dir(model_dir, experiment_value):
    """Resolve an experiment directory from the config value.

    - "latest": pick the most recent subdirectory by name sort
    - "legacy": return model_dir itself (old flat structure)
    - any other string: use as literal subdirectory name
    """
    if experiment_value == 'legacy':
        return model_dir, True  # (path, is_legacy)
    if experiment_value == 'latest':
        if not os.path.isdir(model_dir):
            return None, False
        subdirs = sorted([
            d for d in os.listdir(model_dir)
            if os.path.isdir(os.path.join(model_dir, d))
            and not d.startswith('_')
        ])
        if not subdirs:
            return None, False
        return os.path.join(model_dir, subdirs[-1]), False
    # Literal experiment ID
    return os.path.join(model_dir, experiment_value), False


def _load_jsons_from_dir(directory, mode_filter=None):
    """Load all result JSONs from a directory, returning list of (data, run_mode).

    Skips files starting with '_' (meta files).
    """
    results = []
    if not os.path.isdir(directory):
        return results
    for fname in os.listdir(directory):
        if not fname.endswith('.json') or fname.startswith('_'):
            continue
        fpath = os.path.join(directory, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath) as f:
            data = json.load(f)
        benchmark = data.get('benchmark', '')
        run_mode = _parse_run_mode(fname, benchmark)
        if mode_filter and run_mode != mode_filter:
            continue
        results.append((data, run_mode))
    return results


def load_results_from_config(config_path):
    """
    Load experiment results from a plot config YAML file.

    Args:
        config_path: Path to a YAML config (see configs/plot/example.yaml).

    Returns:
        plot_cfg: dict with global config (title, mode, etc.)
        results: { run_mode: { label: { benchmark: data_dict } } }
        errorbars: { run_mode: { label: { benchmark: float_std } } }
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    mode_filter = cfg.get('mode', None)
    experiments = cfg.get('experiments', [])

    results = defaultdict(lambda: defaultdict(dict))
    errorbars = defaultdict(lambda: defaultdict(dict))

    for entry in experiments:
        model = entry['model']
        experiment = entry.get('experiment', 'latest')
        label = entry['label']

        model_dir = os.path.join(RESULTS_DIR, model)
        exp_dir, is_legacy = _resolve_experiment_dir(model_dir, experiment)

        if exp_dir is None or not os.path.isdir(exp_dir):
            print(f'  [WARN] Experiment directory not found: {model}/{experiment}')
            continue

        loaded = _load_jsons_from_dir(exp_dir, mode_filter=mode_filter)

        for data, run_mode in loaded:
            benchmark = data.get('benchmark', '')
            results[run_mode][label][benchmark] = data

            # Extract error bar info from multi-run aggregated results
            num_runs = data.get('num_runs', 1)
            overall = data.get('overall', {})
            if num_runs > 1 and 'avg_score_std' in overall:
                errorbars[run_mode][label][benchmark] = overall['avg_score_std']

    # Convert to plain dicts
    plot_cfg = {
        'title': cfg.get('title', ''),
        'mode': mode_filter,
    }
    return plot_cfg, dict(results), dict(errorbars)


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
    """Save figure to the current output directory as PNG."""
    path = os.path.join(_figures_output_dir, f'{name}.png')
    fig.savefig(path)
    print(f'  Saved: {path}')


# ──────────────────────────────────────────────────────────────
# Reusable grouped bar chart (with error bar support)
# ──────────────────────────────────────────────────────────────
def grouped_bar_chart(
    scores,          # np.ndarray shape (n_models, n_groups)
    group_labels,    # list[str] length n_groups
    model_labels,    # list[str] length n_models
    colors,          # list[str] length n_models
    *,
    yerr=None,       # np.ndarray (n_models, n_groups) or None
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
    yerr : optional ndarray (n_models, n_groups) of std values for error bars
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
    _group_labels_info = {}  # group_index -> [(x, y_top, text), ...]

    for i in range(n_models):
        offset = (i - (n_models - 1) / 2) * bar_w
        pos = positions + offset

        # Per-model error values (or None)
        model_yerr = yerr[i] if yerr is not None else None

        if horizontal:
            bars = ax.barh(
                pos, scores[i], bar_w,
                xerr=model_yerr,
                label=model_labels[i], color=colors[i],
                edgecolor='white', linewidth=0.8, zorder=3,
                capsize=3 if model_yerr is not None else 0,
            )
            for j, bar in enumerate(bars):
                w = bar.get_width()
                err_val = model_yerr[j] if model_yerr is not None else None
                if err_val is not None and err_val > 0:
                    label_text = f'{w:.1f}\u00b1{err_val:.1f}%'
                else:
                    label_text = value_fmt.format(w)
                ax.text(
                    w + 0.5 + (err_val if err_val else 0),
                    bar.get_y() + bar.get_height() / 2,
                    label_text,
                    ha='left', va='center', fontsize=9, fontweight='bold',
                )
        else:
            bars = ax.bar(
                pos, scores[i], bar_w,
                yerr=model_yerr,
                label=model_labels[i], color=colors[i],
                edgecolor='white', linewidth=0.8, zorder=3,
                capsize=3 if model_yerr is not None else 0,
            )
            for j, bar in enumerate(bars):
                h = bar.get_height()
                err_val = model_yerr[j] if model_yerr is not None else None
                if err_val is not None and err_val > 0:
                    label_text = f'{h:.1f}\u00b1{err_val:.1f}%'
                else:
                    label_text = value_fmt.format(h)
                x = bar.get_x() + bar.get_width() / 2
                y_top = h + 0.5 + (err_val if err_val else 0)
                if j not in _group_labels_info:
                    _group_labels_info[j] = []
                _group_labels_info[j].append((x, y_top, label_text))

    # --- Resolve overlapping labels for vertical bars ---
    if _group_labels_info:
        y_max = scores.max()
        if ylim_max:
            y_range = ylim_max
        else:
            y_range = max(y_max * 1.25, 10)
        min_gap = y_range * 0.025  # ~2.5% of y-axis range

        for grp_idx in sorted(_group_labels_info):
            items = _group_labels_info[grp_idx]
            # Sort by x so we process left-to-right within the group
            items.sort(key=lambda t: t[0])
            adjusted_ys = []
            for k, (x, y_top, text) in enumerate(items):
                adj_y = y_top
                if k > 0 and adj_y - adjusted_ys[k - 1] < min_gap:
                    adj_y = adjusted_ys[k - 1] + min_gap
                adjusted_ys.append(adj_y)
                ax.text(
                    x, adj_y, text,
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                )
                # Draw a subtle connector line if the label was pushed up
                if adj_y - y_top > min_gap * 0.3:
                    ax.plot(
                        [x, x], [y_top, adj_y],
                        color='grey', linewidth=0.6, alpha=0.5, zorder=2,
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
        top = ylim_max if ylim_max else max(y_max * 1.25, 10) if _group_labels_info else max(scores.max() * 1.25, 10)
        ax.set_ylim(0, top)

    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9,
              loc='upper center', bbox_to_anchor=(0.5, -0.12),
              ncol=min(n_models, 4), borderaxespad=0.)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    return fig, ax
