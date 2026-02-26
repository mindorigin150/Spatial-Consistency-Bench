#!/usr/bin/env python3
"""
Unified plotting entry-point.

Usage:
    python scripts/plot.py                  # plots all run modes found
    python scripts/plot.py --mode qa        # only plot results with run-mode "qa"

All models, benchmarks and sub-categories are auto-discovered from the JSON
files under data/results/.  Adding a new model = drop its JSONs into a new
subfolder and re-run this script.  Adding a new benchmark = same, it will
appear in the overall comparison chart automatically.
"""
from __future__ import annotations

import argparse
import sys
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── make sibling imports work no matter how the script is invoked ──
sys.path.insert(0, os.path.dirname(__file__))

from plot_utils import (
    load_all_results,
    auto_discover_models,
    auto_discover_benchmarks,
    build_color_map,
    setup_style,
    savefig,
    get_model_display,
    get_benchmark_display,
    get_run_mode_display,
    grouped_bar_chart,
    FIGURES_DIR,
)

# ══════════════════════════════════════════════════════════════
#  Benchmark-specific sub-category extractors
# ══════════════════════════════════════════════════════════════
#  Each extractor receives *one model's* benchmark data dict and returns:
#      { category_label: float_percentage }
#  Return an *ordered* dict (or list of tuples) so the plot order is stable.
# ──────────────────────────────────────────────────────────────

def _extract_crosspoint_subcategories(data):
    """CrossPoint: per-category accuracy (exclude top-level 'Overall')."""
    metrics = list(data['tasks'].values())[0]['metrics']
    stats = metrics['stats']
    out = {}
    for cat, info in stats.items():
        if cat == 'Overall':
            continue
        sub = info.get('Overall', info)
        total = sub.get('total', 0)
        if total > 0:
            out[cat] = sub['correct'] / total * 100
    return out


def _extract_crosspoint_extraction(data):
    """CrossPoint: per-category extraction rate."""
    metrics = list(data['tasks'].values())[0]['metrics']
    stats = metrics['stats']
    out = {}
    # Include the global Overall as well
    if 'Overall' in stats:
        ov = stats['Overall']
        if ov.get('total', 0) > 0:
            out['Overall'] = ov['extracted'] / ov['total'] * 100
    for cat, info in stats.items():
        if cat == 'Overall':
            continue
        sub = info.get('Overall', info)
        total = sub.get('total', 0)
        if total > 0:
            out[cat] = sub['extracted'] / total * 100
    return out


def _extract_mindcube_subcategories(data):
    """MindCube: per-setting accuracy (skip settings with total==0)."""
    metrics = list(data['tasks'].values())[0]['metrics']
    settings = metrics.get('settings', {})
    out = {}
    for name, info in settings.items():
        total = info.get('total', 0)
        if total > 0:
            label = f"{name.capitalize()}\n(n={total})"
            out[label] = info['gen_cogmap_accuracy'] * 100
    return out


def _extract_mmsi_subcategories(data):
    """MMSI-Bench: per-category accuracy (skip if only 'default')."""
    metrics = list(data['tasks'].values())[0]['metrics']
    cats = metrics.get('categories', {})
    if len(cats) <= 1 and 'default' in cats:
        return {}           # nothing interesting to break down
    out = {}
    for name, score in cats.items():
        if name == 'default':
            continue
        out[name.capitalize()] = score * 100
    return out


#  Registry — add new benchmarks here.
BENCHMARK_BREAKDOWN_EXTRACTORS = {
    'crosspoint': _extract_crosspoint_subcategories,
    'mindcube':   _extract_mindcube_subcategories,
    'mmsi_bench': _extract_mmsi_subcategories,
}

# Separate: extraction-rate chart only for crosspoint
_EXTRACTION_RATE_EXTRACTORS = {
    'crosspoint': _extract_crosspoint_extraction,
}


# ══════════════════════════════════════════════════════════════
#  Plot functions
# ══════════════════════════════════════════════════════════════

def plot_overall_comparison(mode_results, models, benchmarks, cmap, suffix):
    """Fig 1: all benchmarks × all models overall accuracy."""
    scores = np.zeros((len(models), len(benchmarks)))
    for i, model in enumerate(models):
        for j, bench in enumerate(benchmarks):
            try:
                scores[i, j] = mode_results[model][bench]['overall']['avg_score'] * 100
            except KeyError:
                scores[i, j] = 0.0

    group_labels = [get_benchmark_display(b) for b in benchmarks]
    model_labels = [get_model_display(m) for m in models]
    colors = [cmap[m] for m in models]

    fig, ax = grouped_bar_chart(
        scores, group_labels, model_labels, colors,
        ylabel='Overall Accuracy (%)',
        title='Model Performance Comparison Across Benchmarks',
    )
    savefig(fig, f'overall_comparison{suffix}')
    plt.close(fig)


def plot_crosspoint_breakdown(mode_results, models, cmap, suffix):
    """Fig 2: CrossPoint per-category accuracy."""
    # Discover categories from the first model that has crosspoint data
    all_cats = _collect_common_keys(mode_results, models, 'crosspoint',
                                     _extract_crosspoint_subcategories)
    if not all_cats:
        return
    scores = _build_score_matrix(mode_results, models, 'crosspoint',
                                  _extract_crosspoint_subcategories, all_cats)
    # Use short multiline labels
    labels = [c.replace(' ', '\n').replace('-', '\n') for c in all_cats]

    fig, ax = grouped_bar_chart(
        scores, labels,
        [get_model_display(m) for m in models],
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='CrossPoint: Per-Category Accuracy Breakdown',
    )
    savefig(fig, f'crosspoint_breakdown{suffix}')
    plt.close(fig)


def plot_crosspoint_extraction(mode_results, models, cmap, suffix):
    """Fig 3: CrossPoint extraction rate (horizontal bar chart)."""
    all_cats = _collect_common_keys(mode_results, models, 'crosspoint',
                                     _extract_crosspoint_extraction)
    if not all_cats:
        return
    scores = _build_score_matrix(mode_results, models, 'crosspoint',
                                  _extract_crosspoint_extraction, all_cats)

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        [get_model_display(m) for m in models],
        [cmap[m] for m in models],
        ylabel='Extraction Rate (%)',
        title='CrossPoint: Response Extraction Rate by Category',
        horizontal=True,
        ylim_max=110,
    )
    savefig(fig, f'extraction_rate{suffix}')
    plt.close(fig)


def plot_mindcube_breakdown(mode_results, models, cmap, suffix):
    """Fig 4: MindCube per-setting accuracy."""
    all_cats = _collect_common_keys(mode_results, models, 'mindcube',
                                     _extract_mindcube_subcategories)
    if not all_cats:
        return
    scores = _build_score_matrix(mode_results, models, 'mindcube',
                                  _extract_mindcube_subcategories, all_cats)

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        [get_model_display(m) for m in models],
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='MindCube: Per-Setting Accuracy Breakdown',
    )
    savefig(fig, f'mindcube_breakdown{suffix}')
    plt.close(fig)


def plot_mmsi_breakdown(mode_results, models, cmap, suffix):
    """Fig 5: MMSI-Bench per-category accuracy (only if >1 non-default category)."""
    all_cats = _collect_common_keys(mode_results, models, 'mmsi_bench',
                                     _extract_mmsi_subcategories)
    if not all_cats:
        return  # all models have only "default" → skip
    scores = _build_score_matrix(mode_results, models, 'mmsi_bench',
                                  _extract_mmsi_subcategories, all_cats)

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        [get_model_display(m) for m in models],
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='MMSI-Bench: Per-Category Accuracy Breakdown',
    )
    savefig(fig, f'mmsi_breakdown{suffix}')
    plt.close(fig)


def plot_radar_chart(mode_results, models, benchmarks, cmap, suffix):
    """Fig 6: Radar (spider) chart — overall + sub-indicators."""
    dims = []       # (label, extractor_func_or_None, bench, cat_key_or_None)
    dim_labels = []

    for bench in benchmarks:
        # Overall dimension
        dims.append(('overall', bench, None))
        dim_labels.append(f'{get_benchmark_display(bench)}\nOverall')

        # Sub-dimensions (only for benchmarks with registered extractors)
        extractor = BENCHMARK_BREAKDOWN_EXTRACTORS.get(bench)
        if extractor is None:
            continue
        # Discover sub-categories from first model that has this bench
        for model in models:
            if bench in mode_results.get(model, {}):
                cats = extractor(mode_results[model][bench])
                for cat_label in cats:
                    dims.append(('sub', bench, cat_label))
                    # Shorten for radar labels
                    short = cat_label.split('\n')[0]  # drop "(n=250)" part
                    dim_labels.append(short)
                break

    if len(dims) < 3:
        print('  [SKIP] radar_chart: fewer than 3 dimensions found.')
        return

    n_dims = len(dims)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for model in models:
        values = []
        for kind, bench, cat_key in dims:
            val = 0.0
            if bench in mode_results.get(model, {}):
                bdata = mode_results[model][bench]
                if kind == 'overall':
                    val = bdata['overall']['avg_score'] * 100
                else:
                    extractor = BENCHMARK_BREAKDOWN_EXTRACTORS[bench]
                    cats = extractor(bdata)
                    val = cats.get(cat_key, 0.0)
            values.append(val)

        values_closed = values + values[:1]
        ax.plot(
            angles, values_closed,
            'o-', linewidth=2, markersize=6,
            label=get_model_display(model),
            color=cmap[model],
        )
        ax.fill(angles, values_closed, alpha=0.1, color=cmap[model])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=9)

    # Dynamic y-axis range
    all_vals = []
    for model in models:
        for kind, bench, cat_key in dims:
            if bench in mode_results.get(model, {}):
                bdata = mode_results[model][bench]
                if kind == 'overall':
                    all_vals.append(bdata['overall']['avg_score'] * 100)
                else:
                    cats = BENCHMARK_BREAKDOWN_EXTRACTORS[bench](bdata)
                    all_vals.append(cats.get(cat_key, 0.0))
    ymax = max(all_vals) if all_vals else 100
    ymax = int(np.ceil(ymax / 10) * 10) + 10      # round up to next 10 + margin
    yticks = list(range(10, ymax, 10))
    ax.set_ylim(0, ymax)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f'{v}%' for v in yticks], fontsize=8, alpha=0.7)

    ax.set_title('Multi-Dimensional Model Comparison',
                 fontsize=15, fontweight='bold', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1),
              fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    savefig(fig, f'radar_chart{suffix}')
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
#  Internal helpers
# ══════════════════════════════════════════════════════════════

def _collect_common_keys(mode_results, models, benchmark, extractor):
    """
    Union of sub-category keys across all models that have *benchmark*.
    Preserves insertion order from the first model (for stable plotting).
    """
    seen = {}
    for model in models:
        if benchmark not in mode_results.get(model, {}):
            continue
        cats = extractor(mode_results[model][benchmark])
        for k in cats:
            if k not in seen:
                seen[k] = None
    return list(seen.keys())


def _build_score_matrix(mode_results, models, benchmark, extractor, keys):
    """Return ndarray (n_models, n_keys) of scores."""
    scores = np.zeros((len(models), len(keys)))
    for i, model in enumerate(models):
        if benchmark not in mode_results.get(model, {}):
            continue
        cats = extractor(mode_results[model][benchmark])
        for j, k in enumerate(keys):
            scores[i, j] = cats.get(k, 0.0)
    return scores


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════

def generate_plots_for_mode(mode_results, run_mode, suffix=''):
    """Generate all applicable plots for one run-mode slice."""
    models = auto_discover_models(mode_results)
    benchmarks = auto_discover_benchmarks(mode_results)
    cmap = build_color_map(models)

    print(f'\n  Models    : {models}')
    print(f'  Benchmarks: {benchmarks}')

    # Fig 1: Overall comparison (always)
    print('\n  [1/6] Overall comparison')
    plot_overall_comparison(mode_results, models, benchmarks, cmap, suffix)

    # Fig 2: CrossPoint breakdown
    if any('crosspoint' in mode_results.get(m, {}) for m in models):
        print('  [2/6] CrossPoint breakdown')
        plot_crosspoint_breakdown(mode_results, models, cmap, suffix)
    else:
        print('  [2/6] CrossPoint breakdown — SKIPPED (no data)')

    # Fig 3: CrossPoint extraction rate
    if any('crosspoint' in mode_results.get(m, {}) for m in models):
        print('  [3/6] CrossPoint extraction rate')
        plot_crosspoint_extraction(mode_results, models, cmap, suffix)
    else:
        print('  [3/6] CrossPoint extraction rate — SKIPPED (no data)')

    # Fig 4: MindCube breakdown
    if any('mindcube' in mode_results.get(m, {}) for m in models):
        print('  [4/6] MindCube breakdown')
        plot_mindcube_breakdown(mode_results, models, cmap, suffix)
    else:
        print('  [4/6] MindCube breakdown — SKIPPED (no data)')

    # Fig 5: MMSI breakdown
    if any('mmsi_bench' in mode_results.get(m, {}) for m in models):
        print('  [5/6] MMSI-Bench breakdown')
        plot_mmsi_breakdown(mode_results, models, cmap, suffix)
    else:
        print('  [5/6] MMSI-Bench breakdown — SKIPPED (no data)')

    # Fig 6: Radar chart
    print('  [6/6] Radar chart')
    plot_radar_chart(mode_results, models, benchmarks, cmap, suffix)


def main():
    parser = argparse.ArgumentParser(description='Generate all benchmark plots.')
    parser.add_argument('--mode', type=str, default=None,
                        help='Only plot a specific run mode (e.g. qa, text_cot).')
    args = parser.parse_args()

    setup_style()
    all_results = load_all_results()     # { run_mode: { model: { bench: data } } }

    if not all_results:
        print('No result files found under data/results/. Nothing to plot.')
        return

    modes = sorted(all_results.keys())
    if args.mode:
        if args.mode not in all_results:
            print(f'Run mode "{args.mode}" not found.  Available: {modes}')
            return
        modes = [args.mode]

    print('=' * 60)
    print('  Generating benchmark visualisations')
    print('=' * 60)

    for run_mode in modes:
        # When there is only one run mode, keep filenames clean (no suffix).
        suffix = '' if len(modes) == 1 else f'_{run_mode}'
        print(f'\n{"─" * 60}')
        print(f'  Run mode: {get_run_mode_display(run_mode)}')
        print(f'{"─" * 60}')
        generate_plots_for_mode(all_results[run_mode], run_mode, suffix)

    print(f'\n{"=" * 60}')
    print(f'  Done!  Figures saved to: {FIGURES_DIR}')
    print(f'{"=" * 60}')


if __name__ == '__main__':
    main()
