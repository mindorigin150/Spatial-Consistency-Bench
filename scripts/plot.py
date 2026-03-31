#!/usr/bin/env python3
"""
Unified plotting entry-point.

Usage:
    python scripts/plot.py                                # plots all run modes found (legacy)
    python scripts/plot.py --mode qa                      # only plot results with run-mode "qa"
    python scripts/plot.py --config configs/plot/my.yaml  # use config-based loading (with error bars)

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
    load_results_from_config,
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
    set_figures_subdir,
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


def _extract_spatial_consistency_subcategories(data):
    """Spatial Consistency: per-task accuracy."""
    out = {}
    for task_name, task_data in data['tasks'].items():
        label = task_name.replace('_qa', '').replace('_', ' ').title()
        out[label] = task_data['score'] * 100
    return out


#  Registry — add new benchmarks here.
BENCHMARK_BREAKDOWN_EXTRACTORS = {
    'crosspoint':          _extract_crosspoint_subcategories,
    'mindcube':            _extract_mindcube_subcategories,
    'mmsi_bench':          _extract_mmsi_subcategories,
    'spatial_consistency': _extract_spatial_consistency_subcategories,
}

# Separate: extraction-rate chart only for crosspoint
_EXTRACTION_RATE_EXTRACTORS = {
    'crosspoint': _extract_crosspoint_extraction,
}


# ══════════════════════════════════════════════════════════════
#  Error bar helpers
# ══════════════════════════════════════════════════════════════

def _build_overall_yerr(mode_results, models, benchmarks, errorbars_mode):
    """Build a yerr matrix (n_models, n_benchmarks) from errorbars dict.

    errorbars_mode: { label: { benchmark: std_value } }
    Returns ndarray or None if no error bar data exists.
    """
    if not errorbars_mode:
        return None
    has_any = False
    yerr = np.zeros((len(models), len(benchmarks)))
    for i, model in enumerate(models):
        for j, bench in enumerate(benchmarks):
            std = errorbars_mode.get(model, {}).get(bench, 0.0)
            yerr[i, j] = std * 100  # convert from ratio to percentage
            if std > 0:
                has_any = True
    return yerr if has_any else None


def _get_overall_score(data):
    """Extract overall avg_score from data, handling both legacy and aggregated formats.

    Legacy format:     data['overall']['avg_score']
    Aggregated format: data['overall']['avg_score_mean']
    """
    overall = data.get('overall', {})
    if 'avg_score_mean' in overall:
        return overall['avg_score_mean']
    return overall.get('avg_score', 0.0)


# ══════════════════════════════════════════════════════════════
#  Plot functions
# ══════════════════════════════════════════════════════════════

def plot_overall_comparison(mode_results, models, benchmarks, cmap, suffix,
                            *, errorbars_mode=None, use_labels_as_display=False):
    """Fig 1: all benchmarks × all models overall accuracy."""
    scores = np.zeros((len(models), len(benchmarks)))
    for i, model in enumerate(models):
        for j, bench in enumerate(benchmarks):
            try:
                scores[i, j] = _get_overall_score(mode_results[model][bench]) * 100
            except KeyError:
                scores[i, j] = 0.0

    group_labels = [get_benchmark_display(b) for b in benchmarks]
    if use_labels_as_display:
        model_labels = list(models)
    else:
        model_labels = [get_model_display(m) for m in models]
    colors = [cmap[m] for m in models]

    yerr = _build_overall_yerr(mode_results, models, benchmarks, errorbars_mode)

    fig, ax = grouped_bar_chart(
        scores, group_labels, model_labels, colors,
        yerr=yerr,
        ylabel='Overall Accuracy (%)',
        title='Model Performance Comparison Across Benchmarks',
    )
    savefig(fig, f'overall_comparison{suffix}')
    plt.close(fig)


def plot_crosspoint_breakdown(mode_results, models, cmap, suffix,
                              *, use_labels_as_display=False):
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

    if use_labels_as_display:
        model_labels = list(models)
    else:
        model_labels = [get_model_display(m) for m in models]

    fig, ax = grouped_bar_chart(
        scores, labels,
        model_labels,
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='CrossPoint: Per-Category Accuracy Breakdown',
    )
    savefig(fig, f'crosspoint_breakdown{suffix}')
    plt.close(fig)


def plot_crosspoint_extraction(mode_results, models, cmap, suffix,
                               *, use_labels_as_display=False):
    """Fig 3: CrossPoint extraction rate (horizontal bar chart)."""
    all_cats = _collect_common_keys(mode_results, models, 'crosspoint',
                                     _extract_crosspoint_extraction)
    if not all_cats:
        return
    scores = _build_score_matrix(mode_results, models, 'crosspoint',
                                  _extract_crosspoint_extraction, all_cats)

    if use_labels_as_display:
        model_labels = list(models)
    else:
        model_labels = [get_model_display(m) for m in models]

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        model_labels,
        [cmap[m] for m in models],
        ylabel='Extraction Rate (%)',
        title='CrossPoint: Response Extraction Rate by Category',
        horizontal=False,
        ylim_min=max(0, float(scores.min()) - 10),
        ylim_max=110,
    )
    savefig(fig, f'extraction_rate{suffix}')
    plt.close(fig)


def plot_mindcube_breakdown(mode_results, models, cmap, suffix,
                            *, use_labels_as_display=False):
    """Fig 4: MindCube per-setting accuracy."""
    all_cats = _collect_common_keys(mode_results, models, 'mindcube',
                                     _extract_mindcube_subcategories)
    if not all_cats:
        return
    scores = _build_score_matrix(mode_results, models, 'mindcube',
                                  _extract_mindcube_subcategories, all_cats)

    if use_labels_as_display:
        model_labels = list(models)
    else:
        model_labels = [get_model_display(m) for m in models]

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        model_labels,
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='MindCube: Per-Setting Accuracy Breakdown',
    )
    savefig(fig, f'mindcube_breakdown{suffix}')
    plt.close(fig)


def plot_mmsi_breakdown(mode_results, models, cmap, suffix,
                        *, use_labels_as_display=False):
    """Fig 5: MMSI-Bench per-category accuracy (only if >1 non-default category)."""
    all_cats = _collect_common_keys(mode_results, models, 'mmsi_bench',
                                     _extract_mmsi_subcategories)
    if not all_cats:
        return  # all models have only "default" → skip
    scores = _build_score_matrix(mode_results, models, 'mmsi_bench',
                                  _extract_mmsi_subcategories, all_cats)

    if use_labels_as_display:
        model_labels = list(models)
    else:
        model_labels = [get_model_display(m) for m in models]

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        model_labels,
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='MMSI-Bench: Per-Category Accuracy Breakdown',
    )
    savefig(fig, f'mmsi_breakdown{suffix}')
    plt.close(fig)


def plot_spatial_consistency_breakdown(mode_results, models, cmap, suffix,
                                       *, use_labels_as_display=False):
    """Fig 6: Spatial Consistency per-task accuracy."""
    all_cats = _collect_common_keys(mode_results, models, 'spatial_consistency',
                                     _extract_spatial_consistency_subcategories)
    if not all_cats:
        return
    scores = _build_score_matrix(mode_results, models, 'spatial_consistency',
                                  _extract_spatial_consistency_subcategories, all_cats)

    if use_labels_as_display:
        model_labels = list(models)
    else:
        model_labels = [get_model_display(m) for m in models]

    fig, ax = grouped_bar_chart(
        scores, all_cats,
        model_labels,
        [cmap[m] for m in models],
        ylabel='Accuracy (%)',
        title='Spatial Consistency: Per-Task Accuracy Breakdown',
    )
    savefig(fig, f'spatial_consistency_breakdown{suffix}')
    plt.close(fig)


def plot_radar_chart(mode_results, models, benchmarks, cmap, suffix,
                     *, use_labels_as_display=False):
    """Fig 7: Radar (spider) chart — overall + sub-indicators."""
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
                    val = _get_overall_score(bdata) * 100
                else:
                    extractor = BENCHMARK_BREAKDOWN_EXTRACTORS[bench]
                    cats = extractor(bdata)
                    val = cats.get(cat_key, 0.0)
            values.append(val)

        values_closed = values + values[:1]
        display_name = model if use_labels_as_display else get_model_display(model)
        ax.plot(
            angles, values_closed,
            'o-', linewidth=2, markersize=6,
            label=display_name,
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
                    all_vals.append(_get_overall_score(bdata) * 100)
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
    ax.legend(fontsize=10, framealpha=0.9,
              loc='upper center', bbox_to_anchor=(0.5, -0.08),
              ncol=min(len(models), 4), borderaxespad=0.)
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

def generate_plots_for_mode(mode_results, run_mode, suffix='',
                            *, errorbars_mode=None, use_labels_as_display=False):
    """Generate all applicable plots for one run-mode slice."""
    models = auto_discover_models(mode_results)
    benchmarks = auto_discover_benchmarks(mode_results)
    cmap = build_color_map(models)

    print(f'\n  Models    : {models}')
    print(f'  Benchmarks: {benchmarks}')

    common_kw = dict(use_labels_as_display=use_labels_as_display)

    # Fig 1: Overall comparison (always)
    print('\n  [1/7] Overall comparison')
    plot_overall_comparison(mode_results, models, benchmarks, cmap, suffix,
                            errorbars_mode=errorbars_mode, **common_kw)

    # Fig 2: CrossPoint breakdown
    if any('crosspoint' in mode_results.get(m, {}) for m in models):
        print('  [2/7] CrossPoint breakdown')
        plot_crosspoint_breakdown(mode_results, models, cmap, suffix, **common_kw)
    else:
        print('  [2/7] CrossPoint breakdown — SKIPPED (no data)')

    # Fig 3: CrossPoint extraction rate
    if any('crosspoint' in mode_results.get(m, {}) for m in models):
        print('  [3/7] CrossPoint extraction rate')
        plot_crosspoint_extraction(mode_results, models, cmap, suffix, **common_kw)
    else:
        print('  [3/7] CrossPoint extraction rate — SKIPPED (no data)')

    # Fig 4: MindCube breakdown
    if any('mindcube' in mode_results.get(m, {}) for m in models):
        print('  [4/7] MindCube breakdown')
        plot_mindcube_breakdown(mode_results, models, cmap, suffix, **common_kw)
    else:
        print('  [4/7] MindCube breakdown — SKIPPED (no data)')

    # Fig 5: MMSI breakdown
    if any('mmsi_bench' in mode_results.get(m, {}) for m in models):
        print('  [5/7] MMSI-Bench breakdown')
        plot_mmsi_breakdown(mode_results, models, cmap, suffix, **common_kw)
    else:
        print('  [5/7] MMSI-Bench breakdown — SKIPPED (no data)')

    # Fig 6: Spatial Consistency breakdown
    if any('spatial_consistency' in mode_results.get(m, {}) for m in models):
        print('  [6/7] Spatial Consistency breakdown')
        plot_spatial_consistency_breakdown(mode_results, models, cmap, suffix, **common_kw)
    else:
        print('  [6/7] Spatial Consistency breakdown — SKIPPED (no data)')

    # Fig 7: Radar chart
    print('  [7/7] Radar chart')
    plot_radar_chart(mode_results, models, benchmarks, cmap, suffix, **common_kw)


def main():
    parser = argparse.ArgumentParser(description='Generate all benchmark plots.')
    parser.add_argument('--mode', type=str, default=None,
                        help='Only plot a specific run mode (e.g. qa, text_cot).')
    parser.add_argument('--config', type=str, default=None,
                        help='Plot config YAML (see configs/plot/ for examples).')
    args = parser.parse_args()

    setup_style()

    # ── Config-based loading (new) ──
    if args.config:
        plot_cfg, all_results, all_errorbars = load_results_from_config(args.config)

        if not all_results:
            print(f'No result files found from config: {args.config}. Nothing to plot.')
            return

        modes = sorted(all_results.keys())
        if args.mode:
            if args.mode not in all_results:
                print(f'Run mode "{args.mode}" not found.  Available: {modes}')
                return
            modes = [args.mode]

        title_prefix = plot_cfg.get('title', '')
        if title_prefix:
            print(f'  Plot title prefix: {title_prefix}')

        # Create a unique output subdirectory so previous plots are not overwritten
        out_dir = set_figures_subdir(title_prefix or os.path.splitext(os.path.basename(args.config))[0])
        print(f'  Output directory : {out_dir}')

        print('=' * 60)
        print('  Generating benchmark visualisations (config mode)')
        print('=' * 60)

        for run_mode in modes:
            suffix = f'_{run_mode}'
            print(f'\n{"─" * 60}')
            print(f'  Run mode: {get_run_mode_display(run_mode)}')
            print(f'{"─" * 60}')
            errorbars_mode = all_errorbars.get(run_mode, {})
            generate_plots_for_mode(
                all_results[run_mode], run_mode, suffix,
                errorbars_mode=errorbars_mode,
                use_labels_as_display=True,
            )

    # ── Legacy loading (backward compatible) ──
    else:
        all_results = load_all_results()

        if not all_results:
            print('No result files found under data/results/. Nothing to plot.')
            return

        modes = sorted(all_results.keys())
        if args.mode:
            if args.mode not in all_results:
                print(f'Run mode "{args.mode}" not found.  Available: {modes}')
                return
            modes = [args.mode]

        # Create a unique output subdirectory so previous plots are not overwritten
        mode_tag = args.mode if args.mode else 'all'
        out_dir = set_figures_subdir(mode_tag)
        print(f'  Output directory : {out_dir}')

        print('=' * 60)
        print('  Generating benchmark visualisations')
        print('=' * 60)

        for run_mode in modes:
            suffix = f'_{run_mode}'
            print(f'\n{"─" * 60}')
            print(f'  Run mode: {get_run_mode_display(run_mode)}')
            print(f'{"─" * 60}')
            generate_plots_for_mode(all_results[run_mode], run_mode, suffix)

    from plot_utils import _figures_output_dir
    print(f'\n{"=" * 60}')
    print(f'  Done!  Figures saved to: {_figures_output_dir}')
    print(f'{"=" * 60}')


if __name__ == '__main__':
    main()
