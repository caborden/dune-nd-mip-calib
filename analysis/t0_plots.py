"""Render timing-comparison PDFs from existing CSVs and their completion manifest.

No selection HDF5 files are opened, and no bootstrap or segmentation is rerun.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .io import file_identity, write_json, code_hashes
from .t0_comparison import METRICS, LABELS, REFERENCES

MULTI_METRICS = ['multi_hit_pixels', 'hits_per_multi_hit_pixel']
MULTI_LABELS = ['Mean pixels with ≥2 hits / segment', 'Mean hits / pixel with ≥2 hits']

PROFILE_CAPTION = (
    r'Time coordinate: $\mathrm{median}_{i\in\mathrm{segment}}(t_i)-t_{0,\mathrm{event}}$.' '\n'
    r'For a non-EXT_TRIG $t_0$, this time difference does not represent the true drift time.' '\n'
    r'Data event references: approximately $0.85\%$ EXT_TRIG and $99.15\%$ event start.'
)
PROFILE_DEFINITIONS = (
    r'Event start: saved ts_start; earliest event charge: first saved charge hit, including unselected hits.' '\n'
    r'Data FLOW: event start or data EXT_TRIG $-\,2$ ticks; MC FLOW: simulated EXT_TRIG $-\,2$ ticks.'
)
CROSSING_CAPTION = (
    r'$t_{\mathrm{estimate},i}=t_i-t_0$. Event start: saved ts_start; event charge: earliest saved event hit.' '\n'
    r'Crossing-track hit: earliest hit in the track/IO group, an anode-time proxy, not a fitted crossing time.' '\n'
    r'EXT_TRIG: earliest associated event trigger; corrected EXT_TRIG subtracts the indicated offset.'
)
OFFSET_NAMES = ['anode_minus_start', 'external_minus_start', 'anode_minus_external']
OFFSET_LABELS = [r'$t_{\mathrm{earliest\ track\ hit}}-t_{\mathrm{event\ start}}$ [ticks]',
                 r'$t_{\mathrm{EXT\_TRIG}}-t_{\mathrm{event\ start}}$ [ticks]',
                 r'$t_{\mathrm{earliest\ track\ hit}}-t_{\mathrm{EXT\_TRIG}}$ [ticks]']


def reference_label(kind, reference, offset=2):
    sample = 'Data' if kind == 'data' else 'MC'
    trigger = 'data EXT_TRIG' if kind == 'data' else 'simulated EXT_TRIG'
    refs = {
        'stored': (r'FLOW $t_0$ (event start / data EXT_TRIG)' if kind == 'data'
                   else r'FLOW $t_0$ (simulated EXT_TRIG $-\,2$ ticks)'),
        'ts-start': r'$t_0=$ event ts_start',
        'start': r'$t_0=$ event ts_start',
        'first-charge': r'$t_0=$ earliest event charge hit',
        'first_charge': r'$t_0=$ earliest event charge hit',
        'anode': r'$t_0=$ earliest crossing-track hit',
        'external': r'$t_0=$ '+trigger,
        'external_flow': r'$t_0=$ '+trigger+rf' ${"-" if offset >= 0 else "+"}\,{abs(offset):g}$ ticks',
    }
    return sample+': '+refs[reference]


def finish(fig, path, caption=None):
    # Reserve physical space for the caption; MathText needs no system LaTeX.
    if caption:
        bottom = .04 + 14 * len(caption.splitlines()) / (72 * fig.get_size_inches()[1])
        fig.tight_layout(rect=(0, bottom, 1, 1))
        fig.text(.02, .025, caption, ha='left', va='bottom', fontsize=8, linespacing=1.5)
    else:
        fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def numeric(rows, key):
    return np.array([float(r[key]) for r in rows])


def edges(rows):
    low, high = numeric(rows, 'low_ticks'), numeric(rows, 'high_ticks')
    if not len(low) or np.any(high <= low) or not np.array_equal(low[1:], high[:-1]):
        raise ValueError('Invalid/noncontiguous CSV bin edges')
    return np.r_[low, high[-1]]


def render(source, output, manifest, profiles_only=False):
    """Common renderer for fresh analyses and CSV-only regeneration."""
    source, output = Path(source), Path(output)
    settings = manifest['settings']
    inputs = {}

    def table(name):
        path = source/name
        inputs[name] = file_identity(path)
        with path.open(newline='') as f:
            return list(csv.DictReader(f))

    samples = list(manifest['samples'])
    triggered = 'reference' in manifest and 'clocks' in manifest
    if triggered:
        tick = next(iter(manifest['clocks']['data'].values()))['crs_tick_us']
        xlabel = f'Segment median drift time [CRS ticks, {tick:g} µs/tick]'
    else:
        xlabel = r'Segment median $(t_i - t_0)$ [CRS ticks]'
    profiles = {}
    for kind in samples:
        for suffix in ([''] if triggered else ['', '_stored', '_ts_start']):
            profiles[kind+suffix] = table(kind+suffix+'_profiles.csv')
    metrics, labels = METRICS, LABELS
    # Older EXT_TRIG CSVs only contain the original five profiles.
    if triggered and all(MULTI_METRICS[0] in rows[0] for rows in profiles.values()):
        metrics, labels = METRICS + MULTI_METRICS, LABELS + MULTI_LABELS
    for j, metric in enumerate(metrics):
        fig, ax = plt.subplots(figsize=(10, 7))
        for kind, color in [('data', '#2ca02c'), ('mc', '#ff7f0e')]:
            if kind not in profiles: continue
            rows = profiles[kind]; e = edges(rows)
            if triggered:
                trigger = 'EXT_TRIG' if kind == 'data' else 'simulated EXT_TRIG'
                label = ('Data' if kind == 'data' else 'MC') + rf': FLOW $t_0$ = earliest associated {trigger} $-\,2$ ticks'
            else:
                label = reference_label(kind, settings[kind+'_time_origin'])
            ax.errorbar((e[:-1]+e[1:])/2, numeric(rows, metric),
                        yerr=numeric(rows, metric+'_error'), fmt='o-', color=color,
                        label=label)
        for key, style, color, ref in [('mc_ts_start', ':', '#0072B2', 'ts-start'),
                                       ('mc_stored', '--', 'gray', 'stored')]:
            if key not in profiles or (key == 'mc_ts_start' and settings['mc_time_origin'] == 'ts-start'): continue
            rows = profiles[key]; e = edges(rows)
            ax.plot((e[:-1]+e[1:])/2, numeric(rows, metric), style, color=color,
                    label=reference_label('mc', ref))
        ax.set(xlabel=xlabel, ylabel=labels[j])
        ax.legend(fontsize=9); ax.grid(alpha=.2)
        finish(fig, output/(metric+'.pdf'), None if triggered else PROFILE_CAPTION+'\n'+PROFILE_DEFINITIONS)

    if not (triggered or profiles_only):
        render_timing(output, manifest, table)
    # Preserve all-eligible denominators, including under/overflow; never infer them from visible bins.
    if any(file_identity(source/name) != identity for name, identity in inputs.items()):
        raise ValueError('CSV input changed during plotting')
    return inputs


def render_timing(output, manifest, table):
    samples = list(manifest['samples'])
    settings = manifest['settings']
    histograms = {}
    offset = settings['ext_trig_offset_ticks']
    for kind in samples:
        for population in ['all', 'common']:
            rows = table(f'{kind}_timing_{population}.csv')
            histograms[kind, population] = rows
            audits = manifest['samples'][kind].get('histograms', {}).get(population, {})
            fig, ax = plt.subplots(figsize=(11, 7))
            for name in REFERENCES:
                n = audits.get(name, {}).get('hits', 0)
                ax.stairs(numeric(rows, name)/max(1, n), edges(rows),
                          label=f'{reference_label(kind, name, offset)}; {n:,} hits')
            if not any(v.get('hits', 0) for v in audits.values()):
                ax.text(.5, .5, 'No eligible crossing-track hits', transform=ax.transAxes, ha='center')
            common = population == 'common'
            ax.set(xlabel='Hit drift-time estimate [CRS ticks]', ylabel='Fraction of eligible hits / bin',
                   title=kind.upper()+': '+('common external-trigger population' if common else 'available populations'))
            ax.legend(fontsize=9)
            caption = CROSSING_CAPTION+ ('\nAll curves use the same externally triggered crossing candidates.' if common else '')
            finish(fig, output/f'{kind}_timing_{population}.pdf', caption)
    for name in REFERENCES:
        fig, ax = plt.subplots(figsize=(11, 7))
        for kind in samples:
            rows = histograms[kind, 'all']
            n = manifest['samples'][kind].get('histograms', {}).get('all', {}).get(name, {}).get('hits', 0)
            ax.stairs(numeric(rows, name)/max(n, 1), edges(rows),
                      label=f'{reference_label(kind, name, offset)}; {n:,} hits')
        ax.set(xlabel='Hit drift-time estimate [CRS ticks]', ylabel='Fraction of eligible hits / bin')
        ax.legend(fontsize=9)
        finish(fig, output/f'data_mc_timing_{name}.pdf', CROSSING_CAPTION)

    offsets = table('t0_offsets.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name, label in zip(axes, OFFSET_NAMES, OFFSET_LABELS):
        for kind in samples:
            rows = [r for r in offsets if r['sample'] == kind and r['difference'] == name]
            n = manifest['offset_audits'][kind][name]['tracks']
            ax.stairs(numeric(rows, 'tracks')/max(n, 1), edges(rows), label=f'{kind}: {n:,} track/IO groups')
        ax.set(xlabel=label, ylabel='Fraction of eligible track/IO groups / bin')
        ax.legend(fontsize=9)
    finish(fig, output/'t0_offsets.pdf',
           'Earliest track hit is an anode-time proxy, not a fitted crossing time. Event start is saved ts_start.\n'
           'EXT_TRIG denotes a data trigger or simulated MC trigger. External-reference panels require an associated trigger.')


def regenerate(source, output, profiles_only=False):
    source, output = Path(source), Path(output)
    manifest_path = source/'manifest.json'
    identity = file_identity(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('CSV regeneration requires a complete analysis manifest')
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', source_manifest=identity)
    if 'data_time_origin' in manifest['settings']:
        report.update(caption_data_event_fractions=dict(EXT_TRIG_percent=.85, event_start_percent=99.15),
                      caption_fraction_provenance='User-reported current data event counts')
    try:
        report['csv_inputs'] = render(source, output, manifest, profiles_only)
        if file_identity(manifest_path) != identity: raise ValueError('Source manifest changed during plotting')
        report.update(status='complete', source_hashes=code_hashes(['analysis/t0_plots.py']))
    except Exception as exc:
        report.update(status='failed', error=str(exc)); raise
    finally:
        write_json(output/'plot_manifest.json', report)
    print('Plots regenerated:', output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-csv', required=True, help='Completed t0_comparison or ext_trig_profiles output directory, including manifest.json')
    p.add_argument('--output-dir', required=True, help='New directory for PDFs and plot provenance')
    p.add_argument('--profiles-only', action='store_true', help='Render only the five segment profiles')
    a = p.parse_args()
    regenerate(a.from_csv, a.output_dir, a.profiles_only)


if __name__ == '__main__':
    main()
