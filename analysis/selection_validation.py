"""Stream paired candidate diagnostics, with one figure per PDF."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from selection_presets import PRESETS, VERSION, CANDIDATE
from .io import code_hashes, file_identity, write_json, runtime_versions
from .track_angles import angles

PHI = np.arange(181)
POLAR = np.arange(91)
LENGTH = np.arange(0, 81, .5)
QUALITY = np.linspace(.3, 1, 141)
DISTANCE = np.linspace(0, 1.6, 81)
SLICES = [(0, 75), (75, 85), (85, 95), (95, 105), (105, 180)]
THRESHOLDS = (20, 25, 27, 29)
AZ = 'Pixel-plane azimuth (°)'
DRIFT = 'Angle to drift axis (°)'
STD = 'Standardized PC1 variance fraction'
MEAN = 'Mean perpendicular distance (cm)'


class Study:
    def __init__(self):
        self.counts = Counter()
        self.lines = {}
        self.maps = {}
        self.max_distance = 0.

    def line(self, name, label, x, edges=PHI, xlabel=AZ):
        series = self.lines.setdefault(name, (edges, xlabel, {}))[2]
        series.setdefault(label, np.zeros(len(edges)-1, dtype=int))
        series[label] += np.histogram(x, edges)[0]

    def heat(self, name, x, y, xe, ye, xlabel, ylabel):
        hist = self.maps.setdefault(name, (xe, ye, xlabel, ylabel,
                               np.zeros((len(xe)-1, len(ye)-1), dtype=int)))[-1]
        hist += np.histogram2d(x, y, (xe, ye))[0].astype(int)

    def add(self, raw):
        self.counts['raw_ge90'] += len(raw)
        for stage, keep in [('raw_ge90', np.ones(len(raw), bool)),
                            ('spread', raw['pass_spread']), ('clean_ge90', raw['pass_clean'])]:
            if stage != 'raw_ge90':
                self.counts[stage] += int(keep.sum())
            self.line('early', stage, angles(raw['initial_axis'][keep])['azimuth'])
        rows = raw[raw['pass_clean']]
        a = angles(rows['physical_axis'])
        phi, theta = a['azimuth'], a['drift_z']
        self.counts['undefined_azimuth'] += int(np.isnan(phi).sum())
        self.line('efficiency', 'pre', phi)
        for cut in ('legacy', 'flow', 'standardized', 'distance'):
            mask = rows['pass_'+cut]
            self.counts[cut] += int(mask.sum())
            self.line('efficiency', cut, phi[mask])
        self.counts['distance_rejected'] += int((~rows['pass_distance']).sum())
        if len(rows):
            self.max_distance = max(self.max_distance, float(rows['mean_cm'].max()))
        for label in ['pre', *PRESETS]:
            keep = np.ones(len(rows), bool) if label == 'pre' else rows[label]
            self.line('azimuth', label, phi[keep])
            self.line('polar', label, theta[keep], POLAR, DRIFT)
            self.heat('joint_'+label, phi[keep], theta[keep], PHI[::2], POLAR[::2], AZ, DRIFT)
            if label == 'pre':
                continue
            self.line('efficiency', label, phi[keep])
            length, quality = PRESETS[label]
            for threshold in THRESHOLDS:
                long = rows[length+'_cm'] > threshold
                passed = long & rows['pass_'+quality]
                if threshold == 29 and not np.array_equal(passed, keep):
                    raise ValueError('Stored decisions disagree with strict 29 cm selection')
                tag = f'{label}_{threshold}'
                self.counts[tag+'_length'] += int(long.sum())
                self.counts[tag] += int(passed.sum())
                self.line('threshold_'+label, str(threshold)+' cm', phi[passed])
        q, dist = rows['standardized_quality'], rows['mean_cm']
        self.heat('quality', phi, q, PHI, QUALITY, AZ, STD)
        self.heat('distance', phi, dist, PHI, DISTANCE, AZ, MEAN)
        self.heat('columns', phi, rows['columns'], PHI, np.arange(.5, 101), AZ, 'Occupied columns')
        for key in ('flow', 'projected'):
            ratio = rows['legacy_cm']/rows[key+'_cm']
            self.heat('ratio_'+key, phi, ratio, PHI, np.linspace(0, 1.1, 111),
                      AZ, 'Legacy / '+key+' length')
        for lo, hi in SLICES:
            keep = (phi >= lo) & (phi < hi)
            suffix = f'_{lo}_{hi}'
            self.heat('quality_distance'+suffix, dist[keep], q[keep], DISTANCE, QUALITY, MEAN, STD)
            for key in ('legacy', 'flow', 'projected'):
                self.line('length'+suffix, key, rows[key+'_cm'][keep], LENGTH, 'Length (cm)')

    def render(self, out, sample):
        with (out/'bins.csv').open('w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['plot','series','low','high','count','fraction','denominator'])
            for name, (edges, xlabel, series) in self.lines.items():
                efficiency = name in ('early', 'efficiency')
                fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7), constrained_layout=True)
                for label, h in series.items():
                    denom = next(iter(series.values())) if efficiency else np.full_like(h, h.sum())
                    frac = np.divide(h, denom, out=np.full(len(h), np.nan), where=denom > 0)
                    for l, r, n, f, d in zip(edges, edges[1:], h, frac, denom):
                        w.writerow([name, label, l, r, n, f, d])
                    for ax, y in zip(axes, (h, frac)):
                        ax.stairs(y, edges, label=f'{label} ({h.sum()})', baseline=None)
                axes[0].set(ylabel='Candidates', title=f'{sample}  /  {name}')
                axes[0].legend(ncol=3, fontsize=8)
                axes[1].set(xlabel=xlabel, ylabel='Efficiency' if efficiency else 'Fraction per bin')
                fig.savefig(out/(name+'.pdf'))
                if edges is PHI:
                    axes[1].set_xlim(75, 105)
                    fig.savefig(out/(name+'_zoom.pdf'))
                plt.close(fig)
        with (out/'slices.csv').open('w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['low', 'high', 'series', 'count', 'pre', 'efficiency'])
            series = self.lines['efficiency'][2]
            for lo, hi in SLICES + [(89, 91)]:
                denom = series['pre'][lo:hi].sum()
                for label, h in series.items():
                    n = h[lo:hi].sum()
                    w.writerow([lo, hi, label, n, denom, n/denom if denom else np.nan])
        with (out/'maps.csv').open('w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['plot','x_low','x_high','y_low','y_high','count'])
            for name, (xe, ye, xl, yl, h) in self.maps.items():
                for i, j in zip(*np.nonzero(h)):
                    w.writerow([name, xe[i], xe[i+1], ye[j], ye[j+1], h[i,j]])
                fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
                mesh = ax.pcolormesh(xe, ye, h.T, norm=LogNorm(1, max(2, h.max())), rasterized=True)
                fig.colorbar(mesh, ax=ax, label='Candidates')
                if yl in (STD, MEAN):
                    ax.axhline(.973 if yl == STD else 1.5, color='tomato', ls='--')
                if xl == MEAN:
                    ax.axvline(1.5, color='tomato', ls='--')
                ax.set(xlabel=xl, ylabel=yl, title=f'{sample}  /  {name}  (N={h.sum()})')
                fig.savefig(out/(name+'.pdf'))
                plt.close(fig)
        with (out/'cutflow.csv').open('w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['preset','threshold_cm','raw_ge90','spread','clean_ge90',
                        'length_only','quality_only','accepted','efficiency','distance_rejected','max_mean_cm'])
            c = self.counts
            for label, (_, quality) in PRESETS.items():
                for threshold in THRESHOLDS:
                    key = f'{label}_{threshold}'
                    w.writerow([label, threshold, c['raw_ge90'], c['spread'], c['clean_ge90'],
                                c[key+'_length'], c[quality], c[key], c[key]/c['clean_ge90'],
                                c['distance_rejected'], self.max_distance])


def check_baseline(f, pilot):
    """Compare A to the production selection by source, ignoring merged ID offsets."""
    record = json.loads(pilot.read_text())
    original = record['selection']
    if original != file_identity(original['path']):
        raise ValueError('Reference selection changed')
    ranked = record['ranked_sources'][:record['files']]
    if len(f['sources']) != len(ranked):
        raise ValueError('Unexpected pilot size')
    with h5py.File(original['path']) as ref:
        groups = {g['metadata'].attrs['input_file']: g.name for g in ref['sources'].values()}
        for i, identity in enumerate(ranked):
            new = f[f'sources/{i}']
            m = new['metadata'].attrs
            if (m['preset'] != 'A' or m['max_events'] != -1 or m['input_file'] != identity['path']
                    or m['input_size_bytes'] != identity['size'] or m['input_mtime_ns'] != identity['mtime_ns']):
                raise ValueError(f'Unexpected pilot settings or identity at source {i}')
            old = ref[groups[identity['path']]]
            def bounds(group):
                return [json.loads(group.attrs['output_'+key])['tracks/data']
                        for key in ('starts', 'stops')]
            a, b = bounds(old)
            c, d = bounds(new)
            if b-a != d-c:
                raise ValueError(f'Baseline count changed for {identity["path"]}: {b-a} -> {d-c}')
            for offset in range(0, b-a, 8192):
                n = min(8192, b-a-offset)
                x = ref['tracks/data'][a+offset:a+offset+n]
                y = f['tracks/data'][c+offset:c+offset+n]
                for field in ('source_event_row', 'n_selected_hits', 'length_cm', 'start', 'end'):
                    np.testing.assert_allclose(x[field], y[field], rtol=0, atol=1e-5,
                                               err_msg=f'{identity["path"]} {field}')


def run(path, out, sample, pilot=None):
    study = Study()
    with h5py.File(path) as f:
        if f.attrs.get('status') != 'complete' or f['candidates/data'].dtype != CANDIDATE:
            raise ValueError('Expected completed paired selection')
        expected = dict(selection_version=VERSION, min_length_cm=29, min_size=90,
                        max_relative_spread=.07, max_axis_distance_cm=3*.372, dbscan_eps_cm=25*.372,
                        dbscan_min_samples=1, max_mean_cm=1.5, min_quality_standardized=.973,
                        is2x2=False, trigger_policy='none')
        for source in f['sources'].values():
            meta = source['metadata'].attrs
            for k, v in expected.items():
                if meta.get(k) != v:
                    raise ValueError(f'Unexpected {k} in {source.name}')
        if pilot:
            check_baseline(f, pilot)
        ds = f['candidates/data']
        for start in range(0, len(ds), 16384):
            study.add(ds[start:start+16384])
        if not study.counts['clean_ge90']:
            raise ValueError('No preselected candidates')
        if study.counts[meta['preset']+'_29'] != len(f['tracks/data']):
            raise ValueError('Selected track count mismatch')
    out.mkdir(parents=True)
    study.render(out, sample)
    write_json(out/'manifest.json', dict(sample=sample, input=file_identity(path),
               baseline_checked=file_identity(pilot) if pilot else None,
               counts=study.counts, max_mean_cm=study.max_distance, settings=expected,
               thresholds_cm=THRESHOLDS, runtime=runtime_versions(),
               code=code_hashes(['analysis/selection_validation.py','analysis/track_angles.py',
                                 'selection_presets.py']), outputs=sorted(p.name for p in out.iterdir())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pilot', type=Path, help='Check merged A against pilot.json reference')
    parser.add_argument('--sample', required=True, choices=['data', 'mc'])
    run(**vars(parser.parse_args()))
