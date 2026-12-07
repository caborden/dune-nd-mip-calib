"""Segment multiplicity, consecutive-pixel timing, and stored-charge diagnostics.

Reconstructs and verifies an existing segment table; never modifies its inputs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .exports import figure_extensions, save_csv
from .io import code_hashes, file_identity, write_json
from .segments import build_segments
from .selection_hits import PIXEL_KEYS

METRICS = ['hits', 'distinct_pixels', 'repeat_hits', 'multi_hit_pixel_fraction',
           'segment_charge', 'charge_per_hit']
LABELS = ['Mean hits / segment', 'Mean distinct pixels / segment',
          'Mean repeat hits / segment', 'Fraction of occupied pixels with ≥2 hits',
          'Mean stored segment Q [ke−]', 'Mean segment Q / N hits [ke−]']


def bin_index(value, edges):
    if not np.isfinite(value) or value < edges[0] or value > edges[-1]:
        return None
    return min(int(np.searchsorted(edges, value, side='right') - 1), len(edges)-2)


def consecutive_pairs(hits, time_field):
    """Group before validating time; never bridge an invalid timestamp.

    Caller scopes hits to one file/event/track/group. Integer subtraction avoids
    loss of precision and unsigned wrap. No timestamp rollover correction.
    """
    _, inverse = np.unique(hits[PIXEL_KEYS], return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    for indices in np.split(order, np.flatnonzero(np.diff(inverse[order]))+1):
        pixel = hits[indices]
        if len(pixel) < 2:
            continue
        if not np.isfinite(pixel[time_field]).all():
            yield None
            continue
        pixel = pixel[np.argsort(pixel[time_field], kind='stable')]
        integer = pixel.dtype[time_field].kind in 'iu'
        for a, b in zip(pixel[:-1], pixel[1:]):
            dt = (int(b[time_field])-int(a[time_field]) if integer else
                  float(b[time_field])-float(a[time_field]))
            yield dt, float(a['Q']), float(b['Q']), float(a['t_drift'])/2 + float(b['t_drift'])/2


def estimates(sums):
    """Ratios of sums, with empty denominators represented by NaN."""
    nums = sums[..., [1, 2, 3, 4, 5, 6]]
    dens = sums[..., [0, 0, 0, 2, 0, 0]]
    return np.divide(nums, dens, out=np.full(nums.shape, np.nan), where=dens > 0)


class Accumulator:
    def __init__(self, drift, delta, charge, segment_charge, multiplicity, time_field):
        self.edges = dict(drift=drift, delta=delta, charge=charge,
                          segment_charge=segment_charge, multiplicity=multiplicity)
        self.time_field = time_field
        self.tracks = {}
        self.audit = Counter()
        n = len(drift)-1
        self.hist = {name: np.zeros(shape, dtype=np.int64) for name, shape in {
            'delta': (n, len(delta)-1), 'q1': (n, len(charge)-1),
            'q2': (n, len(charge)-1),
            'q2_delta': (n, len(delta)-1, len(charge)-1),
            'hits_charge': (n, len(segment_charge)-1, len(multiplicity)-1)}.items()}

    def fill(self, name, drift_bin, values, axes):
        indices = [bin_index(v, self.edges[a]) for v, a in zip(values, axes)]
        if any(i is None for i in indices):
            self.audit[name+'_outside_plot_range'] += 1
        else:
            self.hist[name][(drift_bin, *indices)] += 1

    def consume(self, part, rows, memberships):
        # Invalid addresses must not silently merge into a fictitious pixel.
        if any(np.any(~np.isfinite(part[k]) | (part[k] < 0)) for k in PIXEL_KEYS):
            raise ValueError('Invalid physical pixel address in selected hits')
        key = tuple(int(rows[0][k]) for k in ['file_id', 'source_event_row', 'track_id'])
        track = self.tracks.setdefault(key, np.zeros((len(self.edges['drift'])-1, 7)))
        for row, indices in zip(rows, memberships):
            self.audit['segments'] += 1
            b = bin_index(row['t_drift'], self.edges['drift'])
            if b is None:
                self.audit['segments_outside_drift_range'] += 1
                continue
            hits = part[indices]
            _, counts = np.unique(hits[PIXEL_KEYS], return_counts=True)
            n, p, q = len(hits), len(counts), float(row['dq'])
            track[b] += [1, n, p, n-p, np.count_nonzero(counts >= 2), q, q/n]
            self.fill('hits_charge', b, [q, n], ['segment_charge', 'multiplicity'])
        # Union prevents inclusive window boundaries/overlapping windows from
        # duplicating timing pairs; pairs can cross a segment boundary.
        used = part[np.unique(np.concatenate(memberships))]
        for pair in consecutive_pairs(used, self.time_field):
            if pair is None:
                self.audit['pixels_with_nonfinite_time'] += 1
                continue
            dt, q1, q2, drift = pair
            self.audit['consecutive_pairs'] += 1
            b = bin_index(drift, self.edges['drift'])
            if b is None:
                self.audit['pairs_outside_drift_range'] += 1
                continue
            self.audit['pairs_zero_delta'] += int(dt == 0)
            self.fill('delta', b, [dt], ['delta'])
            self.fill('q1', b, [q1], ['charge'])
            self.fill('q2', b, [q2], ['charge'])
            self.fill('q2_delta', b, [dt, q2], ['delta', 'charge'])

    def summary(self, repetitions, seed):
        tracks = np.asarray(list(self.tracks.values()))
        if not len(tracks):
            tracks = np.zeros((0, len(self.edges['drift'])-1, 7))
        sums = tracks.sum(axis=0)
        result = estimates(sums)
        errors = np.full_like(result, np.nan)
        ntracks = np.count_nonzero(tracks[:, :, 0], axis=0)
        if repetitions and len(tracks) > 1:
            rng = np.random.default_rng(seed)
            replicas = []
            for start in range(0, repetitions, 16):
                w = rng.multinomial(len(tracks), np.full(len(tracks), 1/len(tracks)),
                                    size=min(16, repetitions-start))
                replicas.append(estimates(np.tensordot(w, tracks, axes=(1, 0))))
            replicas = np.concatenate(replicas)
            for b in range(len(sums)):
                valid = np.isfinite(replicas[:, b]).all(axis=1)
                if ntracks[b] >= 2 and valid.sum() >= 2:
                    errors[b] = replicas[valid, b].std(axis=0, ddof=1)
        return sums, result, errors, ntracks


def verify_tables(original, rebuilt):
    a, b = original['segments/data'], rebuilt['segments/data']
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError('Reconstructed segment table shape/schema differs from original')
    for start in range(0, len(a), 100000):
        x, y = a[start:start+100000], b[start:start+100000]
        for field in a.dtype.names:
            equal = (np.allclose(x[field], y[field], rtol=1e-12, atol=1e-12, equal_nan=True)
                     if a.dtype[field].kind == 'f' else np.array_equal(x[field], y[field]))
            if not equal:
                raise ValueError(f'Reconstructed segments differ in {field}; use the matching code/inputs')


def draw(results, directory, png, plot_2d=False):
    centers = (results[0]['acc'].edges['drift'][:-1]+results[0]['acc'].edges['drift'][1:])/2
    for j, name in enumerate(METRICS):
        fig, ax = plt.subplots(figsize=(8, 5))
        for s in results:
            ax.errorbar(centers, s['mean'][:, j], yerr=s['error'][:, j],
                        fmt='o-', label=s['kind'], color=s['color'])
        ax.set(xlabel='Segment median drift time [CRS ticks]', ylabel=LABELS[j])
        ax.legend(); ax.grid(alpha=.25)
        save_figure(fig, directory/name, png)
    for name, axis, xlabel in [('delta', 'delta', 'Consecutive Δt [CRS ticks]'),
                               ('q1', 'charge', 'Earlier-hit stored Q [ke−]'),
                               ('q2', 'charge', 'Later-hit stored Q [ke−]')]:
        n = len(centers)
        fig, axs = plt.subplots(int(np.ceil(n/3)), min(3, n), figsize=(12, 3.2*int(np.ceil(n/3))), squeeze=False)
        for b, ax in enumerate(axs.flat):
            if b >= n:
                ax.set_visible(False); continue
            for s in results:
                counts = s['acc'].hist[name][b]
                ax.stairs(counts/counts.sum() if counts.sum() else counts,
                          s['acc'].edges[axis], label=f"{s['kind']} (n={counts.sum():,})", color=s['color'])
            lo, hi = results[0]['acc'].edges['drift'][b:b+2]
            ax.set(title=f'{lo:g}–{hi:g} drift ticks', xlabel=xlabel, ylabel='Fraction of in-range pairs')
            ax.legend(fontsize=8)
        save_figure(fig, directory/(name+'_drift_slices'), png)
    if not plot_2d:
        return
    for name, xaxis, yaxis, xlabel, ylabel in [
            ('q2_delta', 'delta', 'charge', 'Consecutive Δt [CRS ticks]', 'Later-hit stored Q [ke−]'),
            ('hits_charge', 'segment_charge', 'multiplicity', 'Stored segment Q [ke−]', 'Hits / segment')]:
        for b in range(len(centers)):
            fig, axs = plt.subplots(1, len(results), figsize=(6*len(results), 4), squeeze=False)
            fractions = [s['acc'].hist[name][b]/max(1, s['acc'].hist[name][b].sum()) for s in results]
            vmax = max(max(float(f.max()) for f in fractions), 1e-12)
            for ax, s, fraction in zip(axs.flat, results, fractions):
                mesh = ax.pcolormesh(s['acc'].edges[xaxis], s['acc'].edges[yaxis], fraction.T,
                                     vmin=0, vmax=vmax, shading='auto')
                lo, hi = s['acc'].edges['drift'][b:b+2]
                ax.set(title=f"{s['kind']}: {lo:g}–{hi:g} drift ticks", xlabel=xlabel, ylabel=ylabel)
                fig.colorbar(mesh, ax=ax, label='Fraction of in-range entries')
            save_figure(fig, directory/f'{name}_drift_{b:02d}', png)


def save_figure(fig, path, png):
    fig.tight_layout()
    for ext in figure_extensions(png):
        fig.savefig(str(path)+'.'+ext, dpi=160)
    plt.close(fig)


def run(args):
    if args.drift_bins < 1 or args.hist_bins < 1 or args.max_hits < 1:
        raise ValueError('Bin counts and max-hits must be positive')
    if args.bootstrap_samples < 0 or args.bootstrap_samples == 1 or args.bootstrap_seed < 0:
        raise ValueError('Use zero or at least two bootstrap samples and a nonnegative seed')
    for interval in [args.drift_range_ticks, args.hit_charge_range, args.segment_charge_range]:
        if not np.isfinite(interval).all() or interval[0] >= interval[1]:
            raise ValueError('Ranges must be finite and increasing')
    if not np.isfinite(args.max_delta_ticks) or args.max_delta_ticks <= 0:
        raise ValueError('max-delta-ticks must be positive')
    followups = {}
    if getattr(args, "followup_plots", False):
        from .hit_followups import Followups, validate, export_followups
        validate(args)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', settings=vars(args), inputs={}, definitions=dict(
        charge='Stored Q [ke−], no added correction; upstream lifetime correction not inferred',
        segment_population='Exactly the saved segments; original inclusive boundaries and cuts',
        pixel_key=PIXEL_KEYS, repeat_hits='N hits minus occupied pixels in each segment',
        multi_hit_pixel_fraction='Sum of multi-hit pixels / sum of occupied pixels across segments',
        charge_per_hit='Segment-weighted mean of Qsegment / N; not pooled hit mean',
        timing='Consecutive pairs per file/event/track/physical pixel in union of accepted segment hits; pair-mean drift; no rollover correction; ties retain input order',
        errors='Whole-track bootstrap of profile ratios; tracks scoped by file/event/track; histogram errors not estimated',
        histograms='Each panel normalized to in-range entries; raw counts and out-of-range audits retained'))
    write_json(directory/'manifest.json', manifest)
    try:
        identity = file_identity(args.segments)
        with h5py.File(args.segments, 'r') as source:
            if source.attrs.get('status') != 'complete':
                raise ValueError('Incomplete segment table')
            config = json.loads(source.attrs['settings'])
            accumulators, samples, periods = {}, [], []
            for sample_id in sorted(source['samples'], key=int):
                attrs = source['samples'][sample_id].attrs
                kind = attrs.get('sample_kind', 'data' if sample_id == '0' else 'mc')
                if kind not in {'data', 'mc'} or int(sample_id) != (0 if kind == 'data' else 1):
                    raise ValueError('Unsupported sample identity')
                path = getattr(args, kind+'_selection') or attrs['input_file']
                fid = file_identity(path)
                if fid['size'] != attrs['input_size_bytes'] or fid['mtime_ns'] != attrs['input_mtime_ns']:
                    raise ValueError(f'{kind} selection identity changed; restore original file (preserving mtime)')
                manifest['inputs'][kind] = fid
                with h5py.File(path, 'r') as selection:
                    required = set(PIXEL_KEYS+[args.time_field])
                    if not required <= set(selection['events/hits'].dtype.names):
                        raise ValueError(f'{kind} selection lacks pixel/timestamp fields')
                    for s in selection['sources'].values():
                        periods.append(float(s['metadata/run_info'].attrs['crs_ticks']))
                samples.append((kind, attrs.get('title', kind), path))
                accumulators[int(sample_id)] = Accumulator(
                    np.linspace(*args.drift_range_ticks, args.drift_bins+1),
                    np.linspace(0, args.max_delta_ticks, args.hist_bins+1),
                    np.linspace(*args.hit_charge_range, args.hist_bins+1),
                    np.linspace(*args.segment_charge_range, args.hist_bins+1),
                    np.arange(args.max_hits+2)-.5, args.time_field)
            if not periods or not np.isfinite(periods).all() or min(periods) <= 0 or not np.allclose(periods, periods[0], rtol=1e-10, atol=0):
                raise ValueError('Missing, invalid, or inconsistent CRS tick periods')
            manifest.update(segment_input=identity, segment_settings=config, crs_ticks=periods[0])
            if getattr(args, 'followup_plots', False):
                followups = {sid: Followups(acc.edges['drift'], args) for sid, acc in accumulators.items()}
            def consume(part, rows, memberships):
                sample_id = int(rows[0]['sample_id'])
                acc = accumulators[sample_id]
                before = acc.audit['segments']
                acc.consume(part, rows, memberships)
                if sample_id in followups:
                    followups[sample_id].consume(part, rows, memberships)
                if before // 100000 != acc.audit['segments'] // 100000:
                    print(f"Sample {sample_id}: {acc.audit['segments']:,} segments processed", flush=True)
            print('Reconstructing segments and accumulating pixel diagnostics...', flush=True)
            with tempfile.TemporaryDirectory(prefix='.rebuild-', dir=directory) as tmp:
                rebuilt = Path(tmp)/'segments.hdf5'
                build_segments(samples, rebuilt, config, observer=consume)
                with h5py.File(rebuilt, 'r') as check:
                    verify_tables(source, check)
            print('Segment table verified; computing profile uncertainties...', flush=True)
        results = []
        manifest['samples'] = {}
        for sample_id, acc in accumulators.items():
            kind = 'data' if sample_id == 0 else 'mc'
            sums, mean, error, ntracks = acc.summary(args.bootstrap_samples, args.bootstrap_seed+sample_id)
            results.append(dict(kind=kind, acc=acc, mean=mean, error=error,
                                color='#2ca02c' if kind == 'data' else '#ff7f0e'))
            arrays = dict(sums=sums, mean=mean, error=error, n_tracks=ntracks,
                          metrics=np.asarray(METRICS), **acc.hist,
                          **{k+'_edges': v for k, v in acc.edges.items()})
            if args.write_npz:
                np.savez_compressed(directory/f'{kind}.npz', **arrays)
            table = np.column_stack([acc.edges['drift'][:-1], acc.edges['drift'][1:], sums[:, 0], ntracks, mean, error])
            save_csv(args.write_csv, directory/f'{kind}_profiles.csv', table, delimiter=',', comments='',
                     header=','.join(['drift_low','drift_high','n_segments','n_tracks']+METRICS+[m+'_error' for m in METRICS]))
            for name, hist in acc.hist.items():
                axes = {'delta': ['delta'], 'q1': ['charge'], 'q2': ['charge'],
                        'q2_delta': ['delta', 'charge'], 'hits_charge': ['segment_charge', 'multiplicity']}[name]
                indices = np.indices(hist.shape).reshape(hist.ndim, -1)
                columns, headers = [], []
                for index, axis in zip(indices, ['drift']+axes):
                    columns.extend([acc.edges[axis][index], acc.edges[axis][index+1]])
                    headers.extend([axis+'_low', axis+'_high'])
                save_csv(args.write_csv, directory/f'{kind}_{name}.csv', np.column_stack(columns+[hist.ravel()]),
                         delimiter=',', comments='', header=','.join(headers+['count']))
            manifest['samples'][kind] = dict(audit=dict(acc.audit), n_tracks=len(acc.tracks))
            print(kind, dict(acc.audit), flush=True)
        draw(results, directory, args.write_png, args.plot_2d)
        if followups:
            manifest["followups"] = export_followups(
                {"data" if sid == 0 else "mc": acc for sid, acc in followups.items()},
                directory, args.write_csv)
        if file_identity(args.segments) != identity or any(file_identity(v['path']) != v for v in manifest['inputs'].values()):
            raise ValueError('Inputs changed during analysis')
        manifest.update(status='complete', segment_table_verified=True,
                        source_hashes=code_hashes(['analysis/hit_diagnostics.py', 'analysis/segments.py', 'pixel_dqdx/segments.py', 'analysis/hit_followups.py']))
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(directory/'manifest.json', manifest)
    print(f'Complete: {directory}', flush=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segments', required=True)
    p.add_argument('--output-dir', required=True, help='New directory; existing outputs are refused')
    p.add_argument('--data-selection', help='Override stored selection path (same file identity required)')
    p.add_argument('--mc-selection', help='Override stored selection path (same file identity required)')
    p.add_argument('--drift-bins', type=int, default=9)
    p.add_argument('--drift-range-ticks', type=float, nargs=2, default=[0., 5000.])
    p.add_argument('--time-field', choices=['ts_pps', 't_drift'], default='ts_pps')
    p.add_argument('--max-delta-ticks', type=float, default=200.)
    p.add_argument('--hist-bins', type=int, default=80)
    p.add_argument('--hit-charge-range', type=float, nargs=2, default=[0., 100.])
    p.add_argument('--segment-charge-range', type=float, nargs=2, default=[0., 400.])
    p.add_argument('--max-hits', type=int, default=60)
    p.add_argument('--bootstrap-samples', type=int, default=1000, help='0 disables profile errors')
    p.add_argument('--bootstrap-seed', type=int, default=12345)
    p.add_argument('--write-csv', action='store_true', default=True,
                   help='export numerical CSV tables (enabled by default)')
    p.add_argument('--write-png', '-write-png', action='store_true',
                   help='also export PNG figures (PDF is always written)')
    p.add_argument('--no-write-csv', dest='write_csv', action='store_false',
                   help='disable CSV exports (enabled by default)')
    p.add_argument('--write-npz', action='store_true', help='also export NPZ numerical arrays')
    p.add_argument('--plot-2d', action='store_true',
                   help='also render per-drift-bin 2D histogram figures')
    from .hit_followups import add_arguments
    add_arguments(p)
    return p


def main():
    run(build_parser().parse_args())


if __name__ == '__main__':
    main()
