"""Rebin fixed segments with event-start MC timing; flag full-gap track spans.

Only histogram time coordinates change. Selection, physical positions, segment
membership and charge stay fixed. Crossing timing uses unfiducialized selected
track hits within each IO group and reports missing external triggers explicitly.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .segments import build_segments
from .hit_diagnostics import verify_tables
from .selection_hits import PIXEL_KEYS
from .io import file_identity, write_json, code_hashes

METRICS = ['hits', 'distinct_pixels', 'repeat_hits', 'segment_charge', 'charge_per_hit']
LABELS = ['Mean hits / segment', 'Mean distinct pixels / segment',
          'Mean repeat hits / segment', 'Mean stored segment Q [ke−]',
          'Mean segment Q / N hits [ke−]']
REFERENCES = ['start', 'first_charge', 'anode', 'external', 'external_flow']


def delta(times, origin, period):
    """Nearest-period differences; integer subtraction precedes float conversion.

    Applicable to events shorter than half a rollover period. Nonfinite inputs
    are rejected instead of silently turning a timestamp into an origin.
    """
    times = np.asarray(times)
    if not np.isfinite(origin) or not np.isfinite(times).all() or not np.isfinite(period) or period <= 0:
        raise ValueError('Nonfinite timestamp or invalid rollover period')
    if times.dtype.kind in 'iu' and (isinstance(origin, (int, np.integer)) or float(origin).is_integer()):
        values = np.array([int(v)-int(origin) for v in times], dtype=float)
    else:
        values = times.astype(float)-float(origin)
    return (values+period/2) % period-period/2


def crossing(span, gap, tolerance, max_overspan=None):
    """Lower-bound span flag, with an optional explicit upper bound."""
    return span >= gap-tolerance and (max_overspan is None or span <= gap+max_overspan)


def csv_write(path, header, rows):
    with Path(path).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


class Profiles:
    def __init__(self, edges):
        self.edges = edges
        self.tracks = {}
        self.audit = Counter()

    def add(self, rows, pixel_counts, times):
        key = tuple(int(rows[0][k]) for k in ['file_id', 'source_event_row', 'track_id'])
        track = self.tracks.setdefault(key, np.zeros((len(self.edges)-1, 6)))
        self.audit['segments'] += len(rows)
        for row, pixels, t in zip(rows, pixel_counts, times):
            if not np.isfinite(t):
                raise ValueError('Invalid segment time')
            if t < self.edges[0] or t > self.edges[-1]:
                self.audit['below_range' if t < self.edges[0] else 'above_range'] += 1
                continue
            b = min(np.searchsorted(self.edges, t, side='right')-1, len(self.edges)-2)
            n, q = int(row['nhits']), float(row['dq'])
            track[b] += [1, n, pixels, n-pixels, q, q/n]
            self.audit['included_segments'] += 1

    def summarize(self, repetitions, seed):
        tracks = np.asarray(list(self.tracks.values()))
        if not len(tracks):
            tracks = np.zeros((0, len(self.edges)-1, 6))
        sums = tracks.sum(axis=0)
        def means(s):
            return np.divide(s[..., 1:], s[..., :1], out=np.full_like(s[..., 1:], np.nan), where=s[..., :1] > 0)
        mean = means(sums)
        err = np.full_like(mean, np.nan)
        ntracks = np.count_nonzero(tracks[:, :, 0], axis=0)
        if repetitions and len(tracks) > 1:
            rng = np.random.default_rng(seed)
            replicas = []
            for start in range(0, repetitions, 16):
                weights = rng.multinomial(len(tracks), np.full(len(tracks), 1/len(tracks)),
                                          size=min(16, repetitions-start))
                replicas.append(means(np.tensordot(weights, tracks, axes=(1, 0))))
            replicas = np.concatenate(replicas)
            for b in range(len(mean)):
                valid = np.isfinite(replicas[:, b]).all(axis=1)
                if ntracks[b] >= 2 and valid.sum() >= 2:
                    err[b] = replicas[valid, b].std(axis=0, ddof=1)
        return sums[:, 0], ntracks, mean, err


def clock_geometry(source, gap_override):
    result = {}
    for fid, src in source['sources'].items():
        run = src['metadata/run_info'].attrs
        geo = src['metadata/geometry_info'].attrs if 'metadata/geometry_info' in src else {}
        if geo.get('drift_direction', 'x') != 'x':
            raise ValueError('This span analysis requires x to be the drift axis')
        gap = gap_override if gap_override is not None else geo.get('max_drift_distance', np.nan)
        if np.asarray(gap).size != 1:
            raise ValueError('Non-scalar drift distance; supply --drift-length-cm for this geometry')
        gap = float(np.asarray(gap).reshape(-1)[0])
        period, tick = float(run['rollover_ticks']), float(run['crs_ticks'])
        if not np.isfinite([gap, period, tick]).all() or min(gap, period, tick) <= 0:
            raise ValueError('Missing/invalid clocks or max_drift_distance; use --drift-length-cm if geometry lacks it')
        result[int(fid)] = dict(gap_cm=gap, rollover_ticks=period, crs_tick_us=tick,
                               gap_source='CLI override' if gap_override is not None else 'geometry_info/max_drift_distance')
    return result


def scan_selection(path, kind, a, hist, audit, flag_writer, event_writer, offset_values, time_edges):
    """Stream events once; retain only event origins and small trigger index."""
    origins = {}
    with h5py.File(path) as f:
        if f.attrs.get('status') != 'complete' or f.attrs.get('schema_version') != '2.0':
            raise ValueError('Expected complete schema-2 selection')
        required = set(PIXEL_KEYS+['file_id', 'source_event_row', 'selected_track_id', 'x', 'ts_pps'])
        if not required <= set(f['events/hits'].dtype.names):
            raise ValueError('Selection lacks timestamp, coordinate or identity fields')
        clocks = clock_geometry(f, a.drift_length_cm)
        if any(a.crossing_tolerance_cm >= c['gap_cm'] for c in clocks.values()):
            raise ValueError('Crossing tolerance must be smaller than the drift gap')
        ext = {}
        if 'events/ext_trigs' in f and 'ts' in (f['events/ext_trigs'].dtype.names or ()):
            ds = f['events/ext_trigs']
            for start in range(0, len(ds), 100000):
                for r in ds[start:start+100000]:
                    key = (int(r['file_id']), int(r['source_event_row']))
                    ext.setdefault(key, []).append(r['ts'])
        events, hits = f['events/data'], f['events/hits']
        previous_stop = 0
        for start in range(0, len(events), 1000):
            for ev in events[start:start+1000]:
                key = (int(ev['file_id']), int(ev['source_event_row']))
                if key in origins:
                    raise ValueError('Duplicate event identity')
                origin = ev['ts_start']
                if not np.isfinite(origin):
                    raise ValueError('Nonfinite event ts_start')
                origins[key] = dict(start=origin, first_charge_offset=np.nan)
                clock = clocks[key[0]]
                period, gap = clock['rollover_ticks'], clock['gap_cm']
                lo, hi = int(ev['hit_start']), int(ev['hit_stop'])
                if lo != previous_stop or not lo <= hi <= len(hits):
                    raise ValueError('Invalid event hit ranges')
                previous_stop = hi
                h = hits[lo:hi]
                if np.any(h['file_id'] != key[0]) or np.any(h['source_event_row'] != key[1]):
                    raise ValueError('Event range crosses identity')
                valid_hit_times = np.isfinite(h['ts_pps'])
                charge_times = delta(h['ts_pps'][valid_hit_times], origin, period)
                first_charge = float(charge_times.min()) if len(charge_times) else np.nan
                origins[key]['first_charge_offset'] = first_charge
                audit['nonfinite_hit_timestamps'] += int((~valid_hit_times).sum())
                finite_external = np.asarray(ext.get(key, []))
                valid = np.isfinite(finite_external)
                audit['nonfinite_external_triggers'] += int((~valid).sum())
                triggers = delta(finite_external[valid], origin, period)
                external = float(triggers.min()) if len(triggers) else np.nan
                event_writer.writerow([kind, *key, int(origin) if isinstance(origin, (int, np.integer)) else origin,
                                       first_charge, external, len(charge_times), len(triggers)])
                audit['events'] += 1
                audit['events_with_external_trigger'] += int(len(triggers) > 0)
                h = h[h['selected_track_id'] >= 0]
                for tid in np.unique(h['selected_track_id']):
                    track = h[h['selected_track_id'] == tid]
                    for io in np.unique(track['io_group']):
                        part = track[track['io_group'] == io]
                        audit['track_io_groups'] += 1
                        if len(part) < 3 or not np.isfinite(part['x']).all() or not np.isfinite(part['ts_pps']).all():
                            audit['invalid_or_short_track_groups'] += 1
                            continue
                        times = delta(part['ts_pps'], origin, period)
                        span = float(np.ptp(part['x']))
                        accepted = crossing(span, gap, a.crossing_tolerance_cm, a.max_overspan_cm)
                        overlong = span > gap+a.crossing_tolerance_cm
                        anode = float(times.min())
                        flag_writer.writerow([kind, *key, int(tid), int(io), len(part), gap, span,
                                              accepted, overlong, int(origin) if isinstance(origin, (int, np.integer)) else origin,
                                              anode, external, len(triggers)])
                        if not accepted:
                            continue
                        audit['crossing_track_groups'] += 1
                        audit['crossing_overlong_groups'] += int(overlong)
                        audit['crossing_groups_with_external_trigger'] += int(len(triggers) > 0)
                        offset_values['anode_minus_start'].append(anode)
                        values = dict(start=times, first_charge=times-first_charge, anode=times-anode)
                        if len(triggers):
                            values.update(external=times-external, external_flow=times-external+a.ext_trig_offset_ticks)
                            offset_values['external_minus_start'].append(external)
                            offset_values['anode_minus_external'].append(anode-external)
                        for name, v in values.items():
                            for population in (['all', 'common'] if len(triggers) else ['all']):
                                hist[population][name] += np.histogram(v, time_edges)[0]
                                entry = audit.setdefault('histograms', {}).setdefault(population, {}).setdefault(name, Counter())
                                entry['hits'] += len(v)
                                entry['below_range'] += int((v < time_edges[0]).sum())
                                entry['above_range'] += int((v > time_edges[-1]).sum())
            print(f'{kind}: {min(start+1000, len(events)):,}/{len(events):,} events scanned', flush=True)
        if previous_stop != len(hits):
            raise ValueError('Unreferenced selection hits')
    return origins, clocks


def run(a):
    for interval in [a.profile_range_ticks, a.timing_range_ticks]:
        if not np.isfinite(interval).all() or interval[0] >= interval[1]:
            raise ValueError('Ranges must be finite and increasing')
    if (not np.isfinite(a.crossing_tolerance_cm) or a.crossing_tolerance_cm < 0 or a.bins < 1 or a.timing_bins < 1
            or a.bootstrap_samples < 0 or a.bootstrap_samples == 1 or a.bootstrap_seed < 0
            or not np.isfinite(a.ext_trig_offset_ticks)):
        raise ValueError('Invalid tolerance, bins, bootstrap, or trigger offset')
    if a.max_overspan_cm is not None and (not np.isfinite(a.max_overspan_cm) or a.max_overspan_cm < 0):
        raise ValueError('Invalid max overspan')
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', settings=vars(a).copy(), definitions=dict(
        profiles='Fixed original segments, stored Q and positions; change only segment median drift coordinate. Default: MC uses first recorded event charge, data retains stored t_drift.',
        first_charge='Earliest finite ts_pps among all saved event hits, including track-rejected hits; not guaranteed to equal raw-event-builder first charge.',
        crossing='Selected unfiducialized track within IO group: delta_x >= gap-tolerance; optional max overspan. Candidate flag, not proof of face crossing.',
        anode='Earliest selected track hit unwrapped relative to event ts_start; includes threshold/integration delay and missing-endpoint bias.',
        external='Earliest associated event external trigger, unwrapped relative to ts_start; includes all event IO groups as event-t0 reconstruction does.',
        external_flow='external trigger minus configured offset (default 2 ticks); separate from raw external-trigger reference.',
        rollover='Nearest-period differences; assumes each event is shorter than half the clock period.',
        histograms='Hit-weighted; all eligible hits in denominator including under/overflow. Common plots require an external trigger on the same track population.',
        uncertainties='Whole-track bootstrap for profiles; no histogram error estimates.'))
    write_json(out/'manifest.json', manifest)
    time_edges = np.linspace(*a.timing_range_ticks, a.timing_bins+1)
    profile_edges = np.linspace(*a.profile_range_ticks, a.bins+1)
    profiles, histograms, offsets, sources, inputs, origins, clocks = {}, {}, {}, [], {}, {}, {}
    try:
        identity = file_identity(a.segments)
        manifest['segment_input'] = identity
        with h5py.File(a.segments) as seg, (out/'crossing_flags.csv').open('w', newline='') as flags, (out/'event_origins.csv').open('w', newline='') as event_file:
            if seg.attrs.get('status') != 'complete':
                raise ValueError('Incomplete segments')
            config = json.loads(seg.attrs['settings'])
            manifest['segment_settings'] = config
            event_writer = csv.writer(event_file)
            event_writer.writerow(['sample','file_id','event','ts_start','first_charge_minus_start_ticks',
                                   'external_minus_start_ticks','finite_saved_hits','external_triggers'])
            writer = csv.writer(flags)
            writer.writerow(['sample', 'file_id', 'event', 'track', 'io_group', 'hits', 'gap_cm', 'delta_x_cm',
                             'crossing', 'overlong', 'ts_start', 'anode_minus_start_ticks', 'external_minus_start_ticks', 'n_external_triggers'])
            for sid in sorted(seg['samples'], key=int):
                s = seg['samples'][sid]
                kind = s.attrs['sample_kind']
                if int(sid) != {'data': 0, 'mc': 1}.get(kind):
                    raise ValueError('Unsupported sample identity')
                path = getattr(a, kind+'_selection') or s.attrs['input_file']
                fi = file_identity(path)
                if fi['size'] != s.attrs['input_size_bytes'] or fi['mtime_ns'] != s.attrs['input_mtime_ns']:
                    raise ValueError('Selection identity changed')
                inputs[kind] = fi
                sources.append((kind, kind, path))
                profiles[kind] = Profiles(profile_edges)
                profiles[kind+'_stored'] = Profiles(profile_edges)
                profiles[kind+'_ts_start'] = Profiles(profile_edges)
                histograms[kind] = {pop: {name: np.zeros(a.timing_bins, dtype=np.int64) for name in REFERENCES} for pop in ['all', 'common']}
                offsets[kind] = {n: [] for n in ['anode_minus_start', 'external_minus_start', 'anode_minus_external']}
                audit = Counter()
                origins[kind], clocks[kind] = scan_selection(path, kind, a, histograms[kind], audit, writer, event_writer, offsets[kind], time_edges)
                manifest.setdefault('samples', {})[kind] = dict(audit)
            periods = [c['crs_tick_us'] for per_sample in clocks.values() for c in per_sample.values()]
            if not periods or not np.allclose(periods, periods[0], rtol=1e-10, atol=0):
                raise ValueError('Data/MC CRS tick periods differ')
            manifest['clocks_geometry'] = clocks
            def observe(part, rows, members):
                kind = 'data' if int(rows[0]['sample_id']) == 0 else 'mc'
                key = (int(rows[0]['file_id']), int(rows[0]['source_event_row']))
                if any(np.any(~np.isfinite(part[k]) | (part[k] < 0)) for k in PIXEL_KEYS):
                    raise ValueError('Invalid pixel address')
                pixels = [len(np.unique(part[m][PIXEL_KEYS])) for m in members]
                stored = rows['t_drift']
                profiles[kind+'_stored'].add(rows, pixels, stored)
                event = origins[kind][key]
                times = delta(part['ts_pps'], event['start'], clocks[kind][key[0]]['rollover_ticks'])
                medians = np.array([np.median(times[m]) for m in members])
                profiles[kind+'_ts_start'].add(rows, pixels, medians)
                reference = a.mc_time_origin if kind == 'mc' else a.data_time_origin
                new = (stored if reference == 'stored' else medians if reference == 'ts-start'
                       else medians-event['first_charge_offset'])
                profiles[kind].add(rows, pixels, new)
            print('Reconstructing and verifying original segment memberships...', flush=True)
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                rebuilt_path = Path(tmp)/'segments.hdf5'
                build_segments(sources, rebuilt_path, config, observer=observe)
                with h5py.File(rebuilt_path) as rebuilt:
                    verify_tables(seg, rebuilt)
            manifest['segment_table_verified'] = True
        results = {}
        for kind, p in profiles.items():
            n, tracks, mean, err = p.summarize(a.bootstrap_samples, a.bootstrap_seed+int(kind.startswith('mc')))
            results[kind] = mean, err
            csv_write(out/(kind+'_profiles.csv'), ['low_ticks', 'high_ticks', 'segments', 'tracks']+METRICS+[m+'_error' for m in METRICS],
                      np.column_stack([profile_edges[:-1], profile_edges[1:], n, tracks, mean, err]))
            manifest.setdefault('profile_audits', {})[kind] = dict(p.audit)
        centers = (profile_edges[:-1]+profile_edges[1:])/2
        for j, metric in enumerate(METRICS):
            fig, ax = plt.subplots(figsize=(8, 5))
            for kind, color in [('data', '#2ca02c'), ('mc', '#ff7f0e')]:
                if kind not in results:
                    continue
                mean, err = results[kind]
                reference = a.mc_time_origin if kind == 'mc' else a.data_time_origin
                label = kind.upper()+': '+reference
                ax.errorbar(centers, mean[:, j], yerr=err[:, j], fmt='o-', color=color, label=label)
            if 'mc_ts_start' in results and a.mc_time_origin != 'ts-start':
                ax.plot(centers, results['mc_ts_start'][0][:, j], ':', color='#0072B2', label='MC: event ts_start')
            if 'mc_stored' in results:
                ax.plot(centers, results['mc_stored'][0][:, j], '--', color='gray', label='MC: original stored t_drift')
            ax.set(xlabel='Segment median drift-time estimate [CRS ticks]', ylabel=LABELS[j])
            ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
            fig.savefig(out/(metric+'.pdf')); plt.close(fig)
        for kind, populations in histograms.items():
            for pop, hist in populations.items():
                audit = manifest['samples'][kind].get('histograms', {}).get(pop, {})
                csv_write(out/f'{kind}_timing_{pop}.csv', ['low_ticks', 'high_ticks']+REFERENCES,
                          np.column_stack([time_edges[:-1], time_edges[1:], *hist.values()]))
                fig, ax = plt.subplots(figsize=(9, 5))
                for name in REFERENCES:
                    n = audit.get(name, {}).get('hits', 0)
                    ax.stairs(hist[name]/max(1, n), time_edges, label=f'{name}: {n:,} hits')
                if not any(v.get('hits', 0) for v in audit.values()):
                    ax.text(.5, .5, 'No eligible crossing-track hits', transform=ax.transAxes, ha='center')
                ax.set(xlabel='Hit drift-time estimate [CRS ticks]', ylabel='Fraction of eligible hits / bin',
                       title=f'{kind}: '+('common external-trigger population' if pop == 'common' else 'available populations'))
                ax.legend(); fig.tight_layout(); fig.savefig(out/f'{kind}_timing_{pop}.pdf'); plt.close(fig)
        # Compare data and MC on the same reference, rather than only references within a sample.
        for name in REFERENCES:
            fig, ax = plt.subplots(figsize=(8, 5))
            for kind, pops in histograms.items():
                n = manifest['samples'][kind].get('histograms', {}).get('all', {}).get(name, {}).get('hits', 0)
                ax.stairs(pops['all'][name]/max(n, 1), time_edges, label=f'{kind}: {n:,} hits')
            ax.set(xlabel='Hit drift-time estimate [CRS ticks]', ylabel='Fraction of eligible hits / bin', title=name+' reference')
            ax.legend(); fig.tight_layout(); fig.savefig(out/f'data_mc_timing_{name}.pdf'); plt.close(fig)
        # Track-level origin offsets directly test whether the anode estimator equals ts_start.
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        offset_rows = []
        for ax, name in zip(axes, ['anode_minus_start', 'external_minus_start', 'anode_minus_external']):
            for kind, per_sample in offsets.items():
                vals = np.asarray(per_sample[name])
                counts = np.histogram(vals, time_edges)[0]
                ax.stairs(counts/max(1, len(vals)), time_edges, label=f'{kind}: {len(vals):,} tracks')
                offset_rows.extend([kind, name, lo, hi, int(count)] for lo, hi, count in zip(time_edges[:-1], time_edges[1:], counts))
                manifest.setdefault('offset_audits', {}).setdefault(kind, {})[name] = dict(
                    tracks=len(vals), below_range=int((vals<time_edges[0]).sum()), above_range=int((vals>time_edges[-1]).sum()))
            ax.set(xlabel=name+' [ticks]', ylabel='Fraction of eligible track groups / bin'); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out/'t0_offsets.pdf'); plt.close(fig)
        csv_write(out/'t0_offsets.csv', ['sample', 'difference', 'low_ticks', 'high_ticks', 'tracks'], offset_rows)
        if file_identity(a.segments) != identity or any(file_identity(i['path']) != i for i in inputs.values()):
            raise ValueError('Input changed')
        manifest.update(status='complete', inputs=inputs, source_hashes=code_hashes([
            'analysis/t0_comparison.py', 'analysis/segments.py', 'pixel_dqdx/segments.py']))
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(out/'manifest.json', manifest)
    print('Complete:', out, flush=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segments', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--data-selection'); p.add_argument('--mc-selection')
    p.add_argument('--drift-length-cm', type=float, help='Override per-source geometry_info/max_drift_distance [cm]')
    p.add_argument('--crossing-tolerance-cm', type=float, default=1.)
    p.add_argument('--max-overspan-cm', type=float, help='Optional upper bound: delta_x <= gap + this value; default no upper cut')
    p.add_argument('--data-time-origin', choices=['stored', 'ts-start', 'first-charge'], default='stored')
    p.add_argument('--mc-time-origin', choices=['ts-start', 'first-charge'], default='first-charge')
    p.add_argument('--ext-trig-offset-ticks', type=float, default=2., help='Offset for extra external_flow reference, not raw external reference')
    p.add_argument('--profile-range-ticks', type=float, nargs=2, default=[0., 5000.])
    p.add_argument('--timing-range-ticks', type=float, nargs=2, default=[-1000., 6000.])
    p.add_argument('--bins', type=int, default=9)
    p.add_argument('--timing-bins', type=int, default=140)
    p.add_argument('--bootstrap-samples', type=int, default=1000, help='0 disables profile error estimates')
    p.add_argument('--bootstrap-seed', type=int, default=12345)
    return p


if __name__ == '__main__':
    run(build_parser().parse_args())
