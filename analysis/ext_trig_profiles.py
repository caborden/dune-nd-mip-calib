"""Profile fixed segments in events whose saved FLOW t0 type is EXT_TRIG."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

from .hit_diagnostics import verify_tables
from .io import code_hashes, file_identity, runtime_versions, write_json
from .segments import build_segments
from .selection_hits import PIXEL_KEYS
from .t0_comparison import METRICS, Profiles, clock_geometry, csv_write, delta
from .t0_plots import MULTI_METRICS, render


class TriggerProfiles(Profiles):
    # Each track/bin holds the original six sums, then M and hits on those M pixels.
    width = 8
    denominators = Profiles.denominators + [0, 6]

    def contributions(self, n, q, counts):
        multi = counts[counts >= 2]
        return super().contributions(n, q, len(counts)) + [len(multi), multi.sum()]


def identity(row):
    return int(row['file_id']), int(row['source_event_row'])


def records(dataset):
    for start in range(0, len(dataset), 8192):
        yield from dataset[start:start + 8192]


def scan(selection, sample, writer):
    clocks = clock_geometry(selection, None)
    types = {}
    for fid, src in selection['sources'].items():
        lookup = src['metadata/combined/t0'].attrs['type_lookup']
        types[int(fid)] = {int(lookup[k].item()): k for k in lookup.dtype.names}
    zeros = {}
    for row in records(selection['events/t0']):
        key = identity(row)
        if key in zeros:
            raise ValueError(f'Duplicate t0 for {sample} {key}')
        zeros[key] = row['type'], row['ts']
    triggers = defaultdict(list)
    for row in records(selection['events/ext_trigs']):
        triggers[identity(row)].append(row['ts'])
    retained = {}
    audit = Counter()
    for ev in records(selection['events/data']):
        key = identity(ev)
        typ, stored = zeros.pop(key)
        name = types[key[0]][typ]
        audit['events_' + name] += 1
        times = triggers.pop(key, [])
        if len(times) != ev['n_ext_trigs']:
            raise ValueError(f'Trigger count disagrees with event record for {sample} {key}')
        start = ev['ts_start']
        period = clocks[key[0]]['rollover_ticks']
        stored_rel = delta([stored], start, period)[0]
        if name == 'NONE' and stored_rel != 0:
            raise ValueError(f'NONE t0 minus start = {stored_rel} ticks for {sample} {key}')
        if name != 'EXT_TRIG':
            continue
        if not times:
            raise ValueError(f'Missing EXT_TRIG timestamp for {sample} {key}')
        relative = delta(times, start, period)
        earliest = relative.min()
        offset = earliest - stored_rel
        if not np.isclose(offset, 2, atol=1e-6, rtol=0):
            raise ValueError(f'Earliest trigger minus stored t0 = {offset} ticks for {sample} {key}')
        hits = selection['events/hits'][int(ev['hit_start']):int(ev['hit_stop'])]
        if np.any(hits['file_id'] != key[0]) or np.any(hits['source_event_row'] != key[1]):
            raise ValueError(f'Hit range crosses event for {sample} {key}')
        reference = earliest - 2
        drift = delta(hits['ts_pps'], start, period) - reference
        if not np.allclose(drift, hits['t_drift'], rtol=0, atol=1e-5):
            raise ValueError(f'Hit drift disagrees with trigger reference for {sample} {key}')
        tracks = np.unique(hits['selected_track_id'][hits['selected_track_id'] >= 0])
        audit['selected_tracks_EXT_TRIG'] += len(tracks)
        retained[key] = start, reference, period
        writer.writerow([sample, *key, start, stored, len(times), earliest, offset,
                         len(tracks), len(hits), np.max(abs(drift-hits['t_drift']), initial=0)])
    if zeros or triggers:
        raise ValueError(f'Unassociated t0 or trigger rows for {sample}')
    if not retained:
        raise ValueError(f'No EXT_TRIG events in {sample}')
    return retained, clocks, audit


def run(args):
    out = Path(args.output_dir)
    edges = np.linspace(*args.profile_range_ticks, args.bins + 1)
    if (args.bins < 1 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0)
            or args.bootstrap_samples < 2 or args.bootstrap_seed < 0):
        raise ValueError('Invalid binning or bootstrap settings')
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', settings=vars(args), samples={}, clocks={}, inputs={},
                    reference='Stored FLOW type_lookup EXT_TRIG; earliest associated event trigger '
                              'across IO groups minus 2 CRS ticks; nearest-period unwrap about ts_start.',
                    estimate='Segment means except hits_per_multi_hit_pixel. Bootstrap whole (file_id, source_event_row, track_id) tracks.',
                    multi_hit_pixels='Mean number of full pixel addresses with >=2 hits per segment, including zeros.',
                    hits_per_multi_hit_pixel='All hits on those addresses / qualifying pixel-segment instances in the bin, including first hits. Undefined for zero denominator.')
    write_json(out/'manifest.json', manifest)
    profiles = {kind: TriggerProfiles(edges) for kind in ['data', 'mc']}
    origins = {}
    sources = []
    try:
        manifest['inputs']['segments'] = file_identity(args.segments)
        with h5py.File(args.segments) as original, (out/'event_timing.csv').open('w', newline='') as ef:
            if original.attrs['status'] != 'complete' or set(original['samples']) != {'0', '1'}:
                raise ValueError('Expected complete data and MC segment table')
            events = csv.writer(ef)
            events.writerow(['sample','file_id','source_event_row','ts_start','stored_t0','triggers',
                             'earliest_minus_start_ticks','earliest_minus_stored_t0_ticks',
                             'selected_tracks','hits_checked','max_abs_hit_drift_residual_ticks'])
            for sid, kind in enumerate(profiles):
                meta = original[f'samples/{sid}'].attrs
                if meta['sample_kind'] != kind:
                    raise ValueError('Unexpected sample identity')
                path = getattr(args, kind+'_selection') or meta['input_file']
                info = file_identity(path)
                if (info['size'], info['mtime_ns']) != (meta['input_size_bytes'], meta['input_mtime_ns']):
                    raise ValueError(f'{kind} selection differs from segment provenance')
                manifest['inputs'][kind] = info
                sources.append((kind, kind, path))
                with h5py.File(path) as selection:
                    origins[kind], clocks, counts = scan(selection, kind, events)
                manifest['samples'][kind] = dict(counts)
                manifest['clocks'][kind] = clocks
            ticks = [v['crs_tick_us'] for clocks in manifest['clocks'].values() for v in clocks.values()]
            if not np.allclose(ticks, ticks[0], rtol=1e-10, atol=0):
                raise ValueError('Tick units differ across input sources')
            config = json.loads(original.attrs['settings'])
            with tempfile.TemporaryDirectory(dir=out) as tmp, (out/'segment_population.csv').open('w', newline='') as pf:
                pop = csv.writer(pf)
                pop.writerow(['sample','file_id','source_event_row','track_id','group','median_drift_ticks',
                              'theta_deg','phi_deg','x_cm','y_cm','z_cm'])

                def observe(part, rows, members):
                    kind = ('data', 'mc')[rows[0]['sample_id']]
                    key = identity(rows[0])
                    if key not in origins[kind]:
                        return
                    start, reference, period = origins[kind][key]
                    times = delta(part['ts_pps'], start, period) - reference
                    medians, pixels = [], []
                    if len(rows) != len(members):
                        raise ValueError(f'Segment membership list length mismatch for {kind} {key}')
                    for row, indices in zip(rows, members):
                        hits = part[indices]
                        if len(hits) != row['nhits'] or hits['Q'].sum() != row['dq']:
                            raise ValueError(f'Segment member count or charge mismatch for {kind} {key}')
                        if any(np.any(~np.isfinite(hits[k]) | (hits[k] < 0)) for k in PIXEL_KEYS):
                            raise ValueError(f'Invalid pixel address for {kind} {key}')
                        t = np.median(times[indices])
                        medians.append(t)
                        pixels.append(np.unique(hits[PIXEL_KEYS], return_counts=True)[1])
                        pop.writerow([kind, *key, row['track_id'], row['group'].decode(), t,
                                      *[row[k] for k in ('theta','phi','x','y','z')]])
                    profiles[kind].add(rows, pixels, medians)

                rebuilt = Path(tmp)/'segments.hdf5'
                build_segments(sources, rebuilt, config, observer=observe)
                with h5py.File(rebuilt) as check:
                    verify_tables(original, check)
            manifest['segment_table_verified'] = True
        for sid, (kind, profile) in enumerate(profiles.items()):
            n, tracks, means, errors = profile.summarize(args.bootstrap_samples, args.bootstrap_seed+sid)
            metrics = METRICS + MULTI_METRICS
            totals = np.zeros((args.bins, 3), dtype=np.int64)
            for track in profile.tracks.values():
                totals[:, :2] += track[:, 6:8].astype(np.int64)
                totals[:, 2] += track[:, 6] > 0
            csv_write(out/(kind+'_profiles.csv'), ['low_ticks','high_ticks','segments','tracks'] +
                      metrics + [m+'_error' for m in metrics] +
                      ['multi_hit_pixel_instances', 'hits_on_multi_hit_pixels', 'tracks_with_multi_hit_pixels'],
                      np.column_stack([edges[:-1],edges[1:],n,tracks,means,errors,totals]))
            counts = manifest['samples'][kind]
            for field in ('segments','below_range','above_range','included_segments'):
                counts[field] = profile.audit[field]
            included = [key for key, sums in profile.tracks.items() if sums[:,0].any()]
            for label, keys in [('with_segments', profile.tracks), ('in_range', included)]:
                counts['tracks_'+label] = len(keys)
                counts['events_'+label] = len({key[:2] for key in keys})
            print(kind, counts, flush=True)
        render(out, out, manifest)
        if any(file_identity(i['path']) != i for i in manifest['inputs'].values()):
            raise ValueError('Input changed during run')
        manifest.update(status='complete', runtime=runtime_versions(), source_hashes=code_hashes([
            'analysis/ext_trig_profiles.py','analysis/t0_comparison.py','analysis/t0_plots.py',
            'analysis/hit_diagnostics.py','analysis/segments.py','pixel_dqdx/segments.py']))
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(out/'manifest.json', manifest)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segments', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--data-selection')
    p.add_argument('--mc-selection')
    p.add_argument('--profile-range-ticks', nargs=2, type=float, default=[0., 5000.])
    p.add_argument('--bins', type=int, default=9)
    p.add_argument('--bootstrap-samples', type=int, default=1000)
    p.add_argument('--bootstrap-seed', type=int, default=12345)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
