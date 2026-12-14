"""Draw the paired dQ/dx mosaic from a verified EXT_TRIG profile run."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

from . import dqdx_drift_mosaic
from .io import code_hashes, file_identity, write_json


def selected_segments(original, directory, manifest, kind, sid):
    """Recover the original rows in the order used by the verified replay."""
    events = defaultdict(set)
    with (directory/'event_timing.csv').open(newline='') as stream:
        for event in csv.DictReader(stream):
            if event['sample'] != kind:
                continue
            fid = int(event['file_id'])
            eid = int(event['source_event_row'])
            offset = float(event['earliest_minus_stored_t0_ticks'])
            if (eid in events[fid] or int(event['triggers']) < 1
                    or not np.isclose(offset, 2, atol=1e-6, rtol=0)):
                raise ValueError(f'Invalid trigger record for {kind}/{fid}/{eid}')
            events[fid].add(eid)
    audit = manifest['samples'][kind]
    if sum(map(len, events.values())) != audit['events_EXT_TRIG']:
        raise ValueError(f'{kind} trigger count differs from manifest')

    table = original['segments/data']
    selected = []
    for start in range(0, len(table), 100000):
        rows = table[start:start+100000]
        rows = rows[rows['sample_id'] == sid]
        keep = np.zeros(len(rows), dtype=bool)
        for fid in np.unique(rows['file_id']):
            if fid in events:
                mask = rows['file_id'] == fid
                keep[mask] = np.isin(rows['source_event_row'][mask], list(events[fid]))
        if keep.any():
            selected.append(rows[keep])
    if not selected or sum(map(len, selected)) != audit['segments']:
        raise ValueError(f'{kind} triggered segment count differs from manifest')
    rows = np.concatenate(selected)
    # The profile CSV includes all triggered segments, including drift tails.
    with (directory/'segment_population.csv').open(newline='') as stream:
        population = [r for r in csv.DictReader(stream) if r['sample'] == kind]
    if len(population) != len(rows):
        raise ValueError(f'{kind} segment population length mismatch')
    for field in ('file_id', 'source_event_row', 'track_id', 'group'):
        values = np.asarray([r[field] for r in population], dtype=rows.dtype[field])
        if not np.array_equal(rows[field], values):
            raise ValueError(f'{kind} segment identity mismatch in {field}')
    for axis in 'xyz':
        positions = np.array([float(r[axis+'_cm']) for r in population])
        if not np.allclose(rows[axis], positions, rtol=1e-12, atol=1e-12):
            raise ValueError(f'{kind} segment position mismatch in {axis}')
    times = np.array([float(r['median_drift_ticks']) for r in population])
    if not np.allclose(rows['t_drift'], times, atol=1e-5, rtol=0):
        raise ValueError(f'{kind} stored and EXT_TRIG segment times disagree')
    rows['t_drift'] = times
    return rows


def run(segments, profiles, output_dir, label, write_png=False):
    directory = Path(profiles)
    out = Path(output_dir)
    inputs = {name: file_identity(directory/name) for name in
              ('manifest.json', 'event_timing.csv', 'segment_population.csv')}
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('status') != 'complete' or not manifest.get('segment_table_verified'):
        raise ValueError('Expected a complete, verified EXT_TRIG profile run')
    inputs['segments'] = file_identity(segments)
    if inputs['segments'] != manifest['inputs']['segments']:
        raise ValueError('Segments differ from the verified EXT_TRIG input')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        # Supply the standard mosaic renderer with a compact paired segment table.
        subset = Path(tmp)/'segments.hdf5'
        with h5py.File(segments) as original, h5py.File(subset, 'x') as dest:
            if original.attrs['status'] != 'complete':
                raise ValueError('Incomplete segment table')
            parts = []
            for sid, kind in enumerate(('data', 'mc')):
                sample = original[f'samples/{sid}']
                if sample.attrs['sample_kind'] != kind:
                    raise ValueError('Unexpected sample order')
                target = dest.require_group(f'samples/{sid}')
                target.attrs.update(sample_kind=kind, input_file=sample.attrs['input_file'])
                for fid, clock in manifest['clocks'][kind].items():
                    key = f'sources/{fid}/metadata/run_info'
                    tick = sample[key].attrs['crs_ticks']
                    if float(tick) != clock['crs_tick_us']:
                        raise ValueError(f'Clock mismatch for {kind}/{fid}')
                    target.require_group(key).attrs['crs_ticks'] = tick
                parts.append(selected_segments(original, directory, manifest, kind, sid))
            dest.create_dataset('segments/data', data=np.concatenate(parts))
            dest.attrs.update(status='complete', settings=original.attrs['settings'])
        if any(file_identity(info['path']) != info for info in inputs.values()):
            raise ValueError('Input changed while selecting triggered segments')
        result = dqdx_drift_mosaic.run(subset, subset, Path(tmp)/'plot',
                                        label=label+' (EXT_TRIG only)', write_csv=True, write_png=write_png)
        result.update(inputs=inputs, reference=manifest['reference'], samples=manifest['samples'])
        result['source_hashes'].update(code_hashes(['analysis/ext_trig_mosaic.py']))
        write_json(Path(tmp)/'plot/analysis.json', result)
        if out.exists():
            raise FileExistsError(out)
        (Path(tmp)/'plot').rename(out)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', required=True)
    parser.add_argument('--profiles', required=True, help='Completed ext_trig_profiles directory')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--label', default='Data / MC')
    parser.add_argument('--write-png', action='store_true')
    result = run(**vars(parser.parse_args()))
    for sample, audit in result['audits'].items():
        print(sample, 'triggered segments', audit['total'], 'displayed by drift bin', audit['displayed_by_drift_bin'])
