"""Trace PRC8 focus candidates from translated skim deposits to cleaned FLOW hits."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from track_output_hdf5 import HITS, linked_rows, take_rows
from .io import code_hashes, file_identity, read_json, runtime_versions, write_json
from .selection_residuals import Endpoints, PITCH, HEIGHT, EXPECTED, regions, row_steps
from .track_angles import angles

PACKETS = 'charge/packets'
RAW = 'charge/raw_events'
EVENTS = 'charge/events'
IDS = ('file_id', 'source_event_row', 'cluster_id')
STAGES = ('truth', 'active', 'larnd', 'flow_all', 'event', 'prompt', 'raw', 'clean')
LAYOUT_SHA = '12cce4593b2f2b6b32f79b41de95fcca89032a526bcdd638f1d5908626ee88e6'
BLOCK = 16384


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write_table(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def key(r):
    return tuple(int(r[k]) for k in IDS)


def focus_rows(selection, directory, expected):
    manifest = read_json(directory/'manifest.json')
    check(manifest['flow_endpoints'] and manifest['inputs']['mc'] == file_identity(selection.filename),
          'Residual manifest does not match MC selection')
    with (directory/'mc_focus.csv').open() as stream:
        records = list(csv.DictReader(stream))
    saved = {key(r): r for r in records}
    check(len(saved) == len(records) == expected == manifest['samples']['mc']['focus_pre'],
          'Unexpected or duplicate focus candidates')
    found = []
    ds = selection['candidates/data']
    for i in range(0, len(ds), BLOCK):
        rows = ds[i:i+BLOCK]
        rows = rows[rows['pass_clean']]
        a = angles(rows['physical_axis'])
        for r in rows[regions(a['azimuth'], a['drift_z'])['focus']]:
            s = saved.pop(key(r))
            check((str(bool(r['D'])) == s['D_29'] and abs(r['flow_cm']-float(s['flow_cm'])) < 1e-5),
                  f'Focus mismatch {key(r)}')
            found.append((r, s))
    check(not saved, 'Missing candidates in selection')
    return found, manifest['samples']['mc']['y_centers_cm']


def pixel_map(layout_path):
    content = Path(layout_path).read_bytes()
    check(hashlib.sha256(content).hexdigest() == LAYOUT_SHA, 'Unexpected PRC8 pixel layout')
    layout = yaml.safe_load(content)
    # Single tile, positive y orientation. YAML keys are chip*1000 + channel.
    check(layout['tile_orientations'][1][1] == 1, 'Wrong tile orientation')
    return {int(k): int(v[1]) for k, v in layout['chip_channel_to_position'].items()}


def pixel_rows(packets, mapping):
    return np.array([mapping[int(p['chip_id'])*1000 + int(p['channel_id'])] for p in packets], int)


def coverage(rows):
    rows = np.unique(rows)
    check(len(rows) and rows.min() >= 0 and rows.max() < 80, 'Empty or invalid row coverage')
    return int(rows.min()), int(79-rows.max()), len(rows)


def clip(seg, bounds):
    """Slab intersection, retaining segment identity and ordering."""
    a, b = [np.column_stack([seg[k+suffix] for k in 'xyz']).astype(float)
            for suffix in ('_start','_end')]
    delta = b-a
    enter, leave = np.zeros(len(a)), np.ones(len(a))
    valid = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    for i, (lo, hi) in enumerate(bounds):
        moving = delta[:, i] != 0
        valid &= moving | ((a[:, i] > lo) & (a[:, i] < hi))
        t = (np.array([lo, hi])[:, None] - a[moving, i])/delta[moving, i]
        enter[moving] = np.maximum(enter[moving], t.min(0))
        leave[moving] = np.minimum(leave[moving], t.max(0))
    keep = valid & (leave > enter)
    return keep, a+enter[:, None]*delta, a+leave[:, None]*delta


def deposit_rows(a, b, bottom):
    # A segment ending exactly on a row edge occupies only the approached side.
    low = np.floor((np.minimum(a[:, 1], b[:, 1])-bottom)/PITCH)
    high = np.ceil((np.maximum(a[:, 1], b[:, 1])-bottom)/PITCH)-1
    lo = low.clip(0, 79).astype(int)
    hi = np.maximum(lo, high.clip(0, 79).astype(int))
    return coverage(np.flatnonzero(np.cumsum(np.bincount(lo, minlength=81)
                                             -np.bincount(hi+1, minlength=81))[:80]))


def deposits(seg, larnd, bounds, record, segments):
    keep, a, b = clip(seg, bounds)
    check(keep.any(), 'Matched muon has no clipped deposits')
    seg, a, b = seg[keep], a[keep], b[keep]
    planes = {int(s['segment_id']): int(s['pixel_plane']) for s in larnd}
    plane = np.array([planes.get(int(s), -1) for s in seg['segment_id']])
    valid = plane == 0
    check(valid.any(), 'No valid TPC deposits for matched muon')
    midpoint = np.column_stack([seg[k] for k in 'xyz'])
    outside = ((midpoint < bounds[:, 0]-.02) | (midpoint > bounds[:, 1]+.02)).any(1)
    lengths = np.linalg.norm(a-b, axis=1)
    record.update(n_clipped=len(seg), absent_larnd=int((plane == -1).sum()),
                  invalid_plane=int(((plane != -1) & ~valid).sum()),
                  outside_midpoint=int(outside.sum()), invalid_outside=int((~valid & outside).sum()),
                  lost_path_cm=lengths[~valid].sum(), path_cm=lengths.sum(),
                  median_segment_cm=np.median(lengths), max_segment_cm=lengths.max())
    stages = {}
    for name, mask in [('truth', np.ones(len(seg), bool)), ('active', valid)]:
        y = np.r_[a[mask,1], b[mask,1]]
        record[name+'_min_y_cm'], record[name+'_max_y_cm'] = y.min(), y.max()
        stages[name] = deposit_rows(a[mask], b[mask], bounds[1,0])
    for i, s in enumerate(seg):
        segments.writerow([*[record[k] for k in IDS], s['segment_id'], plane[i], outside[i],
                           s['y_start'], s['y_end'], a[i,1], b[i,1], lengths[i]])
    return stages


def selected_segments(ds, tid):
    pieces = []
    for i in range(0, len(ds), BLOCK):
        chunk = ds[i:i+BLOCK]
        subset = chunk[chunk['file_traj_id'] == tid]
        if len(subset):
            pieces.append(subset)
    check(pieces, f'Missing file trajectory {tid} in {ds.file.filename}')
    return np.concatenate(pieces)


def packet_mask(assn, ids):
    return ((assn['fraction'] > 0) & np.isin(assn['segment_ids'], ids)).any(axis=1)


def packet_rows(packets, fractions, ids, mapping):
    check(len(packets) == len(fractions), 'Packet/association tables are not aligned')
    rows = Counter()
    for i in range(0, len(packets), BLOCK):
        mask = packet_mask(fractions[i:i+BLOCK], ids)
        if mask.any():
            p = packets[i:i+BLOCK][mask]
            rows.update(pixel_rows(p[p['packet_type'] == 1], mapping))
    return rows


def match(skim, fractions):
    """Each linked packet votes by its positive segment fractions, not deposited energy."""
    ok = (fractions['segment_ids'] >= 0) & (fractions['fraction'] > 0)
    ids, inv = np.unique(fractions['segment_ids'][ok], return_inverse=True)
    check(len(ids), 'No positive packet truth associations')
    # remap_event packs consecutive segment IDs. Verify before using them as offsets.
    seg = take_rows(skim['segments'], ids)
    check(np.array_equal(seg['segment_id'], ids), 'Skim segment IDs are not packed')
    score = Counter()
    for s, weight in zip(seg, np.bincount(inv, weights=fractions['fraction'][ok])):
        if abs(int(s['pdg_id'])) == 13:
            score[int(s['file_traj_id'])] += weight
    check(score, 'No muon contributed to cleaned hits')
    tid, best = score.most_common(1)[0]
    check(best > sum(score.values())/2 or len(score) == 1, 'Ambiguous muon match')
    event, = np.unique(seg['event_id'][seg['file_traj_id'] == tid])
    prov = json.loads(skim['provenance/events'][int(event)])
    check(prov['output_event_id'] == event, 'Skim event provenance mismatch')
    old, = [row[0] for row in prov['id_maps']['trajectories'] if row[3] == tid]
    passing = {m['source_file_traj_id']: m for m in prov['muons']}
    return dict(file_traj_id=tid, skim_event=int(event), source_traj_id=old,
                source_event=prov['source_event_id'], source_index=prov['source_index'],
                translation_index=prov['translation_index'], shift_y_cm=prov['shift_cm'][1],
                skim_qualifier=old in passing, skim_chord_cm=passing.get(old, {}).get('chord_cm'),
                muon_count=len(score), match_share=best/fractions['fraction'][ok].sum())


def event_links(flow, event, replay, mapping, low):
    # Pinned FLOW reserves the same slice for events and raw_events; verify the link.
    base = f'{RAW}/ref/{EVENTS}'
    if base+'/ref' in flow:
        check(linked_rows(flow, RAW, EVENTS, event).tolist() == [event], 'Raw event link mismatch')
    else:
        check(linked_rows(flow, EVENTS, RAW, event).tolist() == [event], 'Event link mismatch')
    packets = linked_rows(flow, RAW, PACKETS, event)
    hits = linked_rows(flow, EVENTS, HITS, event)
    prompt = take_rows(flow[HITS+'/data'], hits)
    links = [linked_rows(flow, HITS, PACKETS, int(i)) for i in hits]
    check(all(len(x) == 1 for x in links), 'Expected one packet per calibrated prompt hit')
    linked = np.array([x[0] for x in links])
    check(np.isin(linked, packets).all(), 'Prompt packet outside raw event')
    ys = pixel_rows(take_rows(flow[PACKETS+'/data'], linked), mapping)
    check(np.array_equal(ys, row_steps(prompt['y'].astype(float)-low)), 'Pixel mapping mismatch')
    raw, clean = [np.isin(prompt['id'], ids) for ids in (replay.raw_ids, replay.clean_ids)]
    check(raw.sum() == len(replay.raw_ids) and clean.sum() == len(replay.clean_ids),
          'Hit ID mismatch')
    return packets, linked, ys, raw, clean


def audit_one(r, saved, replay, flow, skim, larnd, bounds, mapping, segment_writer):
    gaps, low, high = replay.measure(r)
    check(all(gaps[k] == int(saved[k]) for k in gaps), f'Endpoint mismatch {key(r)}')
    packets, linked, ys, raw, clean = event_links(flow, int(r['source_event_row']), replay,
                                                 mapping, replay.lo)
    raw_meta = flow[RAW].attrs
    frac_name = raw_meta.get('mc_packet_fraction_dset_name', 'mc_truth/packet_fraction')
    if isinstance(frac_name, bytes):
        frac_name = frac_name.decode()
    frac = flow[frac_name+'/data']
    check(len(frac) == len(flow[PACKETS+'/data']), 'Unexpected FLOW fraction ordering')
    rec = dict(zip(IDS, key(r)))
    rec.update({k: saved[k] for k in ('D_29','flow_cm','phi_deg','theta_deg','drift_cm')})
    rec.update(match(skim, take_rows(frac, np.unique(linked[clean]))))
    tid = rec['file_traj_id']
    seg = selected_segments(skim['segments'], tid)
    active = selected_segments(larnd['segments'], tid)
    check(np.isin(active['segment_id'], seg['segment_id']).all(), 'Inconsistent larnd trajectory')
    stages = deposits(seg, active, bounds, rec, segment_writer)
    ids = seg['segment_id']
    for name, ds, assn in [('larnd', larnd['packets'], larnd['mc_packets_assn']),
                            ('flow_all', flow[PACKETS+'/data'], frac)]:
        rows = packet_rows(ds, assn, ids, mapping)
        rec[name+'_packets'] = sum(rows.values())
        stages[name] = coverage(list(rows))
    ep = take_rows(flow[PACKETS+'/data'], packets)
    event_mask = packet_mask(take_rows(frac, packets), ids) & (ep['packet_type'] == 1)
    rec['event_packets'] = int(event_mask.sum())
    stages['event'] = coverage(pixel_rows(ep[event_mask], mapping))
    associated = np.isin(linked, packets[event_mask])
    for name, mask in [('prompt', np.ones(len(ys), bool)), ('raw', raw), ('clean', clean)]:
        stages[name] = coverage(ys[mask & associated])
        rec[name+'_associated'] = int((mask & associated).sum())
        rec[name+'_total'] = int(mask.sum())
        for field, value in zip(('lower','upper','rows'), coverage(ys[mask])):
            rec[f'{name}_inclusive_{field}'] = value
    check((rec['clean_inclusive_lower'], rec['clean_inclusive_upper']) ==
          (gaps['lower_rows'], gaps['upper_rows']), 'Inclusive endpoint mismatch')
    for stage in STAGES:
        for field, value in zip(('lower','upper','rows'), stages[stage]):
            rec[f'{stage}_{field}'] = value
    # A gap can close again (e.g. charge sharing), so also record the onset
    # of the final uninterrupted run of >=2 missing rows.
    missing = [sum(stages[k][:2]) >= 2 for k in STAGES]
    rec['first_ge2'] = next((k for k, flag in zip(STAGES, missing) if flag), 'none')
    rec['persistent_ge2'] = next((k for i,k in enumerate(STAGES) if all(missing[i:])), 'none')
    rec['inclusive_difference'] = stages['clean'][:2] != (gaps['lower_rows'], gaps['upper_rows'])
    return rec


def summarize(out, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    steps = list(zip(STAGES, STAGES[1:]))
    summaries, changes = [], []
    for rec in records:
        for start, end in steps:
            changes.append(dict(zip(IDS, key(rec)), before=start, after=end, D_29=rec['D_29'],
                                lower=rec[end+'_lower']-rec[start+'_lower'],
                                upper=rec[end+'_upper']-rec[start+'_upper']))
    write_table(out/'changes.csv', changes)
    groups = {'all': records, 'pass29': [r for r in records if r['D_29']=='True'],
              'fail29': [r for r in records if r['D_29']=='False']}
    for group, rows in groups.items():
        if not rows:
            continue
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
        for ax, side in zip(axes, ('lower','upper')):
            gaps = np.array([[r[k+'_'+side] for k in STAGES] for r in rows])
            delta = np.diff(gaps, axis=1)
            loss, gain = np.maximum(delta, 0), np.minimum(delta, 0)
            x = np.arange(len(steps))
            ax.bar(x, loss.mean(0), color='#ba4c25', label='Lost')
            ax.bar(x, gain.mean(0), color='#157c87', label='Recovered')
            ax.axhline(0, color='0.4', lw=.6)
            ax.set_xticks(x, [f'{a} →\n{b}' for a,b in steps])
            ax.set_ylabel(f'{side.capitalize()} end, rows per candidate')
            ax.legend()
            for i, (a,b) in enumerate(steps):
                summaries.append(dict(group=group, side=side, before=a, after=b, n=len(rows),
                    mean_before=gaps[:,i].mean(), mean_after=gaps[:,i+1].mean(),
                    n_lost=int((delta[:,i]>0).sum()), lost=int(loss[:,i].sum()),
                    n_gained=int((delta[:,i]<0).sum()), gained=int(-gain[:,i].sum()),
                    mean_change=delta[:,i].mean()))
        fig.suptitle(f'Matched muon endpoint changes • {group} (N={len(rows)})')
        fig.savefig(out/f'changes_{group}.pdf')
        plt.close(fig)
    write_table(out/'summary.csv', summaries)
    write_table(out/'onset.csv', [
        dict(group=group, stage=k, first=sum(r['first_ge2']==k for r in rows),
             persistent=sum(r['persistent_ge2']==k for r in rows))
        for group, rows in groups.items() for k in (*STAGES, 'none')])
    by_shift = []
    for y in sorted({r['shift_y_cm'] for r in records}):
        rows = [r for r in records if r['shift_y_cm'] == y]
        by_shift.append(dict(shift_y_cm=y, n=len(rows), fail29=sum(r['D_29']=='False' for r in rows),
                        **{k: np.mean([r[k+'_lower']+r[k+'_upper'] for r in rows])
                           for k in STAGES}))
    write_table(out/'translations.csv', by_shift)


def run(selection, residuals, ledger, out, layout=None, expected=88):
    inputs = read_json(ledger)
    by_flow = {r['flow']: r for r in inputs}
    check(len(inputs) == len(by_flow), 'Duplicate FLOW paths in ledger')
    records, sources = [], []
    mapping = None
    with h5py.File(selection, 'r') as f:
        check(f.attrs['status']=='complete', 'Incomplete selection')
        found, limits = focus_rows(f, residuals, expected)
        check(abs(limits[1]-limits[0]-HEIGHT) < .001, 'Unexpected tile height')
        out.mkdir(parents=True)
        with closing(Endpoints(f, limits)) as replay, (out/'segments.csv').open('w', newline='') as stream:
            seg_writer = csv.writer(stream)
            seg_writer.writerow([*IDS,'segment_id','pixel_plane','midpoint_outside','start_y_cm',
                                 'end_y_cm','clipped_start_y_cm','clipped_end_y_cm','clipped_length_cm'])
            for fid in sorted({key(r)[0] for r,_ in found}):
                meta = f[f'sources/{fid}/metadata'].attrs
                check(all(meta.get(k)==v for k,v in EXPECTED.items()), 'Unexpected selector settings')
                row = by_flow[meta['input_file']]
                files = {k: file_identity(row[k]) for k in ('skim','larnd','flow')}
                for a,b in [('skim','larnd'), ('larnd','flow')]:
                    receipt = read_json(row[b]+'.receipt.json')
                    check(receipt == dict(input=files[a], output=files[b]), f'Stale {b} receipt')
                sources.append(dict(file_id=fid, ledger_index=row['index'], **files))
                print(f"Source {fid}, ledger {row['index']}, {len(records)}/{expected} done", flush=True)
                with h5py.File(row['skim'],'r') as skim, h5py.File(row['larnd'],'r') as larnd, \
                     h5py.File(row['flow'],'r') as flow:
                    check(skim.attrs['status']=='complete', 'Incomplete skim')
                    info = json.loads(skim['provenance'].attrs['run_json'])
                    bounds = np.array(info['active_bounds_cm'])
                    check(np.allclose(bounds[1], np.array(limits)+[-PITCH/2,PITCH/2], atol=.001, rtol=0),
                          'Truth bounds disagree with pixel centers')
                    reference = info['geometry_sources'][1]
                    check(reference['sha256']==LAYOUT_SHA, 'Skim used a different tile layout')
                    if mapping is None:
                        mapping = pixel_map(layout or reference['path'])
                    for r, saved in found:
                        if key(r)[0] == fid:
                            records.append(audit_one(r, saved, replay, flow, skim, larnd,
                                                     bounds, mapping, seg_writer))
    write_table(out/'candidates.csv', records)
    summarize(out, records)
    write_json(out/'manifest.json', dict(selection=file_identity(selection), ledger=file_identity(ledger),
               focus=file_identity(residuals/'mc_focus.csv'), residuals=file_identity(residuals/'manifest.json'),
               n=len(records), stages=STAGES, layout_sha256=LAYOUT_SHA, sources=sources,
               failed_29=sum(r['D_29']=='False' for r in records),
               inclusive_difference=int(sum(r['inclusive_difference'] for r in records)),
               nonqualifying=sum(not r['skim_qualifier'] for r in records),
               low_share=int(sum(r['match_share']<.5 for r in records)),
               runtime=runtime_versions(), code=code_hashes(['analysis/mc_endpoint_audit.py',
                    'analysis/selection_residuals.py','analysis/track_angles.py','analysis/io.py',
                    'track_output_hdf5.py','selection_presets.py'])))
    print(f'Completed {len(records)} candidates in {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('selection','residuals','ledger','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--layout', type=Path, help='Alternate copy of the pinned pixel layout')
    run(**vars(parser.parse_args()))
