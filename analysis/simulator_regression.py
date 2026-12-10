"""Compare a completed FSD Cube replay to its saved reference."""
import argparse
import csv
from pathlib import Path

import h5py

from . import compare_dqdx, dqdx, dqdx_drift_mosaic, hit_density, hit_time_difference, selection_hits
from .config import make_settings
from .io import read_json, write_json, runtime_versions, code_hashes
from data_quality.run import run as flow_report


def campaign(directory):
    config = read_json(directory/'campaign.json')
    rows = read_json(directory/'files.json')
    summary = read_json(directory/'summary.json')
    tracks = Path(summary['output'])
    if summary['status'] != 'complete' or summary['new_flow_files'] != len(rows):
        raise ValueError(f'Incomplete production: {directory}')
    with h5py.File(tracks) as f:
        if (f.attrs['status'] != 'complete' or len(f['sources']) != len(rows)
                or len(f['tracks/data']) != summary['total_tracks']):
            raise ValueError(f'Merged selection disagrees with production: {tracks}')
    return config, rows, tracks


def write_yields(output, totals):
    with (output/'yields.csv').open('w', newline='') as stream:
        table = csv.writer(stream)
        table.writerow(('quantity', 'old_mc', 'new_mc', 'new_minus_old'))
        for metric, baseline in totals['old'].items():
            current = totals['new'][metric]
            table.writerow((metric, baseline, current, current-baseline))


def compare(old, new, output):
    old, new, output = (Path(path).resolve() for path in (old, new, output))
    samples = [campaign(old), campaign(new)]
    if Path(samples[1][0]['reference']).resolve() != old:
        raise ValueError('Replay names another reference')
    pairs = [[(r['index']+1, r['skim']) for r in rows] for _, rows, _ in samples]
    if pairs[0] != pairs[1] or len(set(pairs[0])) != len(pairs[0]):
        raise ValueError('Reference and replay input/seed ledgers differ')
    output.mkdir(parents=True, exist_ok=False)
    options = dict(segment_length_cm=3., step_cm=3., bins=100,
                   hist_range=(0., 90.), fit_range=(20., 50.))
    settings = make_settings(**options)
    density_settings = hit_density.make_settings(statistic='mean', uncertainty='track-bootstrap')
    charge_settings = selection_hits.make_settings()
    members, densities, charges, segments, flow_samples, refs, totals = [], [], [], [], [], {}, {}
    for key, (cfg, rows, tracks), color in zip(('old', 'new'), samples, ('steelblue', 'darkorange')):
        label = key.title()+' MC'
        directory = output/key
        result = dqdx.analyze(mc=tracks, output_dir=directory, **options)
        segment_file = directory/'segments.hdf5'
        segments.append(segment_file)
        members.append((label, directory))
        series, segment_settings = hit_density.summarize(segment_file, density_settings)
        densities.append(dict(series[0], label=label, color=color))
        charge = selection_hits.summarize(tracks, charge_settings)
        charges.append(dict(charge, label=label, color=color))
        refs[key] = dict(kind='mc', id=key, label=label)
        write_json(output/'samples'/key/'sample.json',
                   dict(kind='mc', selection_versions={'v1': dict(path=str(tracks))}))
        flow_samples.append(dict(name=key, label=label, files=[r['flow'] for r in rows]))
        with h5py.File(tracks) as f:
            counts = dict(original_files=len(cfg['sources']), skim_files=len(rows), flow_files=len(rows),
                          selected_tracks=len(f['tracks/data']), saved_events=len(f['events/data']),
                          saved_event_hits=len(f['events/hits']), selected_hits=charge['audit']['selected_hits'],
                          analysis_segments=result['samples'][0]['audit'].get('segments', 0))
        skim_dirs = {Path(row['skim']).parent for row in rows}
        manifests = [read_json(folder/'manifest.json') for folder in skim_dirs]
        counts.update(original_events_scanned=sum(m['scanned_events'] for m in manifests),
                      skim_events=0, edep_segments=0, larnd_packets=0, flow_events=0, flow_prompt_hits=0)
        for r in rows:
            with h5py.File(r['flow']) as f:
                counts['flow_events'] += len(f['charge/events/data'])
                counts['flow_prompt_hits'] += len(f['charge/calib_prompt_hits/data'])
            with h5py.File(r['skim']) as f:
                counts['skim_events'] += len(f['provenance/events'])
                counts['edep_segments'] += len(f['segments'])
            with h5py.File(r['larnd']) as f:
                recorded = f.attrs['GIT_COMMIT']
                if isinstance(recorded, bytes):
                    recorded = recorded.decode()
                expected = cfg['repos'][cfg['larnd']]['commit']
                if len(recorded) < 7 or not expected.startswith(recorded):
                    raise ValueError(f"Simulator revision mismatch in {r['larnd']}: {recorded}")
                counts['larnd_packets'] += len(f['packets'])
        totals[key] = counts

    write_yields(output, totals)
    compare_dqdx.compare(output, members, 'overlay', comparison_id='dqdx', sample_kind='mc',
                         title='FSD Cube simulator regression at PRC8', write_csv=True)
    hit_density.save_plot(output, 'mean_hit_density', densities, density_settings, segment_settings)
    write_json(output/'hit_density.json', dict(settings=density_settings, samples=densities))
    selection_hits.draw(charges, output)
    write_json(output/'selected_hits.json', dict(settings=charge_settings, samples=charges))
    write_json(output/'timing.json', dict(target=dict(kind='comparison', id='timing'), samples=refs))
    hit_time_difference.run(output/'timing.json', output, 'overlay', write_csv=True)
    dqdx_drift_mosaic.run(*segments, output/'mosaic', label='PRC8 simulator regression',
                          mc_replay=True, write_csv=True)
    write_json(output/'flow.json', dict(samples=flow_samples))
    flow_report(output/'flow.json', output/'inclusive', write_csv=True, write_png=True)
    for sample in read_json(output/'inclusive/summary.json')['samples']:
        counts = totals[sample['name']]
        if (counts['flow_events'], counts['flow_prompt_hits']) != (sample['audit']['event_rows'],
                                                                   sample['audit']['hit_rows']):
            raise ValueError('Inclusive report and raw FLOW row counts disagree')
        counts['flow_events_analyzed'] = sample['audit'].get('events_analyzed', 0)
    write_yields(output, totals)
    write_json(output/'regression.json', dict(status='complete', yields=totals, versions=runtime_versions(),
               code=code_hashes(['analysis/simulator_regression.py']), settings=settings,
               campaigns=[str(old), str(new)], simulator_commits=[cfg['repos'][cfg['larnd']]['commit']
                                                                  for cfg, _, _ in samples]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('old', 'new', 'output'):
        parser.add_argument('--'+field, required=True, type=Path)
    compare(**vars(parser.parse_args()))
