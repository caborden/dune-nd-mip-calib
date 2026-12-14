"""Compare equally weighted selected track axes in the FSD Cube."""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .io import code_hashes, file_identity, write_json

IDS = ['file_id', 'source_event_row', 'track_id']
SAMPLES = ('data', 'mc')
ANGLES = {
    'drift_z': ('3D angle to drift z', 90),
    'pixel_x': ('3D angle to pixel-plane x', 90),
    'azimuth': ('Pixel-plane azimuth from x toward y (mod 180°)', 180),
}


def angles(directions):
    """FLOW (x,y,z) -> detector (z,y,x). An unoriented PCA axis has arbitrary sign."""
    vectors = np.asarray(directions, dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError('Nonfinite or zero physical PCA direction')
    z, y, x = (vectors / norms[:, None]).T
    transverse = np.hypot(x, y)
    phi = np.round(np.degrees(np.arctan2(y, x)), 10) % 180
    phi[transverse < 1e-12] = np.nan
    return dict(drift_z=np.round(np.degrees(np.arctan2(transverse, abs(z))), 10),
                pixel_x=np.round(np.degrees(np.arctan2(np.hypot(y, z), abs(x))), 10),
                azimuth=phi)


def selections(args):
    if not args.segments:
        if not args.data_selection or not args.mc_selection:
            raise ValueError('Supply --segments or both selection paths')
        return {k: file_identity(getattr(args, k+'_selection')) for k in SAMPLES}
    if args.data_selection or args.mc_selection:
        raise ValueError('Use selection paths or --segments separately')
    inputs = {}
    with h5py.File(args.segments, 'r') as f:
        if f.attrs.get('status') != 'complete':
            raise ValueError('Incomplete segments')
        for sample in f['samples'].values():
            a = sample.attrs
            kind = a['sample_kind']
            identity = file_identity(a['input_file'])
            if (identity['size'], identity['mtime_ns']) != (a['input_size_bytes'], a['input_mtime_ns']):
                raise ValueError(f'{kind} selection identity changed')
            if kind in inputs:
                raise ValueError(f'Duplicate {kind} sample')
            inputs[kind] = identity
    if set(inputs) != set(SAMPLES):
        raise ValueError('Expected paired data and MC')
    return inputs


def read_tracks(path):
    with h5py.File(path, 'r') as f:
        if f.attrs.get('status') != 'complete':
            raise ValueError(f'Incomplete selection {path}')
        for src in f['sources'].values():
            if 'metadata/geometry_info' in src:
                axis = src['metadata/geometry_info'].attrs.get('drift_direction')
                if axis is not None and axis not in ('x', b'x'):
                    raise ValueError(f'Expected FLOW x drift, found {axis} in {path}')
        tracks = f['tracks/data'].fields(IDS+['pca_dir_physical'])[:]
    if not len(tracks) or len(np.unique(tracks[IDS])) != len(tracks):
        raise ValueError(f'Empty or duplicate track identities in {path}')
    return tracks, angles(tracks['pca_dir_physical'])


def compare(out, values, name, edges):
    fig, (ax, diff) = plt.subplots(2, 1, sharex=True, figsize=(8, 6),
                                  gridspec_kw={'height_ratios': [3, 1]}, layout='constrained')
    centers = (edges[:-1]+edges[1:])/2
    columns = [edges[:-1], edges[1:]]
    fractions = []
    errors = []
    for kind, color in zip(SAMPLES, ('#228447', '#df710e')):
        counts = np.histogram(values[kind][name], edges)[0]
        n = counts.sum()
        if not n:
            raise ValueError(f'No defined {name} for {kind}')
        p = counts/n
        err = np.sqrt(p*(1-p)/n)
        columns.extend([counts, p, err])
        fractions.append(p)
        errors.append(err)
        ax.stairs(100*p, edges, color=color, lw=1.8,
                  label=f'{kind.upper()}  ({n:,} tracks)')
        ax.errorbar(centers, 100*p, yerr=100*err, fmt='.', color=color, capsize=2)
    delta = fractions[1]-fractions[0]
    sigma = np.hypot(*errors)
    diff.axhline(0, color='0.5', lw=1)
    diff.errorbar(centers, 100*delta, yerr=100*sigma, fmt='o', ms=4, color='#354869', capsize=2)
    ax.set(ylabel='Tracks per bin (%)', ylim=(0, None), title=ANGLES[name][0])
    ax.legend()
    diff.set(xlabel='Angle (degrees)', ylabel='MC − data\n(percentage points)', xlim=(0, edges[-1]))
    for panel in (ax, diff):
        panel.grid(axis='y', alpha=.2)
    fig.savefig(out/(name+'.pdf'))
    plt.close(fig)
    with (out/(name+'.csv')).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['low_deg','high_deg','data_tracks','data_fraction','data_se',
                    'mc_tracks','mc_fraction','mc_se','mc_minus_data','difference_se'])
        w.writerows(zip(*columns, delta, sigma))


def joint(out, values):
    theta, phi = np.arange(0, 91, 10), np.arange(0, 181, 10)
    counts = [np.histogram2d(v['drift_z'], v['azimuth'], bins=(theta, phi))[0].astype(int)
              for v in (values[k] for k in SAMPLES)]
    data, mc = [100*c/c.sum() for c in counts]
    limit = max(data.max(), mc.max())
    span = np.max(abs(mc-data)) or 1.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True, layout='constrained')
    for i, (ax, z, title) in enumerate(zip(axes, [data, mc, mc-data], ['Data', 'MC', 'MC − data'])):
        color = dict(cmap='viridis', vmin=0, vmax=limit) if i<2 else dict(cmap='RdBu_r', vmin=-span, vmax=span)
        mesh = ax.pcolormesh(phi, theta, z, **color)
        ax.set(title=title, xlabel='Pixel-plane azimuth (°)', xticks=np.arange(0,181,30))
        fig.colorbar(mesh, ax=ax, label='Tracks (%)' if i<2 else 'Percentage points')
    axes[0].set_ylabel('3D angle to drift z (°)')
    fig.savefig(out/'joint.pdf')
    plt.close(fig)
    with (out/'joint.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['drift_low','drift_high','azimuth_low','azimuth_high','data_tracks','mc_tracks',
                    'data_fraction','mc_fraction'])
        for i,j in np.ndindex(data.shape):
            w.writerow([theta[i],theta[i+1],phi[j],phi[j+1],counts[0][i,j],counts[1][i,j],
                        data[i,j]/100,mc[i,j]/100])


def run(args):
    inputs = selections(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', inputs=inputs, samples={}, settings=vars(args),
                  detector_to_FLOW=dict(x='z', y='y', z='x'),
                  population='All selected physical PCA axes, one entry per track before segment cuts',
                  uncertainty='Marginal binomial SE assuming independent tracks. Samples combined in quadrature.',
                  source_hashes=code_hashes(['analysis/track_angles.py']))
    write_json(out/'manifest.json', report)
    values = {}
    try:
        with (out/'tracks.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['sample', *IDS, *[name+'_deg' for name in ANGLES]])
            for kind in SAMPLES:
                tracks, v = read_tracks(inputs[kind]['path'])
                values[kind] = v
                omitted = int(np.isnan(v['azimuth']).sum())
                report['samples'][kind] = dict(tracks=len(tracks), undefined_azimuth=omitted)
                print(kind, inputs[kind]['path'], report['samples'][kind], flush=True)
                writer.writerows((kind, *row) for row in zip(*(tracks[k] for k in IDS), *v.values()))
        for name, (_, stop) in ANGLES.items():
            compare(out, values, name, np.arange(0, stop+1, 5))
        joint(out, values)
        if any(file_identity(i['path']) != i for i in inputs.values()):
            raise ValueError('Selection changed during analysis')
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        write_json(out/'manifest.json', report)
    print('Complete', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', help='Use the two selections referenced by a paired segment file')
    parser.add_argument('--data-selection')
    parser.add_argument('--mc-selection')
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
