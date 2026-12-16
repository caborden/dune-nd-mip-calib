"""Investigate paired-v1 D acceptance and vertical row coverage in FSD Cube."""
import argparse
from contextlib import ExitStack
import csv
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from selection_presets import CANDIDATE, VERSION, diameter
from .io import code_hashes, file_identity, runtime_versions, write_json
from .track_angles import angles

PITCH = .372
HEIGHT = 79 * PITCH
CUTS = (20, 25, 27, 29)
PHI = np.arange(0, 181, 2)
THETA = np.arange(0, 91, 2)
SAMPLES = ('data', 'mc')
REGIONS = ('all', 'central', 'focus', 'central_70_80', 'central_below70', 'sidebands_80_90')
EXPECTED = dict(selection_version=VERSION, preset='A', min_length_cm=29, min_size=90,
                max_relative_spread=.07, max_axis_distance_cm=3*PITCH, dbscan_eps_cm=25*PITCH,
                dbscan_min_samples=1, max_mean_cm=1.5, pixel_pitch_cm=PITCH,
                is2x2=False, trigger_policy='none', length_operator='>')
# Histograms include underflow and overflow in the outer bins.
METRICS = {
    'flow_cm': ('FLOW diameter (cm)', np.arange(20, 40.25, .25)),
    'span_y_cm': ('Vertical span (cm)', np.arange(19.5, 30.25, .25)),
    'rows': ('Occupied rows', np.arange(-.5, 81)),
    'end_rows': ('Uncovered rows at both ends', np.arange(-.5, 25)),
    'interior_rows': ('Unoccupied interior rows', np.arange(-.5, 25)),
    'n_raw': ('Hits before cleaning', np.arange(90, 405, 5)),
    'n_clean': ('Hits after cleaning', np.arange(90, 405, 5)),
    'removed': ('Hits removed', np.arange(-.5, 31)),
    'mean_cm': ('Mean distance (cm)', np.linspace(0, .65, 66)),
    'spread': ('Initial relative spread', np.linspace(0, .07, 36)),
    'drift_cm': ('Drift span (cm)', np.linspace(0, 12, 49)),
    'projected_cm': ('PCA length (cm)', np.arange(20, 40.25, .25)),
}
EXACT = {
    'lower_rows': 'Lower gap (rows)',
    'upper_rows': 'Upper gap (rows)',
    'lower_removed': 'Lower rows lost in cleaning',
    'upper_removed': 'Upper rows lost in cleaning',
}


def regions(phi, theta):
    central = (phi >= 84) & (phi < 96)
    sides = ((phi >= 72) & (phi < 84)) | ((phi >= 96) & (phi < 108))
    return dict(all=np.ones(len(phi), bool), central=central, focus=central & (theta >= 80),
                central_70_80=central & (theta >= 70) & (theta < 80),
                central_below70=central & (theta < 70), sidebands_80_90=sides & (theta >= 80))


def row_steps(cm):
    steps = np.rint(cm / PITCH)
    if not np.all(np.abs(cm - steps*PITCH) < .001) or np.any((steps < 0) | (steps > 79)):
        raise ValueError('Unexpected vertical pixel grid. Check FSD y coordinates and pitch.')
    return steps.astype(int)


def coverage(r):
    y = r['span_cm'][:, 1]
    steps = row_steps(y)
    interior = steps + 1 - r['rows']
    if np.any(interior < 0):
        raise ValueError('More distinct y coordinates than physical rows')
    return dict(flow_cm=r['flow_cm'], span_y_cm=y, rows=r['rows'], end_rows=79-steps,
                interior_rows=interior, n_raw=r['n_raw'], n_clean=r['n_clean'],
                removed=r['n_raw']-r['n_clean'], mean_cm=r['mean_cm'], spread=r['spread'],
                drift_cm=r['span_cm'][:, 0], projected_cm=r['projected_cm'])


def bounds(f, chunk):
    """Anchor the two absolute row centers independently for each selection."""
    y = f['events/hits'].fields(['y', 'selected_track_id'])
    lo, hi = np.inf, -np.inf
    for i in range(0, len(f['events/hits']), chunk):
        hits = y[i:i+chunk]
        values = hits['y'][hits['selected_track_id'] >= 0].astype(float)
        values = values[np.isfinite(values)]
        if len(values):
            lo, hi = min(lo, values.min()), max(hi, values.max())
    if not np.isclose(hi-lo, HEIGHT, rtol=0, atol=.001):
        raise ValueError(f'Expected full 80-row extent in events/hits, observed {lo} to {hi}')
    return float(lo), float(hi)


class Endpoints:
    """Read one source and cache one event. Verify the cluster before using it."""
    def __init__(self, selection, limits):
        self.selection = selection
        self.lo, self.hi = limits
        self.source = self.file_id = self.event = None

    def close(self):
        close = getattr(self.source, 'close', None)
        if callable(close):
            close()
        self.source = None

    def measure(self, r):
        from h5flow.data import H5FlowDataManager
        from sklearn.cluster import DBSCAN
        file_id, event, cluster = (int(r[k]) for k in ('file_id', 'source_event_row', 'cluster_id'))
        if self.file_id != file_id:
            self.close()
            meta = self.selection[f'sources/{file_id}/metadata'].attrs
            path = meta['input_file']
            if file_identity(path) != dict(path=path, size=meta['input_size_bytes'],
                                           mtime_ns=meta['input_mtime_ns']):
                raise ValueError(f'FLOW identity changed: {path}')
            self.source = H5FlowDataManager(path, 'r', mpi=False)
            self.file_id, self.event = file_id, None
        if self.event != event:
            # DBSCAN labels depend on manager order, which may differ from reference order.
            hits = self.source['charge/events', 'charge/calib_prompt_hits', event][0]
            xyz = np.column_stack([hits[k].data for k in 'xyz'])
            valid = ~np.isnan(xyz).any(axis=1)
            self.xyz = xyz[valid]
            self.hit_ids = hits["id"].data[valid]
            self.labels = DBSCAN(eps=EXPECTED['dbscan_eps_cm'], min_samples=1).fit_predict(self.xyz)
            self.event = event
        raw = self.xyz[self.labels == cluster]
        if len(raw) != r['n_raw']:
            raise ValueError(f'Cluster size mismatch at {file_id}/{event}/{cluster}')
        axis = r['initial_axis'].astype(raw.dtype)
        dist = np.linalg.norm(np.cross(raw-raw.mean(axis=0), axis), axis=1)
        keep = dist < EXPECTED['max_axis_distance_cm']
        clean = raw[keep]
        self.raw_ids = self.hit_ids[self.labels == cluster]
        self.clean_ids = self.raw_ids[keep]
        if (len(clean) != r['n_clean'] or len(np.unique(clean[:, 1])) != r['rows']
                or not np.allclose(np.ptp(clean, axis=0), r['span_cm'], atol=.0001, rtol=0)
                or not np.isclose(diameter(clean)[0], r['flow_cm'], atol=.0001, rtol=0)):
            raise ValueError(f'Cleaned cluster mismatch at {file_id}/{event}/{cluster}')
        low, high = float(clean[:, 1].min()), float(clean[:, 1].max())
        gaps = row_steps(np.array([low-self.lo, self.hi-high, low-raw[:, 1].min(),
                                   raw[:, 1].max()-high]))
        return dict(zip(EXACT, gaps)), low, high


def divide(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)


class Study:
    def __init__(self, exact=False):
        self.metrics = METRICS.copy()
        if exact:
            self.metrics.update({k: (v, np.arange(-.5, 25)) for k, v in EXACT.items()})
        self.maps = {k: np.zeros((len(PHI)-1, len(THETA)-1))
                     for k in ('pre', *CUTS, *METRICS)}
        self.counts = {k: np.zeros(len(CUTS)+1, dtype=int) for k in REGIONS}
        self.hist = {(k, group): np.zeros(len(edges)-1, dtype=int)
                     for k, (_, edges) in self.metrics.items() for group in ('all','pass29','fail29')}
        self.summary = {}
        self.undefined = 0

    def add(self, r, writer, endpoints=None):
        a = angles(r['physical_axis'])
        phi, theta = a['azimuth'], a['drift_z']
        self.undefined += int(np.isnan(phi).sum())
        masks = regions(phi, theta)
        values = coverage(r)
        if not all(np.isfinite(x).all() for x in values.values()):
            raise ValueError('Nonfinite candidate measurements')
        if not np.array_equal(r['pass_distance'], r['mean_cm'] <= 1.5):
            raise ValueError('Inconsistent physical distance flags')
        decisions = {cut: (r['flow_cm'] > cut) & r['pass_distance'] for cut in CUTS}
        if not np.array_equal(r['D'], decisions[29]):
            raise ValueError('Inconsistent D flags')
        for name, mask in masks.items():
            self.counts[name] += [mask.sum(), *[(mask & d).sum() for d in decisions.values()]]
        for k, weights in {'pre': None, **decisions, **values}.items():
            self.maps[k] += np.histogram2d(phi, theta, bins=(PHI, THETA), weights=weights)[0]
        idx = np.flatnonzero(masks['focus'])
        focus = {k: v[idx] for k, v in values.items()}
        if endpoints:
            focus.update({k: np.empty(len(idx), dtype=int) for k in EXACT})
        for j, i in enumerate(idx):
            row = r[i]
            extra = []
            if endpoints:
                gaps, low, high = endpoints.measure(row)
                for k, value in gaps.items():
                    focus[k][j] = value
                extra = [low, high]
            writer.writerow([row['file_id'], row['source_event_row'], row['cluster_id'],
                             phi[i], theta[i], *[d[i] for d in decisions.values()],
                             *[v[j] for v in focus.values()], *extra])
        passed = decisions[29][idx]
        groups = dict(all=np.ones(len(idx), bool), pass29=passed, fail29=~passed,
                      recovered_at_27=decisions[27][idx] & ~passed)
        for group, mask in groups.items():
            counts = self.summary.setdefault(group, np.zeros(3+len(self.metrics)))
            counts += [mask.sum(), (focus['end_rows'][mask] == 0).sum(),
                       (focus['end_rows'][mask] >= 2).sum(),
                       *[v[mask].sum() for v in focus.values()]]
        for (k, group), hist in self.hist.items():
            edges = self.metrics[k][1]
            x = focus[k][groups[group]]
            hist += np.histogram(np.clip(x, edges[0], edges[-1]), edges)[0]


def read(path, out, sample, exact, chunk):
    study = Study(exact)
    with ExitStack() as stack:
        f = stack.enter_context(h5py.File(path, 'r'))
        if (f.attrs.get('status') != 'complete' or f['candidates/data'].dtype != CANDIDATE
                or not len(f['sources'])):
            raise ValueError(f'Expected complete paired selection: {path}')
        for group in f['sources'].values():
            for k, v in EXPECTED.items():
                if group['metadata'].attrs.get(k) != v:
                    raise ValueError(f'Unexpected {k} at {path} {group.name}')
        study.limits = bounds(f, chunk) if exact else None
        endpoints = Endpoints(f, study.limits) if exact else None
        if endpoints:
            stack.callback(endpoints.close)
        writer = csv.writer(stack.enter_context((out/f'{sample}_focus.csv').open('w', newline='')))
        writer.writerow(['file_id','source_event_row','cluster_id','phi_deg','theta_deg',
                         *[f'D_{c}' for c in CUTS], *study.metrics,
                         *(['min_y_cm','max_y_cm'] if exact else [])])
        ds = f['candidates/data']
        for i in range(0, len(ds), chunk):
            r = ds[i:i+chunk]
            study.add(r[r['pass_clean']], writer, endpoints)
        if not study.counts['all'][0]:
            raise ValueError(f'No cleaned candidates: {path}')
    return study


def comparison(d, m):
    nd, nm = d[0], m[0]
    ed, em = divide(d[1:], nd), divide(m[1:], nm)
    return np.column_stack((np.full(len(CUTS), nd), d[1:], ed, np.full(len(CUTS), nm),
                            m[1:], em, 100*(ed-em)))


def tables(out, data, mc):
    fields = ['threshold_cm','data_pre','data_pass','data_eff','mc_pre','mc_pass','mc_eff','gap_pp']
    with (out/'regions.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['region', *fields])
        for name in REGIONS:
            for cut, row in zip(CUTS, comparison(data.counts[name], mc.counts[name])):
                w.writerow([name, cut, *row])
    with (out/'joint.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['phi_low','phi_high','theta_low','theta_high',*fields])
        for i, j in np.ndindex(data.maps['pre'].shape):
            counts = [np.array([s.maps[k][i,j] for k in ('pre', *CUTS)]) for s in (data, mc)]
            for cut, row in zip(CUTS, comparison(*counts)):
                w.writerow([PHI[i], PHI[i+1], THETA[j], THETA[j+1], cut, *row])
    with (out/'angular_means.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['sample','phi_low','phi_high','theta_low','theta_high','pre',*METRICS])
        for sample, study in zip(SAMPLES, (data, mc)):
            for i, j in zip(*np.nonzero(study.maps['pre'])):
                n = study.maps['pre'][i,j]
                w.writerow([sample, PHI[i], PHI[i+1], THETA[j], THETA[j+1], n,
                            *[study.maps[k][i,j]/n for k in METRICS]])
    with (out/'focus_summary.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['sample','group','count','full_extent','missing_at_least_two_end_rows',
                    *['avg_'+k for k in data.metrics]])
        for sample, study in zip(SAMPLES, (data, mc)):
            for group, totals in study.summary.items():
                w.writerow([sample, group, *totals[:3], *divide(totals[3:], totals[0])])
    with (out/'focus_bins.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['sample','metric','group','low','high','count','total','fraction'])
        for sample, study in zip(SAMPLES, (data, mc)):
            for (k, group), hist in study.hist.items():
                edges = study.metrics[k][1]
                for lo, hi, n, frac in zip(edges, edges[1:], hist, divide(hist, hist.sum())):
                    w.writerow([sample, k, group, lo, hi, n, hist.sum(), frac])


def map_panel(ax, z, label, low, high, gap=False):
    mesh = ax.pcolormesh(PHI, THETA, z.T, vmin=low, vmax=high, rasterized=True,
                         cmap='RdBu_r' if gap else 'viridis')
    ax.add_patch(Rectangle((84,80), 12, 10, fill=False, ec='orange', lw=1.6))
    ax.set(title=label, xlabel='Pixel-plane azimuth (°)', ylabel='Angle to drift (°)')
    ax.figure.colorbar(mesh, ax=ax, shrink=.85)


def plots(out, data, mc):
    studies = (data, mc)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True, sharey=True)
    for name, ax in zip(REGIONS, axes.flat):
        for sample, study in zip(SAMPLES, studies):
            n, *accepted = study.counts[name]
            if n:
                eff = np.array(accepted)/n
                ax.plot(CUTS, eff, 'o-', label=f'{sample} (N={n})')
        ax.set(title=name.replace('_',' '), xlabel='Strict minimum length (cm)',
               ylabel='D efficiency', xticks=CUTS, ylim=(-.03, 1.04))
        if ax.lines:
            ax.legend(loc='lower left')
    fig.suptitle('Acceptance by angular region')
    fig.savefig(out/'thresholds.pdf')
    plt.close(fig)
    for cut in CUTS:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        eff = [divide(s.maps[cut], s.maps['pre']) for s in studies]
        for ax, e, sample in zip(axes, eff, SAMPLES):
            map_panel(ax, e, sample+' efficiency', 0, 1)
        map_panel(axes[2], 100*(eff[0]-eff[1]), 'Data − MC (percentage points)', -100, 100, True)
        fig.suptitle(f'D, length > {cut} cm   •   2° bins, blank where undefined')
        fig.savefig(out/f'joint_{cut}.pdf')
        plt.close(fig)
    for key in ('pre', 'flow_cm', 'span_y_cm', 'rows', 'end_rows'):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        zs = [s.maps[key] if key == 'pre' else divide(s.maps[key], s.maps['pre']) for s in studies]
        for ax, z, sample in zip(axes, zs, SAMPLES):
            high = z.max() if key == 'pre' else np.nanmax(zs)
            map_panel(ax, z, sample, 0, max(high, .01))
        fig.suptitle('Cleaned candidate counts' if key == 'pre' else 'Mean '+METRICS[key][0])
        fig.savefig(out/f'angular_{key}.pdf')
        plt.close(fig)
    keys = list(data.metrics)
    for start in range(0, len(keys), 4):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for ax, key in zip(axes.flat, keys[start:start+4]):
            title, edges = data.metrics[key]
            for color, sample, study in zip(('tab:blue','tab:orange'), SAMPLES, studies):
                for group, style in [('all','-'), ('fail29','--')]:
                    h = study.hist[key, group]
                    if h.sum():
                        ax.stairs(h/h.sum(), edges, baseline=None, color=color, ls=style,
                                  label=f'{sample} {group} ({h.sum()})')
            if key in ('flow_cm', 'projected_cm'):
                ax.axvline(29, color='0.5', lw=1)
            ax.set(xlabel=title, ylabel='Fraction per bin')
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        fig.suptitle('84° ≤ azimuth < 96°, 80° ≤ drift angle ≤ 90°   •   outer bins include tails')
        fig.savefig(out/f'focus_{start//4+1}.pdf')
        plt.close(fig)


def run(data, mc, out, flow_endpoints=False, chunk=16384):
    if chunk < 1 or data.samefile(mc):
        raise ValueError('Require distinct selections and positive chunk size')
    inputs = {k: file_identity(p) for k, p in zip(SAMPLES, (data, mc))}
    out.mkdir(parents=True)
    studies = [read(p, out, k, flow_endpoints, chunk) for k, p in zip(SAMPLES, (data, mc))]
    tables(out, *studies)
    plots(out, *studies)
    write_json(out/'manifest.json', dict(inputs=inputs, settings=EXPECTED, cuts_cm=CUTS,
               focus='84 <= phi < 96, 80 <= theta <= 90', flow_endpoints=flow_endpoints,
               samples={k: dict(y_centers_cm=s.limits, undefined_phi=s.undefined,
                                focus_pre=int(s.counts['focus'][0])) for k,s in zip(SAMPLES, studies)},
               code=code_hashes(['analysis/selection_residuals.py','analysis/track_angles.py',
                                 'analysis/io.py','selection_presets.py']),
               runtime=runtime_versions(), outputs=sorted(p.name for p in out.iterdir())))
    print((out/'regions.csv').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data','mc','out'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--flow-endpoints', action='store_true',
                        help='Read original focus events to split lower/upper endpoint gaps')
    parser.add_argument('--chunk', type=int, default=16384)
    run(**vars(parser.parse_args()))
