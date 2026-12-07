"""Common-bin geometry, pixel charge partition, and timing diagnostics.

Uses the exact segment memberships provided by hit_diagnostics. Profiles are
ratios of accumulated sums; no independent-hit error bars are assigned.
"""
import csv
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .selection_hits import PIXEL_KEYS

NAMES = ['hits', 'pixels', 'repeats', 'segment_q', 'q_per_hit', 'dx',
         'pixel_q', 'pixel_hits', 'first_q', 'later_q', 'later_charge_fraction',
         'first_count', 'later_count', 'later_count_fraction', 'width_ticks',
         'short_pair_fraction', 'long_pair_fraction', 'first_charge_fraction', 'first_count_fraction']
LABELS = ['Hits / segment', 'Pixels / segment', 'Repeats / segment',
          'Segment Q [ke−]', 'Segment Q/N [ke−]', 'dx [cm]',
          'Q / occupied pixel [ke−]', 'Hits / occupied pixel',
          'First-hit Q / segment [ke−]', 'Later-hit Q / segment [ke−]',
          'Later Q / total Q', 'First hits / segment', 'Later hits / segment',
          'Later hits / all hits', 'Multi-hit pixel time span [ticks]',
          'Fraction of pairs with Δt ≤ cut', 'Fraction of pairs with Δt > cut',
          'First Q / total Q', 'First hits / all hits']


def index(value, edges):
    if not np.isfinite(value) or value < edges[0] or value > edges[-1]:
        return None
    return min(np.searchsorted(edges, value, side='right')-1, len(edges)-2)


def geometry(part, drift_axis):
    xyz = np.column_stack([part[k] for k in 'xyz'])
    _, _, vt = np.linalg.svd(xyz-xyz.mean(axis=0), full_matrices=False)
    axis = vt[0]
    transverse = [i for i in range(3) if i != drift_axis]
    polar = np.degrees(np.arccos(np.clip(abs(axis[drift_axis]), 0, 1)))
    azimuth = np.degrees(np.arctan2(axis[transverse[1]], axis[transverse[0]])) % 180
    length = np.ptp(xyz @ axis)
    return polar, azimuth, length, transverse


class Followups:
    def __init__(self, edges, args):
        self.edges = np.asarray(edges)
        self.args = args
        self.cells = {}
        self.audit = Counter()

    def cell(self, key):
        if key not in self.cells:
            n = len(self.edges)-1
            self.cells[key] = dict(sums=np.zeros((n, len(NAMES))),
                den=np.zeros((n, len(NAMES))), n=np.zeros(n, dtype=int),
                dx=np.zeros(100, dtype=int), length=np.zeros(100, dtype=int),
                conditional=np.zeros((n, len(self.args.pixel_charge_edges)-1, 2)))
        return self.cells[key]

    def consume(self, part, rows, memberships):
        a = self.args
        polar, azimuth, length, trans = geometry(part, 'xyz'.index(a.drift_axis))
        ai, pi = index(polar, a.angle_edges), index(azimuth, a.azimuth_edges)
        seen = set()
        for row, members in zip(rows, memberships):
            db = index(row['t_drift'], self.edges)
            u, v = (float(row['xyz'[i]]) for i in trans)
            ui, vi = index(u, a.position_u_edges), index(v, a.position_v_edges)
            if any(i is None for i in [db, ai, pi, ui, vi]):
                self.audit['segments_outside_followup_bins'] += 1
                continue
            # None is the inclusive sample, other keys are joint geometry bins.
            keys = [(-1, -1, -1, -1), (int(ai), int(pi), int(ui), int(vi))]
            hits = part[members]
            _, inverse = np.unique(hits[PIXEL_KEYS], return_inverse=True)
            order = np.argsort(inverse, kind='stable')
            pixels = np.split(order, np.flatnonzero(np.diff(inverse[order]))+1)
            first_q = later_q = 0.
            widths, deltas, qs, ns = [], [], [], []
            timing_valid = True
            for ids in pixels:
                h = hits[ids]
                qs.append(float(h['Q'].sum())); ns.append(len(h))
                if not np.isfinite(h[a.time_field]).all():
                    timing_valid = False
                    continue
                h = h[np.argsort(h[a.time_field], kind='stable')]
                first_q += float(h['Q'][0]); later_q += float(h['Q'][1:].sum())
                times = [int(t) if h.dtype[a.time_field].kind in 'iu' else float(t) for t in h[a.time_field]]
                if len(h) > 1:
                    widths.append(times[-1]-times[0])
                    deltas.extend(y-x for x, y in zip(times[:-1], times[1:]))
            nh, npix, q = len(hits), len(pixels), float(row['dq'])
            sums = np.array([nh, npix, nh-npix, q, q/nh, row['dx'],
                q, nh, first_q, later_q, later_q, npix, nh-npix, nh-npix,
                sum(widths), sum(t <= a.short_delta_ticks for t in deltas),
                sum(t > a.short_delta_ticks for t in deltas), first_q, npix], dtype=float)
            den = np.array([1]*6+[npix, npix, 1, 1, q, 1, 1, nh,
                                    len(widths), len(deltas), len(deltas), q, nh], dtype=float)
            if not timing_valid:
                self.audit['segments_with_invalid_timing'] += 1
                sums[8:] = 0; den[8:] = 0
            for key in keys:
                cell = self.cell(key)
                cell['n'][db] += 1
                cell['sums'][db] += sums; cell['den'][db] += den
                cell['dx'] += np.histogram([row['dx']], np.linspace(0, 10, 101))[0]
                if key not in seen:
                    cell['length'] += np.histogram([length], np.linspace(0, 150, 101))[0]
                    seen.add(key)
                for pq, pn in zip(qs, ns):
                    qi = index(pq, a.pixel_charge_edges)
                    if qi is not None:
                        cell['conditional'][db, qi] += [pn, 1]
                    elif key == keys[0]:
                        self.audit['pixels_outside_charge_bins'] += 1
            self.audit['segments_in_followup_bins'] += 1


def ratio(sums, den):
    return np.divide(sums, den, out=np.full_like(sums, np.nan), where=den > 0)


def export_followups(accs, directory, write_csv=True):
    """Four multipage PDFs, joint-bin profiles and raw histogram CSVs."""
    directory = Path(directory)/'followups'
    directory.mkdir()
    samples = sorted(accs)
    first = accs[samples[0]]
    edges, args = first.edges, first.args
    keys = sorted(set.union(*(set(a.cells) for a in accs.values())))
    if write_csv:
        with (directory/'profiles.csv').open('w') as f, (directory/'conditional_pixels.csv').open('w') as g, (directory/'geometry_histograms.csv').open('w') as h:
            w, wc, wh = csv.writer(f), csv.writer(g), csv.writer(h)
            w.writerow(['sample','angle_bin','azimuth_bin','u_bin','v_bin','drift_low','drift_high','segments','metric','numerator','denominator','mean'])
            wc.writerow(['sample','angle_bin','azimuth_bin','u_bin','v_bin','drift_low','drift_high','q_low','q_high','sum_hits','pixels'])
            wh.writerow(['sample','angle_bin','azimuth_bin','u_bin','v_bin','variable','low','high','count'])
            for sample, acc in accs.items():
                for key, c in acc.cells.items():
                    for b in range(len(edges)-1):
                        for j, name in enumerate(NAMES):
                            w.writerow([sample,*key,*edges[b:b+2],c['n'][b],name,c['sums'][b,j],c['den'][b,j],ratio(c['sums'], c['den'])[b,j]])
                        for qi, values in enumerate(c['conditional'][b]):
                            wc.writerow([sample,*key,*edges[b:b+2],*args.pixel_charge_edges[qi:qi+2],*values])
                    for name, upper in [('dx', 10), ('length', 150)]:
                        ee = np.linspace(0, upper, 101)
                        for b, count in enumerate(c[name]):
                            wh.writerow([sample,*key,name,*ee[b:b+2],count])
    families = {'geometry_profiles': [0,1,2,3,4,5],
                'pixel_charge_and_partition': [6,7,8,9,10,11,12,13,17,18],
                'timing_profiles': [14,15,16]}
    common = [k for k in keys if all(k in accs[s].cells for s in samples)]
    centers = (edges[:-1]+edges[1:])/2
    def title(key):
        if key[0] < 0:
            return 'Inclusive within configured geometry bins'
        parts = []
        for name, bins, i in zip(['angle', 'azimuth', 'u', 'v'],
                [args.angle_edges,args.azimuth_edges,args.position_u_edges,args.position_v_edges],key):
            parts.append(f'{name} [{bins[i]:g}, {bins[i+1]:g}]')
        return '; '.join(parts)
    pages = Counter()
    for family, metrics in families.items():
        with PdfPages(directory/(family+'.pdf')) as pdf:
            for key in common:
                mask = np.logical_and.reduce([accs[s].cells[key]['n'] >= args.min_cell_segments for s in samples])
                if not mask.any():
                    continue
                extra = 2 if family == 'geometry_profiles' else 0
                fig, axes = plt.subplots(int(np.ceil((len(metrics)+extra)/3)),3,figsize=(14,9),squeeze=False)
                for j, ax in zip(metrics, axes.flat):
                    for s, color in zip(samples, ['#2ca02c','#ff7f0e']):
                        c = accs[s].cells[key]
                        values = ratio(c['sums'],c['den'])[:,j]
                        ax.plot(centers,np.where(mask,values,np.nan),'o-',label=s,color=color)
                    ax.set(xlabel='Segment median drift [ticks]',ylabel=LABELS[j]); ax.legend(fontsize=8)
                for ax in list(axes.flat)[len(metrics):]:
                    ax.set_visible(False)
                if extra:
                    for ax, name, upper in zip(list(axes.flat)[len(metrics):],['dx','length'],[10,150]):
                        ax.set_visible(True)
                        for s in samples:
                            count = accs[s].cells[key][name]
                            ax.stairs(count/max(1,count.sum()),np.linspace(0,upper,101),label=s)
                        ax.set(xlabel=name+' [cm]',ylabel='In-range fraction'); ax.legend()
                fig.suptitle(title(key)+'\nCommon populated drift bins; descriptive means, no error estimates',fontsize=11)
                fig.tight_layout(rect=(0,0,1,.93)); pdf.savefig(fig); plt.close(fig); pages[family]+=1
            if not pages[family]:
                fig = plt.figure(); fig.text(.1,.5,'No common bins meet min-cell-segments'); pdf.savefig(fig); plt.close(fig)
    with PdfPages(directory/'multiplicity_at_fixed_pixel_charge.pdf') as pdf:
        for key in common:
            fig, axes = plt.subplots(int(np.ceil((len(edges)-1)/3)),3,figsize=(14,10),squeeze=False)
            found = False
            for b, ax in enumerate(axes.flat):
                if b >= len(edges)-1:
                    ax.set_visible(False); continue
                mask = np.logical_and.reduce([accs[s].cells[key]['conditional'][b,:,1] >= args.min_cell_segments for s in samples])
                found |= mask.any()
                for s in samples:
                    c = accs[s].cells[key]['conditional'][b]
                    ax.plot((np.asarray(args.pixel_charge_edges[:-1])+args.pixel_charge_edges[1:])/2,
                            np.where(mask,ratio(c[:,0],c[:,1]),np.nan),'o-',label=s)
                ax.set(title=f'{edges[b]:g}–{edges[b+1]:g} drift ticks',xlabel='Pixel-summed Q [ke−]',ylabel='Hits / occupied pixel'); ax.legend(fontsize=8)
            if found:
                fig.suptitle(title(key)); fig.tight_layout(rect=(0,0,1,.95)); pdf.savefig(fig); pages['conditional']+=1
            plt.close(fig)
        if not pages['conditional']:
            fig=plt.figure(); fig.text(.1,.5,'No common pixel-charge bins meet minimum count'); pdf.savefig(fig); plt.close(fig)
    return dict(pages=dict(pages), audits={s:dict(a.audit) for s,a in accs.items()},
        definitions=dict(scope='Occupied pixel within accepted segment; boundary hits retain original segment multiplicity',
        first='Earliest selected timestamp within that segment-pixel, not first event hit',
        width='Last minus first timestamp, averaged over multi-hit segment-pixels',
        matching='Joint angle/azimuth/transverse-position bins, common-support masking; no reweighting within bins',
        length='PCA span of filtered selected track/readout group before segmentation; once per populated geometry cell',
        charge='Stored Q; no additional correction', errors='Descriptive profiles without error bars',
        geometry_histograms='dx range 0–10 cm; length 0–150 cm, normalized in-range; compare counts to profile populations'))


def add_arguments(p):
    p.add_argument('--followup-plots', action='store_true')
    p.add_argument('--drift-axis', choices=list('xyz'), default='x')
    p.add_argument('--angle-edges', type=float, nargs='+', default=[0,30,60,90])
    p.add_argument('--azimuth-edges', type=float, nargs='+', default=[0,90,180])
    p.add_argument('--position-u-edges', type=float, nargs='+', default=[0,14.694,29.388])
    p.add_argument('--position-v-edges', type=float, nargs='+', default=[0,23.808,47.616])
    p.add_argument('--pixel-charge-edges', type=float, nargs='+', default=[0,10,20,30,40,60,100,200,400])
    p.add_argument('--short-delta-ticks', type=float, default=40)
    p.add_argument('--min-cell-segments', type=int, default=30)


def validate(args):
    for name in ['angle_edges','azimuth_edges','position_u_edges','position_v_edges','pixel_charge_edges']:
        e = np.asarray(getattr(args,name))
        if len(e)<2 or not np.isfinite(e).all() or np.any(np.diff(e)<=0):
            raise ValueError(name+' must be finite and increasing')
    if args.min_cell_segments<1 or not np.isfinite(args.short_delta_ticks) or args.short_delta_ticks<0:
        raise ValueError('Invalid minimum population or timing cut')
