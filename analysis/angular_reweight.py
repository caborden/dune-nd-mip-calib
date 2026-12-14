"""Match EXT_TRIG MC track directions to data and propagate weights to segments."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

from .track_angles import read_tracks, IDS, SAMPLES, plt
from .ext_trig_profiles import scan, identity
from .hit_diagnostics import verify_tables
from .segments import build_segments
from .selection_hits import PIXEL_KEYS
from .t0_comparison import METRICS, LABELS, delta, csv_write
from .dqdx_drift_mosaic import DRIFT_EDGES, DQDX_EDGES
from .io import file_identity, write_json, code_hashes

EDGES = np.linspace(0, 5000, 10)
NAMES = ['Data', 'Original MC', 'Reweighted MC', 'Data on shared cells', 'MC on shared cells']
COLORS = ['#226ca5', '#de7714', '#7738a5']


def replay(args, out, report):
    origins, paths, ticks, pixels, times = [], [], [], [], []
    with h5py.File(args.segments) as original, (out/'event_timing.csv').open('w', newline='') as stream:
        if original.attrs['status'] != 'complete':
            raise ValueError('Incomplete segments')
        writer = csv.writer(stream)
        writer.writerow(['sample','file_id','source_event_row','ts_start','stored_t0','triggers',
                         'earliest_minus_start_ticks','earliest_minus_stored_t0_ticks',
                         'selected_tracks','hits_checked','max_abs_hit_drift_residual_ticks'])
        for sid, kind in enumerate(SAMPLES):
            meta = original[f'samples/{sid}'].attrs
            info = file_identity(meta['input_file'])
            if (meta['sample_kind'], meta['input_size_bytes'], meta['input_mtime_ns']) != (
                    kind, info['size'], info['mtime_ns']):
                raise ValueError(f'{kind} selection provenance mismatch')
            report['inputs'][kind] = info
            paths.append((kind, kind, info['path']))
            print('Checking EXT_TRIG timing', kind, flush=True)
            with h5py.File(info['path']) as f:
                origin, clocks, audit = scan(f, kind, writer)
            origins.append(origin)
            report['samples'][kind] = dict(audit)
            ticks.extend(c['crs_tick_us'] for c in clocks.values())
        if not np.allclose(ticks, ticks[0], rtol=1e-10, atol=0):
            raise ValueError('Inconsistent tick periods')
        report['tick_us'] = ticks[0]

        def observe(part, rows, members):
            start, ref, period = origins[rows[0]['sample_id']][identity(rows[0])]
            t = delta(part['ts_pps'], start, period)-ref
            if len(rows) != len(members):
                raise ValueError('Segment membership length mismatch')
            for row, indices in zip(rows, members):
                hits = part[indices]
                if len(hits) != row['nhits'] or hits['Q'].sum() != row['dq']:
                    raise ValueError('Segment membership mismatch')
                if any(np.any(~np.isfinite(hits[k]) | (hits[k]<0)) for k in PIXEL_KEYS):
                    raise ValueError('Invalid pixel address')
                pixels.append(len(np.unique(hits[PIXEL_KEYS])))
                times.append(np.median(t[indices]))

        print('Replaying and verifying triggered segments', flush=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp)/'replay.h5'
            build_segments(paths, path, json.loads(original.attrs['settings']), observer=observe,
                           event_filter=lambda sid, ev: identity(ev) in origins[sid])
            fields = ['sample_id','file_id','source_event_row']
            table = original['segments/data']
            keys = np.array([(sid,*key) for sid, events in enumerate(origins) for key in events],
                            dtype=[(k,table.dtype[k]) for k in fields])
            expected = []
            for start in range(0,len(table),100000):
                chunk = table[start:start+100000]
                expected.append(chunk[np.isin(chunk[fields], keys)])
            rows = np.concatenate(expected)
            with h5py.File(path) as rebuilt:
                verify_tables({'segments/data':rows}, rebuilt)
        if not np.allclose(rows['t_drift'], times, rtol=0, atol=1e-5):
            raise ValueError('EXT_TRIG times differ from stored segment times')
        rows['t_drift'] = times
        return rows, np.asarray(pixels)


def prepare(rows, pixels, path, step, tick):
    tracks, angles = read_tracks(path)
    keys, idx = np.unique(rows[IDS], return_inverse=True)
    order = np.argsort(tracks[IDS])
    pos = np.searchsorted(tracks[IDS][order], keys)
    if np.any(pos == len(order)) or not np.array_equal(tracks[IDS][order[pos]], keys):
        raise ValueError('Unmatched segment track')
    theta, phi = (angles[name][order[pos]] for name in ('drift_z','azimuth'))
    cells = np.minimum((theta//step).astype(int),90//step-1)*(180//step)
    cells += (np.nan_to_num(phi)//step).astype(int)
    cells[~np.isfinite(phi)] = -1
    t, n, q = rows['t_drift'], rows['nhits'], rows['dq']
    b = np.minimum(np.searchsorted(EDGES, t, side='right')-1, len(EDGES)-2)
    sums = np.zeros((len(keys),len(EDGES)-1,6))
    np.add.at(sums, (idx,b), np.column_stack([np.ones(len(n)),n,pixels,n-pixels,q,q/n]))
    return dict(keys=keys, cells=cells, sums=sums, idx=idx, us=t*tick, dqdx=rows['dqdx'])


def weights(samples, size, minimum):
    counts = [np.bincount(s['cells'][s['cells']>=0], minlength=size) for s in samples]
    shared = (counts[0]>0) & (counts[1]>=minimum)
    if not shared.any():
        raise ValueError('No supported angular cells. Try coarser bins.')
    masks = [(s['cells']>=0) & shared[s['cells']] for s in samples]
    return counts, shared, masks


def estimate(samples, masks, size, draws):
    # Positive track multipliers keep the nominal support fixed in each replica.
    mass = [np.bincount(s['cells'][m], weights=w[m], minlength=size)
            for s,m,w in zip(samples,masks,draws)]
    pd, pm = [a/a.sum() for a in mass]
    ratio = np.divide(pd, pm, out=np.zeros(size), where=pm>0)
    wd, wm = draws
    weighted = wm*masks[1]*ratio[samples[1]['cells']]
    curves = [wd, wm, weighted, wd*masks[0], wm*masks[1]]
    means = []
    for i, w in zip([0,1,1,0,1], curves):
        total = np.einsum('i,ijk->jk',w,samples[i]['sums'])
        means.append(np.divide(total[:,1:],total[:,:1],out=np.full_like(total[:,1:],np.nan),
                               where=total[:,:1]>0))
    return np.array(means), curves, ratio


def profiles(out, samples, masks, size, args):
    rng = np.random.default_rng(args.seed)
    draws = [np.ones(len(s['cells'])) for s in samples]
    mean, curves, ratio = estimate(samples,masks,size,draws)
    replicas = np.array([estimate(samples,masks,size,[rng.exponential(size=len(w)) for w in draws])[0]
                         for _ in range(args.bootstrap_samples)])
    errors = np.std(replicas, axis=0, ddof=1)
    centers = (EDGES[1:]+EDGES[:-1])/2
    for i,(w,sid) in enumerate(zip(curves,[0,1,1,0,1])):
        segments = samples[sid]['sums'][:,:,0]
        mass = segments*w[:,None]
        tracks = (mass>0).sum(axis=0)
        errors[i,tracks<2] = np.nan
        ess = np.divide(mass.sum(axis=0)**2,(mass**2).sum(axis=0),
                        out=np.zeros(len(centers)),where=tracks>0)
        name = ['data','mc','weighted_mc','shared_data','shared_mc'][i]
        csv_write(out/f'{name}_profiles.csv', ['low_ticks','high_ticks','tracks','effective_tracks',
                  'segment_weight']+METRICS+[k+'_error' for k in METRICS],
                  np.column_stack([EDGES[:-1],EDGES[1:],tracks,ess,mass.sum(axis=0),mean[i],errors[i]]))
    # Keep correlations between curves from the same draw, including the data target.
    changes = []
    for left,right in [(1,0),(2,0),(2,1),(2,3),(2,4)]:
        se = np.std(replicas[:,left]-replicas[:,right],axis=0,ddof=1)
        se[~np.isfinite(errors[left]+errors[right])] = np.nan
        for b, center in enumerate(centers):
            for j,metric in enumerate(METRICS):
                changes.append([center,metric,NAMES[left],NAMES[right],
                                mean[left,b,j]-mean[right,b,j],se[b,j]])
    csv_write(out/'profile_differences.csv',
              ['center_ticks','metric','left','right','left_minus_right','paired_se'],changes)
    for j, name in enumerate(METRICS):
        fig, ax = plt.subplots(figsize=(8,5),layout='constrained')
        for i,color in enumerate(COLORS):
            ax.errorbar(centers,mean[i,:,j],yerr=errors[i,:,j],fmt=['o-','s--','^-'][i],
                        color=color,label=NAMES[i],capsize=2,ms=5)
        ax.set(xlabel='Segment median drift time (CRS ticks)',ylabel=LABELS[j],
               title='EXT_TRIG only · joint track-angle reweighting')
        ax.legend()
        fig.supxlabel('Full data and original MC. Weighted MC uses shared angular cells only.', fontsize=9)
        ax.grid(alpha=.2)
        fig.savefig(out/f'{name}.pdf')
        plt.close(fig)
    return curves, ratio


def mosaic(out, samples, curves, label):
    hist = []
    fig, axes = plt.subplots(2,5,figsize=(20,8),sharex=True,sharey=True,layout='constrained')
    for i, (sid, w) in enumerate(zip([0,1,1,0,1], curves)):
        sample = samples[sid]
        c = np.histogram2d(sample['us'],sample['dqdx'],bins=(DRIFT_EDGES,DQDX_EDGES),
                           weights=w[sample['idx']])[0]
        hist.append(c)
        if i >= 3:
            continue
        for j, ax in enumerate(axes.flat):
            total = c[j].sum()
            legend = (f'{NAMES[i]} N={total:,.0f}' if i<2 else f'Weighted MC Σw={total:,.1f}')
            if total:
                ax.stairs(100*c[j]/total,DQDX_EDGES,color=COLORS[i],label=legend,
                          ls='--' if i==1 else '-',lw=1.5)
            else:
                ax.plot([],[],color=COLORS[i],label=legend)
    records = []
    for j, ax in enumerate(axes.flat):
        lo, hi = DRIFT_EDGES[j:j+2]
        ax.set_title(f'{lo:g} ≤ t {"≤" if j==9 else "<"} {hi:g} μs')
        ax.set_xlim(0,90)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        for k,(a,b) in enumerate(zip(DQDX_EDGES,DQDX_EDGES[1:])):
            records.append([lo,hi,a,b,*[c[j,k] for c in hist],
                            *[100*c[j,k]/c[j].sum() if c[j].sum() else np.nan for c in hist]])
    fig.suptitle(label+' · EXT_TRIG only · dQ/dx by drift time')
    fig.supxlabel('Segment dQ/dx (ke⁻/cm) · normalized within each panel · no added lifetime correction')
    fig.supylabel('Displayed segment weight per bin (%)')
    fig.savefig(out/'dqdx_mosaic.pdf')
    plt.close(fig)
    csv_write(out/'dqdx_mosaic.csv',['low_us','high_us','low_dqdx','high_dqdx','data_n','mc_n',
              'weighted_mc_sum','shared_data_n','shared_mc_n','data_pct','mc_pct','weighted_mc_pct',
              'shared_data_pct','shared_mc_pct'],records)


def run(args):
    if args.min_mc_tracks<1 or args.bootstrap_samples<2 or args.seed<0:
        raise ValueError('Invalid minimum count, bootstrap count or seed')
    step = args.angle_step
    nphi = 180//step
    size = (90//step)*nphi
    out = Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    report = dict(status='running', settings=vars(args), inputs={'segments':file_identity(args.segments)},
                  samples={}, reference='EXT_TRIG minus 2 ticks', bootstrap='Independent Exp(1) track multipliers, fixed shared cells, weights refitted',
                  source_hashes=code_hashes(['analysis/'+n+'.py' for n in
                    ('angular_reweight','segments','track_angles','ext_trig_profiles','t0_comparison',
                     'hit_diagnostics','dqdx_drift_mosaic')]+['pixel_dqdx/segments.py']))
    write_json(out/'manifest.json',report)
    try:
        rows, pixels = replay(args,out,report)
        tick = report['tick_us']
        if not np.isclose(tick, .1, rtol=1e-10, atol=0):
            raise ValueError('Expected 0.1 μs CRS ticks for matched 0–5000 tick and 0–500 μs ranges')
        samples = []
        for sid, kind in enumerate(SAMPLES):
            keep = (rows['sample_id']==sid) & (rows['t_drift']>=0) & (rows['t_drift']<=5000)
            samples.append(prepare(rows[keep],pixels[keep],report['inputs'][kind]['path'],step,tick))
        counts,shared,masks = weights(samples,size,args.min_mc_tracks)
        print('Fitting angular weights and bootstrapping',flush=True)
        curves,ratio = profiles(out,samples,masks,size,args)
        csv_write(out/'angular_weights.csv',['drift_low_deg','drift_high_deg','phi_low_deg','phi_high_deg',
                  'data_tracks','mc_tracks','shared','mc_weight'],
                  ([i//nphi*step,(i//nphi+1)*step,i%nphi*step,(i%nphi+1)*step,
                    counts[0][i],counts[1][i],shared[i],ratio[i]] for i in range(size)))
        for kind,s,m in zip(SAMPLES,samples,masks):
            audit = report['samples'][kind]
            audit.update(tracks=len(m), shared_tracks=int(m.sum()), shared_fraction=float(m.mean()),
                         undefined_azimuth=int((s['cells']<0).sum()),segments=len(s['idx']),
                         shared_segments=int(m[s['idx']].sum()))
            print(kind,audit,flush=True)
        w = curves[2]
        report.update(max_weight=float(w.max()), effective_mc_tracks=float(w.sum()**2/(w@w)),
                      shared_cells=int(shared.sum()))
        mosaic(out,samples,curves,args.label)
        if any(file_identity(v['path'])!=v for v in report['inputs'].values()):
            raise ValueError('Inputs changed during analysis')
        report['status']='complete'
        print('Effective MC tracks',report['effective_mc_tracks'],'maximum weight',report['max_weight'])
    except Exception as exc:
        report.update(status='failed',error=str(exc))
        raise
    finally:
        write_json(out/'manifest.json',report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segments',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--label',default='FSD Cube')
    p.add_argument('--angle-step',type=int,choices=[5,10,15,18,30,45,90],default=10)
    p.add_argument('--min-mc-tracks',type=int,default=5)
    p.add_argument('--bootstrap-samples',type=int,default=1000)
    p.add_argument('--seed',type=int,default=12345)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
