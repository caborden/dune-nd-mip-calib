"""Audit FLOW selection coordinates against the FSD Cube analysis conventions.

Exact full-sample ranges, regressions and pixel maps; bounded random samples for
scatter plots and approximate quantiles. No t0 validation is inferred.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from contextlib import ExitStack
import resource
import sqlite3
import sys
import tempfile
import time
import gc

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .io import file_identity, write_json, code_hashes
from .selection_hits import PIXEL_KEYS


def native(v):
    if isinstance(v, bytes): return v.decode(errors='replace')
    if isinstance(v, np.ndarray): return native(v.tolist())
    if isinstance(v, (tuple,list)): return [native(x) for x in v]
    if isinstance(v, np.generic): return native(v.item())
    if isinstance(v, dict): return {str(k):native(x) for k,x in v.items()}
    if isinstance(v, float) and not np.isfinite(v): return None
    return v


class Regression:
    def __init__(self):
        self.n=0; self.mean=np.zeros(2); self.m2=np.zeros((2,2))

    def add(self, t, x):
        good=np.isfinite(t)&np.isfinite(x)
        a=np.column_stack([t[good],x[good]])
        n=len(a)
        if not n: return
        mean=a.mean(axis=0); d=mean-self.mean
        centered=a-mean
        self.m2 += centered.T@centered + np.outer(d,d)*self.n*n/(self.n+n)
        self.mean += d*n/(self.n+n); self.n+=n

    def merge(self, other):
        if not other.n: return
        n=self.n+other.n; delta=other.mean-self.mean
        self.m2 += other.m2 + np.outer(delta,delta)*self.n*other.n/n
        self.mean += delta*other.n/n; self.n=n

    def result(self):
        if self.n<2 or self.m2[0,0]<=0: return (self.n,np.nan,np.nan,np.nan,np.nan)
        slope=self.m2[0,1]/self.m2[0,0]
        residual=max(0.,self.m2[1,1]-self.m2[0,1]*slope)
        r2=1-residual/self.m2[1,1] if self.m2[1,1]>0 else np.nan
        return self.n,slope,self.mean[1]-slope*self.mean[0],np.sqrt(residual/self.n),r2


class Group:
    def __init__(self, capacity, seed):
        self.n=0; self.low=np.full(3,np.inf); self.high=np.full(3,-np.inf)
        self.invalid=np.zeros(3,dtype=int); self.out=np.zeros(3,dtype=int)
        self.reg=[Regression() for _ in range(3)]
        self.points=np.empty((0,4)); self.priority=np.empty(0)
        self.rng=np.random.default_rng(seed); self.capacity=capacity
        self.pixels={}; self.invalid_pixel_hits=0

    def add(self, h, bounds):
        self.n+=len(h)
        points=np.column_stack([h[k] for k in ['x','y','z','t_drift']]).astype(float)
        for i in range(3):
            x=points[:,i]; good=np.isfinite(x)
            self.invalid[i]+=np.count_nonzero(~good)
            if good.any():
                self.low[i]=min(self.low[i],x[good].min()); self.high[i]=max(self.high[i],x[good].max())
            self.out[i]+=np.count_nonzero(good&((x<bounds[i][0])|(x>bounds[i][1])))
            self.reg[i].add(points[:,3],x)
        priorities=self.rng.random(len(h))
        self.points=np.concatenate([self.points,points]); self.priority=np.r_[self.priority,priorities]
        if len(self.priority)>self.capacity:
            keep=np.argpartition(self.priority,self.capacity-1)[:self.capacity]
            self.priority=self.priority[keep]; self.points=self.points[keep]
        good=np.isfinite(points[:,1:3]).all(axis=1)
        for k in PIXEL_KEYS: good &= np.isfinite(h[k])&(h[k]>=0)
        self.invalid_pixel_hits+=np.count_nonzero(~good)
        h=h[good]
        if not len(h): return
        keys,inv,counts=np.unique(h[PIXEL_KEYS],return_inverse=True,return_counts=True)
        xy=np.column_stack([h['y'],h['z']])
        low=np.full((len(keys),2),np.inf); high=-low.copy(); sums=np.zeros_like(low)
        np.minimum.at(low,inv,xy); np.maximum.at(high,inv,xy); np.add.at(sums,inv,xy)
        for key,n,lo,hi,total in zip(keys,counts,low,high,sums):
            key=tuple(int(key[k]) for k in PIXEL_KEYS)
            if key not in self.pixels: self.pixels[key]=[0,lo.copy(),hi.copy(),np.zeros(2)]
            old=self.pixels[key];old[0]+=int(n);old[1]=np.minimum(old[1],lo);old[2]=np.maximum(old[2],hi);old[3]+=total

    def merge(self, other):
        """Pool exact statistics and the smallest random priorities, not file means."""
        self.n+=other.n
        self.low=np.minimum(self.low,other.low); self.high=np.maximum(self.high,other.high)
        self.invalid+=other.invalid; self.out+=other.out
        self.invalid_pixel_hits+=other.invalid_pixel_hits
        for a,b in zip(self.reg,other.reg): a.merge(b)
        self.points=np.concatenate([self.points,other.points])
        self.priority=np.concatenate([self.priority,other.priority])
        if len(self.priority)>self.capacity:
            keep=np.argpartition(self.priority,self.capacity-1)[:self.capacity]
            self.priority=self.priority[keep]; self.points=self.points[keep]
        for key,(n,lo,hi,total) in other.pixels.items():
            if key not in self.pixels:
                self.pixels[key]=[n,lo.copy(),hi.copy(),total.copy()]
            else:
                a=self.pixels[key]; a[0]+=n
                np.minimum(a[1],lo,out=a[1]); np.maximum(a[2],hi,out=a[2]); a[3]+=total



def write_csv(path, header, rows):
    with Path(path).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)


def compare_pixels(groups, tolerance):
    pooled={}
    for (kind,_,_),g in groups.items():
        for key,(n,lo,hi,total) in g.pixels.items():
            d=pooled.setdefault(kind,{})
            if key not in d:d[key]=[0,lo.copy(),hi.copy(),np.zeros(2)]
            a=d[key];a[0]+=n;a[1]=np.minimum(a[1],lo);a[2]=np.maximum(a[2],hi);a[3]+=total
    return list(pixel_comparison_rows(pooled.get('data',{}),pooled.get('mc',{}),tolerance))


def pixel_comparison_rows(data, mc, tolerance):
    for key in sorted(set(data)|set(mc)):
        a,b=data.get(key),mc.get(key)
        if a is None or b is None:
            yield [*key,'data_only' if b is None else 'mc_only',np.nan,np.nan]
            continue
        delta=b[3]/b[0]-a[3]/a[0]
        status=('variable_mapping' if np.any(a[2]-a[1]>tolerance) or np.any(b[2]-b[1]>tolerance)
                else 'different_position' if np.any(abs(delta)>tolerance) else 'consistent_position')
        yield [*key,status,*delta]



HEADERS={'geometry_bounds.csv': ['sample', 'file_id', 'axis', 'declared_low_cm', 'declared_high_cm', 'assumed_low_cm', 'assumed_high_cm', 'matches_assumed_bounds', 'bounds_status'], 'coordinate_summary.csv': ['sample', 'file_id', 'io_group', 'axis', 'selected_hits', 'nonfinite', 'min_cm', 'sample_q01_cm', 'sample_median_cm', 'sample_q99_cm', 'max_cm', 'outside_assumed_range', 'outside_fraction', 'fit_hits', 'slope_cm_per_tick', 'intercept_cm', 'residual_rms_cm', 'r_squared'], 'pixels.csv': ['sample', 'file_id', 'io_group', 'io_channel', 'chip_id', 'channel_id', 'hits', 'mean_y', 'mean_z', 'min_y', 'min_z', 'max_y', 'max_z', 'variable_position'], 'pixel_comparison.csv': ['io_group', 'io_channel', 'chip_id', 'channel_id', 'status', 'mc_minus_data_y_cm', 'mc_minus_data_z_cm'], 'segment_range_check.csv': ['sample', 'file_id', 'group', 'segments', 'nonfinite_yz', 'outside_yz', 'outside_fraction_finite'], 'group_summary.csv': ['sample', 'file_id', 'io_group', 'selected_hits', 'invalid_pixel_hits', 'variable_pixels']}

def peak_rss_mib():
    # ru_maxrss is bytes on macOS and KiB on Linux. Includes earlier process peaks.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)


class Progress:
    def __init__(self, interval):
        self.start=time.monotonic(); self.last=self.start; self.interval=interval

    def report(self, message, force=False):
        now=time.monotonic()
        if force or now-self.last>=self.interval:
            print(f'[{now-self.start:.1f}s; peak RSS {peak_rss_mib():.1f} MiB] {message}',flush=True)
            self.last=now


class BatchedPDF:
    """Close the PDF backend regularly: it retains raster images until close."""
    def __init__(self, path, limit, progress):
        self.path=Path(path); self.limit=limit; self.progress=progress
        self.pdf=None; self.pages=0; self.batch=0; self.in_batch=0

    def savefig(self, fig):
        if self.pdf is None:
            self.batch+=1
            path=self.path if self.batch==1 else self.path.with_name(f'{self.path.stem}_{self.batch:03d}.pdf')
            path.parent.mkdir(parents=True,exist_ok=True)
            self.pdf=PdfPages(path); self.in_batch=0
        self.pdf.savefig(fig); self.pages+=1; self.in_batch+=1
        if self.in_batch>=self.limit: self.close()

    def close(self):
        if self.pdf is not None:
            self.pdf.close(); self.pdf=None
            gc.collect()
            self.progress.report(f'{self.path.name}: {self.pages} pages written; batch {self.batch} closed',True)


def plot_group(key, g, bounds, pdf, maps):
    kind,file_id,io=key
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for i,ax in enumerate(axes):
        x=g.points[:,i]
        fit=g.reg[i].result()
        ax.scatter(g.points[:,3],x,s=2,alpha=.25,rasterized=True)
        if np.isfinite(fit[1]):
            t=g.points[:,3];t=t[np.isfinite(t)]
            if len(t):tt=np.array([t.min(),t.max()]);ax.plot(tt,fit[2]+fit[1]*tt,color='red')
        ax.set(xlabel='Stored t_drift [CRS ticks]',ylabel='xyz'[i]+' [cm]',title=f'slope={fit[1]:.5g}; residual RMS={fit[3]:.3g} cm')
        for edge in bounds[i]:ax.axhline(edge,color='gray',ls='--',lw=.7)
    fig.suptitle(f'{kind}, source {file_id}, IO group {io} — random scatter sample; full-sample fit');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    keys=sorted(g.pixels)
    if keys:
        xy=np.array([g.pixels[k][3]/g.pixels[k][0] for k in keys]);n=np.array([g.pixels[k][0] for k in keys])
        m=axes[0].scatter(xy[:,0],xy[:,1],c=np.log10(n),s=12);fig.colorbar(m,ax=axes[0],label='log10 selected hit count')
        chips=[(k[1],k[2]) for k in keys];lookup={c:i for i,c in enumerate(sorted(set(chips)))};colors=[lookup[c] for c in chips]
        axes[1].scatter(xy[:,0],xy[:,1],c=colors,cmap='tab20',s=12)
        for j in np.unique(np.linspace(0,len(keys)-1,min(10,len(keys))).astype(int)):
            axes[1].annotate('/'.join(map(str,keys[j][1:])),xy[j],fontsize=6,xytext=(-3,3),textcoords='offset points',ha='right')
    for ax in axes:
        ax.set(xlabel='y [cm]',ylabel='z [cm]',aspect='equal')
        ax.plot([bounds[1,0],bounds[1,1],bounds[1,1],bounds[1,0],bounds[1,0]],[bounds[2,0],bounds[2,0],bounds[2,1],bounds[2,1],bounds[2,0]],'k--',lw=1)
    axes[0].set_title('Occupancy');axes[1].set_title('Color: IO-channel/chip; labels: IO-channel/chip/channel')
    fig.suptitle(f'{kind}, source {file_id}, IO group {io}');fig.tight_layout();maps.savefig(fig);plt.close(fig)

def index_sources(hits, db, chunk_rows, progress):
    """Disk index of contiguous runs; a source may recur in any later chunk."""
    db.execute('DROP TABLE IF EXISTS runs')
    db.execute('CREATE TABLE runs (file_id INTEGER, start INTEGER, stop INTEGER)')
    pending=None
    for start in range(0,len(hits),chunk_rows):
        ids=hits.fields('file_id')[start:start+chunk_rows]
        edges=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
        batch=[]
        for a,b in zip(edges[:-1],edges[1:]):
            item=(int(ids[a]),int(start+a),int(start+b))
            if pending is not None and pending[0]==item[0]: pending=(pending[0],pending[1],item[2])
            else:
                if pending is not None: batch.append(pending)
                pending=item
        db.executemany('INSERT INTO runs VALUES (?,?,?)',batch)
        db.commit()
        progress.report(f'Indexing source ranges: {start+len(ids):,}/{len(hits):,} hit rows')
    if pending is not None: db.execute('INSERT INTO runs VALUES (?,?,?)',pending)
    db.execute('CREATE INDEX runs_source ON runs(file_id,start)'); db.commit()
    progress.report(f'Source range index complete: {len(hits):,} hit rows',True)


def segment_counts(ds, kinds, bounds, db, chunk_rows, progress):
    """Vectorize masks/grouping; disk aggregation bounds memory across files."""
    db.execute('CREATE TABLE counts (sample TEXT, file_id INTEGER, grp BLOB, n INTEGER, invalid INTEGER, outside INTEGER, PRIMARY KEY(sample,file_id,grp))')
    for start in range(0,len(ds),chunk_rows):
        h=ds[start:start+chunk_rows]
        keys,inv,n=np.unique(h[['sample_id','file_id','group']],return_inverse=True,return_counts=True)
        good=np.isfinite(h['y'])&np.isfinite(h['z'])
        outside=good&((h['y']<bounds[1,0])|(h['y']>bounds[1,1])|(h['z']<bounds[2,0])|(h['z']>bounds[2,1]))
        invalid=np.bincount(inv,weights=~good,minlength=len(keys))
        excluded=np.bincount(inv,weights=outside,minlength=len(keys))
        db.executemany('INSERT INTO counts VALUES (?,?,?,?,?,?) ON CONFLICT(sample,file_id,grp) DO UPDATE SET n=n+excluded.n, invalid=invalid+excluded.invalid, outside=outside+excluded.outside',
            ((kinds[int(k['sample_id'])],int(k['file_id']),bytes(k['group']),int(a),int(b),int(c)) for k,a,b,c in zip(keys,n,invalid,excluded)))
        db.commit()
        progress.report(f'Segment range checks: {start+len(h):,}/{len(ds):,} rows')
    progress.report(f'Segment range checks complete: {len(ds):,} rows',True)
    for kind,file_id,group,n,invalid,outside in db.execute('SELECT * FROM counts ORDER BY sample,file_id,grp'):
        yield [kind,file_id,native(group).rstrip('\x00'),n,invalid,outside,outside/(n-invalid) if n>invalid else np.nan]


def write_group(writers,key,g,tolerance):
    for i,axis in enumerate('xyz'):
        x=g.points[:,i]; finite=x[np.isfinite(x)]
        quant=np.quantile(finite,[.01,.5,.99]) if len(finite) else [np.nan]*3
        writers['coordinate_summary.csv'].writerow([*key,axis,g.n,g.invalid[i],g.low[i],*quant,g.high[i],g.out[i],g.out[i]/(g.n-g.invalid[i]) if g.n>g.invalid[i] else np.nan,*g.reg[i].result()])
    variable=0
    for k,(n,lo,hi,total) in sorted(g.pixels.items()):
        flag=bool(np.any(hi-lo>tolerance)); variable+=flag
        writers['pixels.csv'].writerow([*key,*k[1:],n,*(total/n),*lo,*hi,flag])
    writers['group_summary.csv'].writerow([*key,g.n,g.invalid_pixel_hits,variable])



def physical_position_comparison(pooled, out, tolerance):
    """Bidirectional physical-position matches; report ambiguity instead of relabeling."""
    from scipy.spatial import cKDTree
    counts={'data':Counter(),'mc':Counter()}
    with (out/'pixel_position_comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample',*PIXEL_KEYS,'y_cm','z_cm','status','opposite_candidates',
                    'matched_io_channel','matched_chip_id','matched_channel_id'])
        for io in sorted({k[2] for k in pooled}):
            maps={kind:pooled[(kind,'pooled',io)].pixels if (kind,'pooled',io) in pooled else {} for kind in ['data','mc']}
            for kind,other in [('data','mc'),('mc','data')]:
                stable={k:p for k,p in maps[other].items() if np.all(p[2]-p[1]<=tolerance)}
                keys=sorted(stable)
                tree=cKDTree([stable[k][3]/stable[k][0] for k in keys]) if keys else None
                for key,(n,lo,hi,total) in sorted(maps[kind].items()):
                    xy=total/n; matches=[]; matched=['','','']
                    if np.any(hi-lo>tolerance): status='variable_mapping'
                    else:
                        if tree is not None: matches=tree.query_ball_point(xy,tolerance,p=np.inf)
                        if len(matches)>1: status='ambiguous_position'
                        elif not matches: status='no_stable_position_match'
                        else:
                            match=keys[matches[0]];matched=list(match[1:])
                            status='same_address' if match==key else 'different_address'
                    w.writerow([kind,*key,*xy,status,len(matches),*matched])
                    counts[kind][status]+=1
    return {kind:dict(c) for kind,c in counts.items()}

def run(args):
    if getattr(args,'extended_checks',False):
        from .coordinate_timing_checks import validate
        validate(args)
    bounds=np.asarray([args.x_range,args.y_range,args.z_range],float)
    pages=getattr(args,'pdf_pages_per_file',8)
    interval=getattr(args,'progress_every_seconds',30.)
    per_source=getattr(args,'per_source_plots',False)
    if not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]): raise ValueError('Invalid coordinate ranges')
    if args.plot_sample<2 or args.chunk_rows<1 or args.seed<0 or not np.isfinite(args.pixel_tolerance_cm) or args.pixel_tolerance_cm<0 or pages<1 or not np.isfinite(interval) or interval<=0: raise ValueError('Invalid audit settings')
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=False)
    progress=Progress(interval)
    manifest=dict(status='running',settings=vars(args),inputs={},
        metadata_file='source_metadata.jsonl',groups_file='group_summary.csv',
        definitions=dict(population='selected_track_id >= 0; no segment/fiducial cuts on hit audit',
        fit='coordinate = intercept_cm + slope_cm_per_tick * stored t_drift; all finite pairs',
        quantiles='Approximate: uniform random priority sample per source and IO group; pooled plots use merged priority samples',
        pixel_comparison='Provisional equality of same full electronics address; requires corresponding data/MC numbering',
        limitation='Checks coordinate construction, not t0 accuracy or independent drift geometry'))
    write_json(out/'manifest.json',manifest)
    pooled={}; sources_done=0; groups_done=0; max_source_groups=0
    try:
        with ExitStack() as stack:
            scratch=stack.enter_context(tempfile.TemporaryDirectory(prefix='.audit-index-',dir=out))
            db=sqlite3.connect(str(Path(scratch)/'index.sqlite')); stack.callback(db.close)
            db.execute('PRAGMA cache_size=-8192'); db.execute('PRAGMA temp_store=FILE')
            writers={}
            for name,header in HEADERS.items():
                f=stack.enter_context((out/name).open('w',newline=''))
                writers[name]=csv.writer(f); writers[name].writerow(header)
            metadata=stack.enter_context((out/'source_metadata.jsonl').open('w'))
            pdf=BatchedPDF(out/'coordinates_vs_drift.pdf',pages,progress)
            maps=BatchedPDF(out/'pixel_maps.pdf',pages,progress)
            source_pdf=BatchedPDF(out/'per_source/coordinates_vs_drift.pdf',pages,progress)
            source_maps=BatchedPDF(out/'per_source/pixel_maps.pdf',pages,progress)
            for dest in (pdf,maps,source_pdf,source_maps): stack.callback(dest.close)
            sid=file_identity(args.segments)
            with h5py.File(args.segments,'r') as seg:
                if seg.attrs.get('status')!='complete': raise ValueError('Incomplete segments')
                kinds={}
                for sample_id,sample in seg['samples'].items():
                    kind=sample.attrs['sample_kind']; kinds[int(sample_id)]=kind
                    if kind not in {'data','mc'}: raise ValueError('Unsupported sample kind')
                    path=getattr(args,kind+'_selection') or sample.attrs['input_file']
                    identity=file_identity(path); manifest['inputs'][kind]=identity
                    for attr,name in [('input_size_bytes','size'),('input_mtime_ns','mtime_ns')]:
                        if identity[name]!=sample.attrs[attr]: raise ValueError(kind+' selection identity changed')
                    progress.report(f'{kind}: indexing source ranges',True)
                    with h5py.File(path,'r') as f:
                        if f.attrs.get('status')!='complete' or f.attrs.get('schema_version')!='2.0': raise ValueError('Expected complete schema-2 selection')
                        hits=f['events/hits']; required=set(PIXEL_KEYS+['file_id','selected_track_id','x','y','z','t_drift'])
                        if not required<=set(hits.dtype.names): raise ValueError('Missing hit fields')
                        index_sources(hits,db,args.chunk_rows,progress)
                        for (file_id,) in db.execute('SELECT DISTINCT file_id FROM runs'):
                            if file_id<0 or str(file_id) not in f['sources']: raise ValueError('Unknown source identity')
                        for file_id,source in f['sources'].items():
                            meta={}
                            for name in ['geometry_info','run_info','charge/calib_prompt_hits','combined/t0']:
                                if 'metadata/'+name in source: meta[name]=native(dict(source['metadata/'+name].attrs))
                            metadata.write(json.dumps(dict(sample=kind,file_id=file_id,metadata=meta),allow_nan=False)+'\n')
                            raw=meta.get('geometry_info',{}).get('lar_detector_bounds')
                            declared=np.asarray(raw,dtype=float) if raw is not None else np.empty(0)
                            if declared.shape==(2,3) and np.isfinite(declared).all():
                                for i,axis in enumerate('xyz'):
                                    lo,hi=sorted(declared[:,i])
                                    writers['geometry_bounds.csv'].writerow([kind,file_id,axis,lo,hi,*bounds[i],bool(np.allclose([lo,hi],bounds[i],atol=args.pixel_tolerance_cm,rtol=0)), 'nondegenerate' if hi>lo else 'degenerate_not_volume_bounds'])
                            else: writers['geometry_bounds.csv'].writerow([kind,file_id,'','','','','','','unavailable_or_unsupported_shape'])
                            groups={}
                            for first,stop in db.execute('SELECT start,stop FROM runs WHERE file_id=? ORDER BY start',(int(file_id),)):
                                for start in range(first,stop,args.chunk_rows):
                                    h=hits[start:min(stop,start+args.chunk_rows)]; h=h[h['selected_track_id']>=0]
                                    for io in np.unique(h['io_group']):
                                        io=int(io)
                                        if io<0: raise ValueError('Invalid IO group')
                                        if io not in groups: groups[io]=Group(args.plot_sample,np.random.SeedSequence([args.seed,0 if kind=='data' else 1,int(file_id),io]))
                                        groups[io].add(h[h['io_group']==io],bounds)
                                    progress.report(f'{kind} source {file_id}: reading hit rows through {min(stop,start+args.chunk_rows):,}')
                            max_source_groups=max(max_source_groups,len(groups))
                            for io,g in sorted(groups.items()):
                                key=(kind,int(file_id),io)
                                write_group(writers,key,g,args.pixel_tolerance_cm)
                                if per_source: plot_group(key,g,bounds,source_pdf,source_maps)
                                poolkey=(kind,'pooled',io)
                                if poolkey not in pooled: pooled[poolkey]=Group(args.plot_sample,args.seed)
                                pooled[poolkey].merge(g); groups_done+=1
                            # Delete the loop variable too: it otherwise retains the last group.
                            if groups: del g
                            groups.clear(); sources_done+=1
                            progress.report(f'{kind}: {sources_done} sources finalized; {groups_done} source/IO groups written')
                    progress.report(f'{kind}: selected-hit audit complete',True)
                writers['segment_range_check.csv'].writerows(segment_counts(seg['segments/data'],kinds,bounds,db,args.chunk_rows,progress))
            progress.report(f'Rendering {len(pooled)} pooled overview groups',True)
            for key,g in sorted(pooled.items()): plot_group(key,g,bounds,pdf,maps)
            if not pooled:
                for dest in (pdf,maps):
                    fig=plt.figure(); fig.text(.1,.5,'No selected hits'); dest.savefig(fig); plt.close(fig)
            comparisons=Counter()
            # Compare one physical IO group at a time, keeping no campaign-sized rows.
            for io in sorted({key[2] for key in pooled}):
                data=pooled.get(('data','pooled',io)); mc=pooled.get(('mc','pooled',io))
                for row in pixel_comparison_rows(data.pixels if data else {},mc.pixels if mc else {},args.pixel_tolerance_cm):
                    writers['pixel_comparison.csv'].writerow(row); comparisons[row[4]]+=1
            manifest['pixel_position_comparison_counts']=physical_position_comparison(pooled,out,args.pixel_tolerance_cm)
            if file_identity(args.segments)!=sid or any(file_identity(v['path'])!=v for v in manifest['inputs'].values()): raise ValueError('Input changed during audit')
        if getattr(args,'extended_checks',False):
            from .coordinate_timing_checks import run_checks
            manifest['extended_checks']=run_checks(args,out,manifest['inputs'],progress)
            if file_identity(args.segments)!=sid or any(file_identity(v['path'])!=v for v in manifest['inputs'].values()):
                raise ValueError('Input changed during extended checks')
        manifest.update(status='complete',segment_input=sid,source_count=sources_done,source_io_group_count=groups_done,
            max_active_source_groups=max_source_groups,pooled_io_group_count=len(pooled),
            pixel_comparison_counts=dict(comparisons),source_hashes=code_hashes(['analysis/coordinate_audit.py','analysis/coordinate_timing_checks.py','analysis/segments.py','analysis/hit_followups.py','analysis/hit_diagnostics.py']))
    except Exception as exc:
        manifest.update(status='failed',error=str(exc)); raise
    finally:
        manifest['peak_rss_mib']=peak_rss_mib()
        write_json(out/'manifest.json',native(manifest))
    progress.report(f'Complete: {out}',True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segments',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--data-selection');p.add_argument('--mc-selection')
    p.add_argument('--x-range',type=float,nargs=2,default=[0,46.788])
    p.add_argument('--y-range',type=float,nargs=2,default=[0,29.388])
    p.add_argument('--z-range',type=float,nargs=2,default=[0,47.616])
    p.add_argument('--pixel-tolerance-cm',type=float,default=1e-5)
    p.add_argument('--plot-sample',type=int,default=10000)
    p.add_argument('--chunk-rows',type=int,default=100000)
    p.add_argument('--seed',type=int,default=12345)
    p.add_argument('--per-source-plots',action='store_true',help='Also render every source/IO group in bounded PDF batches')
    p.add_argument('--pdf-pages-per-file',type=int,default=8,help='Maximum pages per PDF, including optional per-source PDFs')
    p.add_argument('--progress-every-seconds',type=float,default=30,help='Progress interval; stage ends and PDF closure always reported')
    from .coordinate_timing_checks import add_arguments
    add_arguments(p)
    run(p.parse_args())

if __name__=='__main__':main()
