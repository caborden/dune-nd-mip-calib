"""Audit FLOW selection coordinates against the FSD Cube analysis conventions.

Exact full-sample ranges, regressions and pixel maps; bounded random samples for
scatter plots and approximate quantiles. No t0 validation is inferred.
"""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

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
    rows=[]
    data,mc=pooled.get('data',{}),pooled.get('mc',{})
    for key in sorted(set(data)|set(mc)):
        a,b=data.get(key),mc.get(key)
        if a is None or b is None:
            rows.append([*key,'data_only' if b is None else 'mc_only',np.nan,np.nan]);continue
        delta=b[3]/b[0]-a[3]/a[0]
        status=('variable_mapping' if np.any(a[2]-a[1]>tolerance) or np.any(b[2]-b[1]>tolerance)
                else 'different_position' if np.any(abs(delta)>tolerance) else 'consistent_position')
        rows.append([*key,status,*delta])
    return rows


def run(args):
    bounds=np.asarray([args.x_range,args.y_range,args.z_range],float)
    if not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):raise ValueError('Invalid coordinate ranges')
    if args.plot_sample<2 or args.chunk_rows<1 or args.seed<0 or not np.isfinite(args.pixel_tolerance_cm) or args.pixel_tolerance_cm<0:raise ValueError('Invalid audit settings')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    manifest=dict(status='running',settings=vars(args),inputs={},metadata={},
        definitions=dict(population='selected_track_id >= 0; no segment/fiducial cuts on hit audit',
        fit='coordinate = intercept_cm + slope_cm_per_tick * stored t_drift; all finite pairs',
        quantiles='Approximate: uniform random priority sample per source and IO group',
        pixel_comparison='Provisional equality of same full electronics address; requires corresponding data/MC numbering',
        limitation='Checks coordinate construction, not t0 accuracy or independent drift geometry'))
    write_json(out/'manifest.json',manifest)
    groups={};segment_rows=[];metadata_rows=[]
    try:
        sid=file_identity(args.segments)
        with h5py.File(args.segments,'r') as seg:
            if seg.attrs.get('status')!='complete':raise ValueError('Incomplete segments')
            kinds={}
            for sample_id,sample in seg['samples'].items():
                kind=sample.attrs['sample_kind'];kinds[int(sample_id)]=kind
                if kind not in {'data','mc'}:raise ValueError('Unsupported sample kind')
                path=getattr(args,kind+'_selection') or sample.attrs['input_file']
                identity=file_identity(path);manifest['inputs'][kind]=identity
                for attr,name in [('input_size_bytes','size'),('input_mtime_ns','mtime_ns')]:
                    if identity[name]!=sample.attrs[attr]:raise ValueError(kind+' selection identity changed')
                with h5py.File(path,'r') as f:
                    if f.attrs.get('status')!='complete' or f.attrs.get('schema_version')!='2.0':raise ValueError('Expected complete schema-2 selection')
                    hits=f['events/hits'];required=set(PIXEL_KEYS+['file_id','selected_track_id','x','y','z','t_drift'])
                    if not required<=set(hits.dtype.names):raise ValueError('Missing hit fields')
                    manifest['metadata'][kind]={}
                    for file_id,source in f['sources'].items():
                        meta={}
                        for name in ['geometry_info','run_info','charge/calib_prompt_hits','combined/t0']:
                            if 'metadata/'+name in source:meta[name]=native(dict(source['metadata/'+name].attrs))
                        manifest['metadata'][kind][file_id]=meta
                        raw=meta.get('geometry_info',{}).get('lar_detector_bounds')
                        declared=np.asarray(raw,dtype=float) if raw is not None else np.empty(0)
                        if declared.shape==(2,3) and np.isfinite(declared).all():
                            for i,axis in enumerate('xyz'):
                                lo,hi=sorted(declared[:,i])
                                metadata_rows.append([kind,file_id,axis,lo,hi,*bounds[i],bool(np.allclose([lo,hi],bounds[i],atol=args.pixel_tolerance_cm,rtol=0)), 'nondegenerate' if hi>lo else 'degenerate_not_volume_bounds'])
                        else:
                            metadata_rows.append([kind,file_id,'','','','','','','unavailable_or_unsupported_shape'])
                    for start in range(0,len(hits),args.chunk_rows):
                        h=hits[start:start+args.chunk_rows];h=h[h['selected_track_id']>=0]
                        for key in np.unique(h[['file_id','io_group']]):
                            file_id,io=int(key['file_id']),int(key['io_group'])
                            if str(file_id) not in f['sources']:raise ValueError('Unknown source identity')
                            k=(kind,file_id,io)
                            if k not in groups:groups[k]=Group(args.plot_sample,np.random.SeedSequence([args.seed,0 if kind=='data' else 1,file_id,io]))
                            groups[k].add(h[(h['file_id']==file_id)&(h['io_group']==io)],bounds)
                print(kind,'selected-hit audit complete',flush=True)
            counts={}
            ds=seg['segments/data']
            for start in range(0,len(ds),args.chunk_rows):
                for r in ds[start:start+args.chunk_rows]:
                    key=(kinds[int(r['sample_id'])],int(r['file_id']),native(r['group']).rstrip('\x00'))
                    c=counts.setdefault(key,np.zeros(3,dtype=np.int64));c[0]+=1
                    yz=np.array([r['y'],r['z']]);good=np.isfinite(yz).all()
                    c[1]+=not good;c[2]+=good and (np.any(yz<bounds[1:,0]) or np.any(yz>bounds[1:,1]))
            segment_rows=[[*k,*v,v[2]/(v[0]-v[1]) if v[0]>v[1] else np.nan] for k,v in sorted(counts.items())]
        rows=[];pixels=[];summaries=[]
        with PdfPages(out/'coordinates_vs_drift.pdf') as pdf, PdfPages(out/'pixel_maps.pdf') as maps:
            for key,g in sorted(groups.items()):
                kind,file_id,io=key
                fig,axes=plt.subplots(1,3,figsize=(14,4))
                for i,ax in enumerate(axes):
                    x=g.points[:,i];finite=x[np.isfinite(x)]
                    quant=np.quantile(finite,[.01,.5,.99]) if len(finite) else [np.nan]*3
                    fit=g.reg[i].result()
                    rows.append([*key,'xyz'[i],g.n,g.invalid[i],g.low[i],*quant,g.high[i],g.out[i],g.out[i]/(g.n-g.invalid[i]) if g.n>g.invalid[i] else np.nan,*fit])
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
                    chips=[(k[1],k[2]) for k in keys];unique=sorted(set(chips));colors=[unique.index(c) for c in chips]
                    axes[1].scatter(xy[:,0],xy[:,1],c=colors,cmap='tab20',s=12)
                    for j in np.unique(np.linspace(0,len(keys)-1,min(10,len(keys))).astype(int)):
                        axes[1].annotate('/'.join(map(str,keys[j][1:])),xy[j],fontsize=6,xytext=(-3,3),textcoords='offset points',ha='right')
                    for k in keys:
                        n,lo,hi,total=g.pixels[k];pixels.append([*key,*k[1:],n,*(total/n),*lo,*hi,bool(np.any(hi-lo>args.pixel_tolerance_cm))])
                for ax in axes:
                    ax.set(xlabel='y [cm]',ylabel='z [cm]',aspect='equal')
                    ax.plot([bounds[1,0],bounds[1,1],bounds[1,1],bounds[1,0],bounds[1,0]],[bounds[2,0],bounds[2,0],bounds[2,1],bounds[2,1],bounds[2,0]],'k--',lw=1)
                axes[0].set_title('Occupancy');axes[1].set_title('Color: IO-channel/chip; labels: IO-channel/chip/channel')
                fig.suptitle(f'{kind}, source {file_id}, IO group {io}');fig.tight_layout();maps.savefig(fig);plt.close(fig)
                summaries.append(dict(sample=kind,file_id=file_id,io_group=io,selected_hits=g.n,invalid_pixel_hits=int(g.invalid_pixel_hits),variable_pixels=sum(np.any(p[2]-p[1]>args.pixel_tolerance_cm) for p in g.pixels.values())))
            if not groups:
                for dest in [pdf,maps]:
                    fig=plt.figure();fig.text(.1,.5,'No selected hits');dest.savefig(fig);plt.close(fig)
        comparisons=compare_pixels(groups,args.pixel_tolerance_cm)
        write_csv(out/'geometry_bounds.csv',['sample','file_id','axis','declared_low_cm','declared_high_cm','assumed_low_cm','assumed_high_cm','matches_assumed_bounds','bounds_status'],metadata_rows)
        write_csv(out/'coordinate_summary.csv',['sample','file_id','io_group','axis','selected_hits','nonfinite','min_cm','sample_q01_cm','sample_median_cm','sample_q99_cm','max_cm','outside_assumed_range','outside_fraction','fit_hits','slope_cm_per_tick','intercept_cm','residual_rms_cm','r_squared'],rows)
        write_csv(out/'pixels.csv',['sample','file_id','io_group','io_channel','chip_id','channel_id','hits','mean_y','mean_z','min_y','min_z','max_y','max_z','variable_position'],pixels)
        write_csv(out/'pixel_comparison.csv',PIXEL_KEYS+['status','mc_minus_data_y_cm','mc_minus_data_z_cm'],comparisons)
        write_csv(out/'segment_range_check.csv',['sample','file_id','group','segments','nonfinite_yz','outside_yz','outside_fraction_finite'],segment_rows)
        if file_identity(args.segments)!=sid or any(file_identity(v['path'])!=v for v in manifest['inputs'].values()):raise ValueError('Input changed during audit')
        manifest.update(status='complete',segment_input=sid,groups=native(summaries),pixel_comparison_counts=dict(Counter(r[4] for r in comparisons)),source_hashes=code_hashes(['analysis/coordinate_audit.py']))
    except Exception as exc:
        manifest.update(status='failed',error=str(exc));raise
    finally:write_json(out/'manifest.json',native(manifest))
    print('Complete:',out,flush=True)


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
    run(p.parse_args())

if __name__=='__main__':main()
