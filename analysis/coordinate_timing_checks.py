"""Optional streaming timing and matched-geometry checks for coordinate_audit.

Distance is reconstructed, not independent of t0. Histograms use raw counts and
explicit denominators; segment profiles are descriptive (no hit-wise errors).
"""
import csv
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt

from .coordinate_audit import BatchedPDF, native
from .hit_diagnostics import verify_tables
from .hit_followups import geometry, index
from .segments import build_segments
from .selection_hits import PIXEL_KEYS

METRICS = ['hits', 'distinct_pixels', 'repeat_hits', 'segment_charge', 'charge_per_hit']
LABELS = ['Hits / segment', 'Distinct pixels / segment', 'Repeat hits / segment',
          'Stored Q / segment [ke−]', 'Segment Q / N [ke−]']


def scalar(attrs, name):
    value = np.asarray(attrs.get(name, np.nan))
    return float(value.reshape(-1)[0]) if value.size == 1 else np.nan


def add_arguments(p):
    p.add_argument('--extended-checks', action='store_true', help='Timing metadata, t0 tails, verified segment profiles and angle/position checks')
    p.add_argument('--timing-range-ticks', type=float, nargs=2, default=[-10000,15000])
    p.add_argument('--timing-bins', type=int, default=250)
    p.add_argument('--profile-time-range', type=float, nargs=2, default=[0,5000])
    p.add_argument('--profile-distance-range', type=float, nargs=2, default=[0,50])
    p.add_argument('--profile-bins', type=int, default=9)
    p.add_argument('--check-angle-edges', type=float, nargs='+', default=[0,30,60,90])
    p.add_argument('--check-y-edges', type=float, nargs='+', default=[119,134,149])
    p.add_argument('--check-z-edges', type=float, nargs='+', default=[0,23.808,47.616])
    p.add_argument('--tail-examples', type=int, default=20, help='Maximum negative and long-time example events per sample/type/category')
    p.add_argument('--check-min-segments', type=int, default=30)


def validate(a):
    for name in ['timing_range_ticks','profile_time_range','profile_distance_range',
                 'check_angle_edges','check_y_edges','check_z_edges']:
        values=np.asarray(getattr(a,name))
        if len(values)<2 or not np.isfinite(values).all() or np.any(np.diff(values)<=0):
            raise ValueError(f'Invalid {name}')
    if min(a.timing_bins,a.profile_bins,a.check_min_segments)<1 or a.tail_examples<0:
        raise ValueError('Invalid extended check counts')


def load_fits(path):
    fits={}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r['axis']=='x':
                fits[(r['sample'],int(r['file_id']),int(r['io_group']))] = (
                    float(r['slope_cm_per_tick']),float(r['intercept_cm']),float(r['residual_rms_cm']))
    return fits


def clock_rows(selection, kind, fits):
    for fid,src in selection['sources'].items():
        attrs=lambda name: src['metadata/'+name].attrs if 'metadata/'+name in src else {}
        run,geo=attrs('run_info'),attrs('geometry_info')
        tick,gap=scalar(run,'crs_ticks'),scalar(geo,'max_drift_distance')
        if not np.isfinite(tick) or tick<=0 or not np.isfinite(gap) or gap<=0:
            raise ValueError(f'{kind} source {fid}: missing positive crs_ticks/max_drift_distance')
        # Preserve all plausible configured velocity values with their metadata paths.
        velocities={}
        if 'metadata' in src:
            def visit(name,obj):
                for key,value in obj.attrs.items():
                    if 'v_drift' in key.lower() or 'drift_velocity' in key.lower():
                        velocities[name+'/'+key]=native(value)
            src['metadata'].visititems(visit)
        for key,(slope,origin,rms) in fits.items():
            if key[:2]!=(kind,int(fid)): continue
            if not np.isfinite([slope,origin,rms]).all() or slope>=0 or rms>1e-3:
                raise ValueError(f'{key}: extended checks require a uniform negative x/drift slope (RMS <= 0.001 cm)')
            yield [kind,int(fid),key[2],tick,scalar(run,'rollover_ticks'),gap,
                   scalar(run,'e_field'),slope,abs(slope)/tick,origin,rms,
                   gap/abs(slope),json.dumps(velocities,allow_nan=False)]


def event_scan(f, kind, fits, a, db, writers, progress):
    """Identity-join t0 on disk; never assume event/t0 row alignment."""
    db.execute('DROP TABLE IF EXISTS tzeros')
    db.execute('CREATE TABLE tzeros (fid INTEGER, ev INTEGER, type INTEGER, ts REAL, PRIMARY KEY(fid,ev))')
    if 'events/t0' not in f: raise ValueError('Extended checks require events/t0')
    ts=f['events/t0']
    for start in range(0,len(ts),a.chunk_rows):
        db.executemany('INSERT INTO tzeros VALUES (?,?,?,?)',
            ((int(r['file_id']),int(r['source_event_row']),int(r['type']),float(r['ts'])) for r in ts[start:start+a.chunk_rows]))
    db.commit()
    edges=np.linspace(*a.timing_range_ticks,a.timing_bins+1)
    hist={}; stats={}; examples=Counter(); previous=0
    events,hits=f['events/data'],f['events/hits']
    for start in range(0,len(events),512):
        for ev in events[start:start+512]:
            fid,eid=int(ev['file_id']),int(ev['source_event_row'])
            tzero=db.execute('SELECT type,ts FROM tzeros WHERE fid=? AND ev=?',(fid,eid)).fetchone()
            if tzero is None: raise ValueError(f'Missing t0 for {kind}/{fid}/{eid}')
            typ,origin=tzero
            lo,hi=int(ev['hit_start']),int(ev['hit_stop'])
            if lo!=previous or not lo<=hi<=len(hits): raise ValueError('Invalid event hit ranges')
            previous=hi
            c=stats.setdefault(typ,Counter()); c['events']+=1
            hist.setdefault(typ,np.zeros(a.timing_bins,dtype=np.int64))
            emin,emax=np.inf,-np.inf; negative=long=selected=0
            for offset in range(lo,hi,a.chunk_rows):
                h=hits[offset:min(hi,offset+a.chunk_rows)]
                if np.any(h['file_id']!=fid) or np.any(h['source_event_row']!=eid): raise ValueError('Event identity mismatch')
                h=h[h['selected_track_id']>=0]; selected+=len(h)
                t=h['t_drift']; good=np.isfinite(t); c['nonfinite']+=int((~good).sum())
                t=t[good]; c['finite_hits']+=len(t)
                hist[typ]+=np.histogram(t,edges)[0]
                c['below_histogram']+=int((t<edges[0]).sum()); c['above_histogram']+=int((t>edges[-1]).sum())
                negative+=int((t<0).sum())
                if len(t): emin=min(emin,float(t.min())); emax=max(emax,float(t.max()))
                gap=scalar(f[f'sources/{fid}/metadata/geometry_info'].attrs,'max_drift_distance')
                for io in np.unique(h['io_group']):
                    slope=fits[(kind,fid,int(io))][0]
                    values=h['t_drift'][h['io_group']==io]
                    long+=int((np.isfinite(values)&(values>gap/abs(slope))).sum())
            c['selected_hits']+=selected; c['events_with_selected_hits']+=int(selected>0)
            c['negative_hits']+=negative; c['beyond_gap_hits']+=long
            c['events_with_negative_hits']+=int(negative>0); c['events_with_beyond_gap_hits']+=int(long>0)
            if np.isfinite(emin):
                c['min_ticks']=min(c.get('min_ticks',np.inf),emin)
                c['max_ticks']=max(c.get('max_ticks',-np.inf),emax)
            for category,count in [('negative',negative),('beyond_gap',long)]:
                if count and examples[(typ,category)]<a.tail_examples:
                    writers['tail_examples.csv'].writerow([kind,fid,eid,typ,category,selected,count,emin,emax,ev['ts_start'],origin])
                    examples[(typ,category)]+=1
        progress.report(f'{kind}: timing event scan {min(start+512,len(events)):,}/{len(events):,}')
    if previous!=len(hits): raise ValueError('Event ranges do not cover hits')
    for typ,c in sorted(stats.items()):
        n=c['finite_hits']
        writers['timing_summary.csv'].writerow([kind,typ]+[c[k] for k in COUNT_FIELDS]+[
            c.get('min_ticks',np.nan),c.get('max_ticks',np.nan),c['negative_hits']/n if n else np.nan,c['beyond_gap_hits']/n if n else np.nan])
        for lo,hi,count in zip(edges[:-1],edges[1:],hist[typ]):
            writers['timing_histograms.csv'].writerow([kind,typ,lo,hi,count,n,count/n if n else np.nan])
    progress.report(f'{kind}: timing event scan complete',True)
    return hist,stats


COUNT_FIELDS=['events','events_with_selected_hits','selected_hits','finite_hits','nonfinite',
              'negative_hits','beyond_gap_hits','events_with_negative_hits','events_with_beyond_gap_hits',
              'below_histogram','above_histogram']


class SegmentChecks:
    def __init__(self,a,fits,kinds):
        self.a,self.fits,self.kinds=a,fits,kinds
        self.edges={'time':np.linspace(*a.profile_time_range,a.profile_bins+1),
                    'distance':np.linspace(*a.profile_distance_range,a.profile_bins+1)}
        self.cells={}; self.audit=Counter(); self.occupancy={}; self.geometry_hist={}
        self.y=np.linspace(a.check_y_edges[0],a.check_y_edges[-1],61)
        self.z=np.linspace(a.check_z_edges[0],a.check_z_edges[-1],61)

    def consume(self,part,rows,memberships):
        kind=self.kinds[int(rows[0]['sample_id'])]; fid=int(rows[0]['file_id'])
        ios=np.unique(part['io_group'])
        if len(ios)!=1: raise ValueError('Extended geometry checks require one drift IO group per segment group')
        slope,origin,_=self.fits[(kind,fid,int(ios[0]))]
        polar,_,length,_=geometry(part,0)
        ai=index(polar,self.a.check_angle_edges)
        for angle in [-1]+([int(ai)] if ai is not None else []):
            key=(kind,angle)
            counts=np.histogram2d(part['y'],part['z'],bins=[self.y,self.z])[0].astype(np.int64)
            if key not in self.occupancy: self.occupancy[key]=[np.zeros_like(counts),0]
            self.occupancy[key][0]+=counts; self.occupancy[key][1]+=len(part)
        seen=set()
        for row,members in zip(rows,memberships):
            hits=part[members]; n=len(hits); pixels=len(np.unique(hits[PIXEL_KEYS]))
            q=float(row['dq']); values=np.array([n,pixels,n-pixels,q,q/n])
            yi,zi=index(float(row['y']),self.a.check_y_edges),index(float(row['z']),self.a.check_z_edges)
            # Inclusive profiles never silently inherit the position acceptance.
            cells=[(-1,-1,-1)]
            if None not in (ai,yi,zi): cells.append((int(ai),int(yi),int(zi)))
            else: self.audit[kind+'_segments_outside_geometry_bins']+=1
            self.audit[kind+'_segments']+=1
            coords={'time':float(row['t_drift']), 'distance':float(np.median(origin-hits['x']))}
            for cell in cells:
                geo_key=(kind,*cell)
                if geo_key not in self.geometry_hist:
                    self.geometry_hist[geo_key]=[np.zeros(100,dtype=int),np.zeros(150,dtype=int),0,0]
                gh=self.geometry_hist[geo_key]; gh[0]+=np.histogram([row['dx']],np.linspace(0,10,101))[0]; gh[2]+=1
                if cell not in seen:
                    gh[1]+=np.histogram([length],np.linspace(0,150,151))[0]; gh[3]+=1; seen.add(cell)
                for coordinate,value in coords.items():
                    b=index(value,self.edges[coordinate])
                    if b is None:
                        if cell==(-1,-1,-1): self.audit[kind+'_'+coordinate+'_outside_range']+=1
                        continue
                    key=(kind,coordinate,*cell)
                    if key not in self.cells: self.cells[key]=np.zeros((self.a.profile_bins,6))
                    self.cells[key][b,0]+=1; self.cells[key][b,1:]+=values

    def cell_label(self,cell):
        if cell==(-1,-1,-1): return 'Inclusive'
        ai,yi,zi=cell
        a=self.a
        return (f'Polar angle {a.check_angle_edges[ai]:g}–{a.check_angle_edges[ai+1]:g} degrees; '
                f'y {a.check_y_edges[yi]:g}–{a.check_y_edges[yi+1]:g} cm; '
                f'z {a.check_z_edges[zi]:g}–{a.check_z_edges[zi+1]:g} cm')

    def export(self,out,progress):
        a=self.a
        with (out/'segment_profiles.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['sample','coordinate','angle_bin','y_bin','z_bin','low','high','segments']+METRICS)
            for key,sums in sorted(self.cells.items()):
                edges=self.edges[key[1]]
                means=np.divide(sums[:,1:],sums[:,:1],out=np.full_like(sums[:,1:],np.nan),where=sums[:,:1]>0)
                w.writerows([*key,lo,hi,int(n),*mean] for lo,hi,n,mean in zip(edges[:-1],edges[1:],sums[:,0],means))
        with (out/'geometry_histograms.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['sample','angle_bin','y_bin','z_bin','variable','low','high','count','total','fraction'])
            for key,(dx,length,ns,nt) in sorted(self.geometry_hist.items()):
                for variable,counts,edges,total in [('dx',dx,np.linspace(0,10,101),ns),('length',length,np.linspace(0,150,151),nt)]:
                    w.writerows([*key,variable,lo,hi,int(n),total,n/total if total else np.nan] for lo,hi,n in zip(edges[:-1],edges[1:],counts))
        with (out/'occupancy.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['sample','angle_bin','y_low','y_high','z_low','z_high','count','selected_track_group_hits','fraction'])
            for key,(counts,total) in sorted(self.occupancy.items()):
                for i,j in np.ndindex(counts.shape): w.writerow([*key,*self.y[i:i+2],*self.z[j:j+2],int(counts[i,j]),total,counts[i,j]/total if total else np.nan])
        pdf=BatchedPDF(out/'segment_checks.pdf',a.pdf_pages_per_file,progress)
        try:
            cells=sorted({k[2:] for k in self.cells})
            for cell in cells:
                fig,axs=plt.subplots(2,5,figsize=(20,7))
                any_draw=False
                for row,coordinate in enumerate(['time','distance']):
                    edges=self.edges[coordinate]; centers=(edges[:-1]+edges[1:])/2
                    for kind,color in [('data','#2ca02c'),('mc','#ff7f0e')]:
                        sums=self.cells.get((kind,coordinate,*cell))
                        if sums is None: continue
                        valid=sums[:,0]>=a.check_min_segments
                        if not valid.any(): continue
                        any_draw=True
                        for j,ax in enumerate(axs[row]):
                            values=np.divide(sums[:,j+1],sums[:,0],out=np.full(a.profile_bins,np.nan),where=valid)
                            ax.plot(centers,values,'o-',label=kind,color=color)
                    for j,ax in enumerate(axs[row]):
                        ax.set(xlabel='Stored drift [ticks]' if coordinate=='time' else 'Reconstructed anode distance [cm]',ylabel=LABELS[j]);ax.grid(alpha=.2)
                        if ax.lines: ax.legend()
                fig.suptitle(self.cell_label(cell)+'; means without error bars');fig.tight_layout()
                if any_draw: pdf.savefig(fig)
                plt.close(fig)
            # Include dx and length comparisons, normalized to all entries (tails retained in CSV totals).
            for cell in sorted({k[1:] for k in self.geometry_hist}):
                fig,axs=plt.subplots(1,2,figsize=(10,4))
                for kind,color in [('data','#2ca02c'),('mc','#ff7f0e')]:
                    g=self.geometry_hist.get((kind,*cell))
                    if g is None: continue
                    for ax,counts,total,edges in zip(axs,g[:2],g[2:],[np.linspace(0,10,101),np.linspace(0,150,151)]):
                        ax.stairs(counts/total if total else counts,edges,label=kind,color=color)
                for ax,label in zip(axs,['Segment dx [cm]','Track/group PCA length [cm]']):
                    ax.set(xlabel=label,ylabel='Fraction per bin');ax.legend()
                fig.suptitle(self.cell_label(cell));fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        finally: pdf.close()
        pdf=BatchedPDF(out/'normalized_occupancy.pdf',a.pdf_pages_per_file,progress)
        try:
            for angle in sorted({key[1] for key in self.occupancy}):
                fig,axs=plt.subplots(1,2,figsize=(10,5)); values=[]
                for kind in ['data','mc']:
                    h,n=self.occupancy.get((kind,angle),(np.zeros((60,60)),0));values.append(h/n if n else np.zeros_like(h))
                vmax=max(float(v.max()) for v in values) or 1
                for ax,kind,v in zip(axs,['data','mc'],values):
                    m=ax.pcolormesh(self.y,self.z,v.T,vmin=0,vmax=vmax,cmap='viridis');ax.set(title=kind,xlabel='Global y [cm]',ylabel='z [cm]',aspect='equal')
                    fig.colorbar(m,ax=ax,label='Fraction of track/group hits per bin')
                fig.suptitle(('Inclusive' if angle==-1 else f'Polar angle {a.check_angle_edges[angle]:g}–{a.check_angle_edges[angle+1]:g} degrees')+'; shared color scale');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        finally: pdf.close()


def run_checks(args,out,inputs,progress):
    validate(args)
    directory=out/'extended';directory.mkdir()
    fits=load_fits(out/'coordinate_summary.csv')
    headers={
        'clock_geometry.csv':['sample','file_id','io_group','crs_tick_us','rollover_ticks','gap_cm','run_e_field_native','slope_cm_per_tick','inferred_speed_cm_per_us','anode_intercept_cm','fit_rms_cm','full_gap_ticks','configured_velocity_metadata_json'],
        'timing_summary.csv':['sample','t0_type']+COUNT_FIELDS+['min_ticks','max_ticks','negative_fraction_finite','beyond_gap_fraction_finite'],
        'timing_histograms.csv':['sample','t0_type','low_ticks','high_ticks','hits','finite_hits','fraction'],
        'tail_examples.csv':['sample','file_id','source_event_row','t0_type','category','selected_hits','category_hits','min_ticks','max_ticks','ts_start','stored_t0_ts']}
    histories={}
    with ExitStack() as stack:
        tmp=stack.enter_context(tempfile.TemporaryDirectory(prefix='.checks-',dir=directory))
        db=sqlite3.connect(str(Path(tmp)/'t0.sqlite'));stack.callback(db.close)
        db.execute('PRAGMA cache_size=-8192');db.execute('PRAGMA temp_store=FILE')
        type_file=stack.enter_context((directory/'t0_metadata.jsonl').open('w'))
        writers={}
        for name,header in headers.items():
            w=csv.writer(stack.enter_context((directory/name).open('w',newline='')));w.writerow(header);writers[name]=w
        for kind,identity in inputs.items():
            with h5py.File(identity['path']) as f:
                writers['clock_geometry.csv'].writerows(clock_rows(f,kind,fits))
                for fid,src in f['sources'].items():
                    meta=native(dict(src['metadata/combined/t0'].attrs)) if 'metadata/combined/t0' in src else {}
                    type_file.write(json.dumps(dict(sample=kind,file_id=fid,metadata=meta),allow_nan=False)+'\n')
                histories[kind]=event_scan(f,kind,fits,args,db,writers,progress)
        with h5py.File(args.segments) as original:
            kinds={int(sid):s.attrs['sample_kind'] for sid,s in original['samples'].items()}
            samples=[(kind,kind,inputs[kind]['path']) for kind in kinds.values()]
            checks=SegmentChecks(args,fits,kinds)
            def consume(part,rows,memberships):
                checks.consume(part,rows,memberships)
                progress.report(f'Extended profiles: {sum(v for k,v in checks.audit.items() if k.endswith("_segments")):,} segments processed')
            rebuilt=Path(tmp)/'segments.hdf5'
            progress.report('Rebuilding and verifying fixed segment membership for extended profiles',True)
            build_segments(samples,rebuilt,json.loads(original.attrs['settings']),observer=consume)
            with h5py.File(rebuilt) as f: verify_tables(original,f)
        checks.export(directory,progress)
    edges=np.linspace(*args.timing_range_ticks,args.timing_bins+1)
    pdf=BatchedPDF(directory/'timing_by_t0.pdf',args.pdf_pages_per_file,progress)
    try:
        for typ in sorted(set().union(*(set(h[0]) for h in histories.values()))):
            fig,axs=plt.subplots(1,2,figsize=(12,4))
            for kind,(hist,stats) in histories.items():
                if typ not in hist: continue
                total=stats[typ]['finite_hits'];fraction=hist[typ]/total if total else hist[typ]
                for ax in axs: ax.stairs(fraction,edges,label=f'{kind}: {total:,} finite hits')
            axs[1].set_yscale('log')
            for ax in axs: ax.set(xlabel='Stored drift [CRS ticks]',ylabel='Fraction of all finite selected hits');ax.legend();ax.grid(alpha=.2)
            fig.suptitle(f'Stored t0 type {typ}; see CSV for under/overflow and metadata lookup');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    finally: pdf.close()
    return dict(segment_table_verified=True,audit=dict(checks.audit),t0_metadata_file='extended/t0_metadata.jsonl',
        definitions=dict(distance='median(anode_intercept - hit x), from source/IO x-versus-time fit; reconstructed, not independent of t0',
        velocity='abs(fitted slope)/source crs_ticks in cm/us; configured velocity attributes retained when available',
        tails='stored t_drift < 0 or > max_drift_distance / abs(source slope); no clipping or t0 substitution',
        normalization='Timing fractions: all finite selected hits per sample/type, including under/overflow. Occupancy: all filtered track/group hits that produce segments, per sample/angle.',
        profiles='Original segment memberships verified; inclusive plus joint polar-angle/global-y/z bins; descriptive means without errors or population reweighting',
        examples='First encountered tail events, capped per sample/type/category; not an unbiased sample',
        bins=dict(angle=args.check_angle_edges,y=args.check_y_edges,z=args.check_z_edges)))
