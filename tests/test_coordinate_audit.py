import argparse
import csv
import sqlite3
from unittest.mock import patch, MagicMock
import json
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np
from analysis.coordinate_audit import Group, Regression, compare_pixels, run, index_sources, segment_counts, Progress, BatchedPDF
from analysis.segments import SEGMENT_DTYPE
from analysis.io import file_identity

DTYPE=np.dtype([(k,'i8') for k in ['file_id','selected_track_id','io_group','io_channel','chip_id','channel_id']]+[(k,'f8') for k in ['x','y','z','t_drift']])

class AuditTests(unittest.TestCase):
    def test_fit_and_sampling_pixel_variation(self):
        h=np.zeros(20,dtype=DTYPE);h['x']=2+np.arange(20)*.1;h['t_drift']=np.arange(20)
        h['y']=3;h['z']=4;h['channel_id']=np.arange(20)%2
        g=Group(5,1);bounds=np.array([[0,10],[0,10],[0,10]])
        g.add(h[:7],bounds);g.add(h[7:],bounds)
        self.assertEqual(len(g.points),5)
        np.testing.assert_allclose(g.reg[0].result()[1:],[.1,2,0,1],atol=1e-7)
        self.assertEqual(g.pixels[(0,0,0,0)][0],10)
        shifted=h.copy();shifted['y']+=1
        m=Group(5,2);m.add(shifted,bounds)
        c=compare_pixels({('data',0,0):g,('mc',0,0):m},1e-5)
        self.assertEqual(c[0][4],'different_position');self.assertEqual(c[0][5],1)
        shifted['y'][0]+=1;m.add(shifted,bounds)
        self.assertEqual(compare_pixels({('data',0,0):g,('mc',0,0):m},1e-5)[0][4],'variable_mapping')

    def test_pooling_preserves_all_hit_statistics_and_sample(self):
        h=np.zeros(31,dtype=DTYPE); h['x']=np.arange(31)**2
        h['t_drift']=np.arange(31); h['y']=3; h['z']=4
        bounds=np.array([[0,10],[0,10],[0,10]])
        a=Group(5,1); b=Group(5,2); full=Group(5,3)
        a.add(h[:3],bounds); b.add(h[3:],bounds); full.add(h,bounds)
        priorities=np.r_[a.priority,b.priority]
        a.merge(b)
        self.assertEqual(a.n,31)
        np.testing.assert_array_equal(np.sort(a.priority),np.sort(priorities)[:5])
        np.testing.assert_allclose(a.reg[0].result(),full.reg[0].result(),atol=1e-9)
        np.testing.assert_array_equal(a.out,full.out)
        self.assertEqual(a.pixels[(0,0,0,0)][0],31)

    def test_noncontiguous_source_index(self):
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(':memory:') as db:
            with h5py.File(Path(tmp)/'hits.h5','w') as f:
                h=np.zeros(11,dtype=DTYPE); h['file_id']=[0,0,0,0,1,1,0,0,2,2,0]
                ds=f.create_dataset('hits',data=h)
                index_sources(ds,db,3,Progress(30))
                self.assertEqual(list(db.execute('SELECT * FROM runs ORDER BY start')),
                    [(0,0,4),(1,4,6),(0,6,8),(2,8,10),(0,10,11)])
                index_sources(ds,db,4,Progress(30))  # replace index between samples
                self.assertEqual(db.execute('SELECT SUM(stop-start) FROM runs').fetchone()[0],11)

    def test_segment_vectorization_boundaries_nan_and_chunk_merging(self):
        h=np.zeros(7,dtype=SEGMENT_DTYPE); h['group']=b'all'
        h['y']=[0,10,11,np.nan,3,4,3]; h['z']=[0,10,1,1,np.inf,3,-1]
        h['file_id']=[0,0,0,0,1,1,0]
        with sqlite3.connect(':memory:') as db:
            rows=list(segment_counts(h,{0:'data'},np.array([[0,10]]*3),db,2,Progress(30)))
        self.assertEqual(rows[0][0:6],['data',0,'all',5,1,2])
        self.assertEqual(rows[0][6],.5)
        self.assertEqual(rows[1][0:6],['data',1,'all',2,1,0])

    def test_pdf_batches_close_at_limit(self):
        with patch('analysis.coordinate_audit.PdfPages') as factory, tempfile.TemporaryDirectory() as tmp:
            pdf=BatchedPDF(Path(tmp)/'plots.pdf',2,Progress(30))
            handles=[MagicMock() for _ in range(3)]; factory.side_effect=handles
            for _ in range(5): pdf.savefig(object())
            pdf.close()
            self.assertEqual([h.savefig.call_count for h in handles],[2,2,1])
            self.assertEqual([h.close.call_count for h in handles],[1,1,1])
            self.assertEqual([c.args[0].name for c in factory.call_args_list],['plots.pdf','plots_002.pdf','plots_003.pdf'])

    def test_complete_outputs_and_range_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);segpath=root/'segments.hdf5'
            with h5py.File(segpath,'w') as seg:
                seg.attrs['status']='complete'
                records=np.zeros(2,dtype=SEGMENT_DTYPE)
                records['sample_id']=[0,1];records['y']=[2,35];records['z']=4
                seg.create_dataset('segments/data',data=records)
                for sid,kind in enumerate(['data','mc']):
                    path=root/(kind+'.hdf5')
                    with h5py.File(path,'w') as f:
                        f.attrs.update(status='complete',schema_version='2.0')
                        h=np.zeros(8,dtype=DTYPE);h['io_group']=1
                        h['x']=np.arange(8)*.1;h['t_drift']=np.arange(8)
                        h['y']=2+sid;h['z']=4;h['selected_track_id'][-1]=-1
                        h['file_id']=np.arange(8)%2
                        f.require_group('sources/1')
                        f.create_dataset('events/hits',data=h)
                        meta=f.require_group('sources/0/metadata/geometry_info');meta.attrs['lar_detector_bounds']=[[0,0,0],[46.788,29.388,47.616]]
                    sample=seg.create_group('samples/'+str(sid));ident=file_identity(path)
                    sample.attrs.update(sample_kind=kind,input_file=str(path),input_size_bytes=ident['size'],input_mtime_ns=ident['mtime_ns'])
            args=argparse.Namespace(segments=str(segpath),output_dir=str(root/'out'),data_selection=None,mc_selection=None,x_range=[0,46.788],y_range=[0,29.388],z_range=[0,47.616],plot_sample=5,chunk_rows=3,seed=1,pixel_tolerance_cm=1e-5)
            run(args)
            out=root/'out';report=json.loads((out/'manifest.json').read_text())
            self.assertEqual(report['status'],'complete')
            self.assertEqual(report['pixel_comparison_counts']['different_position'],1)
            with (out/'group_summary.csv').open() as f:
                self.assertEqual(int(next(csv.DictReader(f))['selected_hits']),4)
            self.assertEqual(report['max_active_source_groups'],1)
            self.assertEqual(report['source_count'],4)
            self.assertEqual(len((out/'source_metadata.jsonl').read_text().splitlines()),4)
            self.assertFalse(list(out.glob('.audit-index-*')))
            rows=np.genfromtxt(out/'segment_range_check.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            self.assertEqual(rows['outside_yz'].tolist(),[0,1])
            self.assertEqual(len(list(out.glob('*.pdf'))),2)
            self.assertFalse(list(out.glob('*.png'))+list(out.glob('*.npz')))
            with self.assertRaises(FileExistsError):run(args)
            with (out/'coordinate_summary.csv').open() as f:
                xrows=[r for r in csv.DictReader(f) if r['axis']=='x']
            self.assertEqual([int(r['selected_hits']) for r in xrows],[4,3,4,3])
            for row in xrows:
                self.assertAlmostEqual(float(row['slope_cm_per_tick']),.1)
            args.output_dir=str(root/'optional'); args.per_source_plots=True; args.pdf_pages_per_file=1
            run(args)
            self.assertEqual(len(list((root/'optional/per_source').glob('*.pdf'))),8)
            self.assertEqual(len(list((root/'optional').glob('*.pdf'))),4)


if __name__=='__main__':unittest.main()
