import argparse
import csv
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from analysis.coordinate_audit import Group, Progress, physical_position_comparison
from analysis.coordinate_timing_checks import add_arguments, event_scan, clock_rows, SegmentChecks, COUNT_FIELDS
from analysis.segments import SEGMENT_DTYPE

HIT=np.dtype([(k,'i8') for k in ['file_id','source_event_row','selected_track_id','io_group','io_channel','chip_id','channel_id']]+[(k,'f8') for k in ['x','y','z','t_drift','Q']])
EVENT=np.dtype([(k,'i8') for k in ['file_id','source_event_row','hit_start','hit_stop']]+[('ts_start','f8')])
T0=np.dtype([('file_id','i8'),('source_event_row','i8'),('type','u1'),('ts','f8')])


def settings():
    p=argparse.ArgumentParser();add_arguments(p);a=p.parse_args([])
    a.chunk_rows=2;a.pdf_pages_per_file=2;a.check_min_segments=1
    return a


class ExtendedChecksTests(unittest.TestCase):
    def test_event_identity_join_and_exact_tails(self):
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(':memory:') as db:
            with h5py.File(Path(tmp)/'test.h5','w') as f:
                h=np.zeros(6,dtype=HIT);h['io_group']=1;h['source_event_row']=[20]*3+[10]*3
                h['t_drift']=[-1,10,np.nan,0,11,99];h['selected_track_id'][-1]=-1
                f.create_dataset('events/hits',data=h)
                f.create_dataset('events/data',data=np.array([(0,20,0,3,100),(0,10,3,6,200)],dtype=EVENT))
                # Deliberately not in event order.
                f.create_dataset('events/t0',data=np.array([(0,10,1,200),(0,20,0,100)],dtype=T0))
                f.require_group('sources/0/metadata/run_info').attrs.update(crs_ticks=.1,rollover_ticks=10000)
                f.require_group('sources/0/metadata/geometry_info').attrs['max_drift_distance']=1
                buffers={name:io.StringIO() for name in ['tail_examples.csv','timing_summary.csv','timing_histograms.csv']}
                writers={k:csv.writer(v) for k,v in buffers.items()}
                fits={('data',0,1):(-.1,5,0)}
                rows=list(clock_rows(f,'data',fits));self.assertEqual(rows[0][8],1.)
                hist,stats=event_scan(f,'data',fits,settings(),db,writers,Progress(30))
                self.assertEqual(stats[0]['negative_hits'],1);self.assertEqual(stats[0]['nonfinite'],1)
                self.assertEqual(stats[0]['beyond_gap_hits'],0)  # gap boundary included
                self.assertEqual(stats[1]['beyond_gap_hits'],1);self.assertEqual(stats[1]['selected_hits'],2)
                self.assertEqual(sum(h.sum() for h in hist.values()),4)
                examples=list(csv.reader(io.StringIO(buffers['tail_examples.csv'].getvalue())))
                self.assertEqual([(r[2],r[3],r[4]) for r in examples],[('20','0','negative'),('10','1','beyond_gap')])

    def test_distance_and_inclusive_position_acceptance(self):
        a=settings();a.profile_time_range=[0,10];a.profile_distance_range=[0,10];a.profile_bins=2
        checks=SegmentChecks(a,{('data',0,1):(-.1,5,0)},{0:'data'})
        h=np.zeros(4,dtype=HIT);h['io_group']=1;h['x']=[5,4,3,2];h['y']=130;h['z']=20;h['Q']=2
        h['channel_id']=[0,0,1,1]
        r=np.zeros(1,dtype=SEGMENT_DTYPE);r['y']=500;r['z']=20;r['t_drift']=8;r['dx']=3;r['dq']=8;r['nhits']=4
        checks.consume(h,r,[np.arange(4)])
        np.testing.assert_array_equal(checks.cells[('data','time',-1,-1,-1)][1],[1,4,2,2,8,2])
        np.testing.assert_array_equal(checks.cells[('data','distance',-1,-1,-1)][0],[1,4,2,2,8,2])
        self.assertEqual(len(checks.cells),2)
        self.assertEqual(checks.audit['data_segments_outside_geometry_bins'],1)
        self.assertEqual(checks.occupancy[('data',-1)][1],4)

    def test_physical_matching_permutation_ambiguity_and_missing(self):
        def group(entries):
            g=Group(2,1)
            for channel,y in entries:
                xy=np.array([y,1.]);g.pixels[(1,1,1,channel)]=[1,xy.copy(),xy.copy(),xy.copy()]
            return g
        pooled={('data','pooled',1):group([(0,1),(1,2),(2,3)]),
                ('mc','pooled',1):group([(4,1),(5,2),(6,2)])}
        with tempfile.TemporaryDirectory() as tmp:
            physical_position_comparison(pooled,Path(tmp),1e-5)
            with (Path(tmp)/'pixel_position_comparison.csv').open() as f: rows=list(csv.DictReader(f))
        self.assertEqual([r['status'] for r in rows if r['sample']=='data'],['different_address','ambiguous_position','no_stable_position_match'])

if __name__=='__main__':unittest.main()
