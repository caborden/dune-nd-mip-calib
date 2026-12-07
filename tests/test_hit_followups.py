import unittest
import numpy as np
from analysis.hit_diagnostics import build_parser
from analysis.hit_followups import Followups, ratio, geometry
from analysis.segments import SEGMENT_DTYPE

class FollowupTests(unittest.TestCase):
    def test_partition_timing_conditional_and_geometry(self):
        a=build_parser().parse_args(['--segments','unused','--output-dir','unused'])
        h=np.zeros(4,dtype=[(k,'f8') for k in ['x','y','z','Q','t_drift']]+[(k,'i8') for k in ['io_group','io_channel','chip_id','channel_id','ts_pps']])
        h['x']=[0,1,2,3]; h['y']=2; h['z']=3
        h['channel_id']=[0,0,1,1]; h['Q']=[2,3,5,7]
        h['ts_pps']=[40,0,0,80]
        row=np.zeros(1,dtype=SEGMENT_DTYPE);row['t_drift']=5;row['dq']=17;row['dx']=3;row['y']=2;row['z']=3
        acc=Followups([0,10],a);acc.consume(h,row,[np.arange(4)])
        c=acc.cells[(-1,-1,-1,-1)]; v=ratio(c['sums'],c['den'])[0]
        np.testing.assert_allclose(v,[4,2,2,17,17/4,3,17/2,2,8,9,9/17,2,2,.5,60,.5,.5,8/17,.5])
        self.assertEqual(c['conditional'][:,:,1].sum(),2)
        self.assertEqual(c['length'].sum(),1)
        self.assertAlmostEqual(geometry(h,0)[0],0)
        self.assertAlmostEqual(geometry(h,0)[2],3)

    def test_bins_exclude_outside_geometry(self):
        a=build_parser().parse_args(['--segments','unused','--output-dir','unused'])
        from analysis.hit_followups import validate,index
        self.assertEqual(index(90,[0,30,90]),1)
        self.assertIsNone(index(-1,[0,90]))
        a.angle_edges=[0,0]
        with self.assertRaises(ValueError): validate(a)

if __name__=='__main__': unittest.main()
