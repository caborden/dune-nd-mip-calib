import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from analysis import angular_reweight as ar
from analysis.config import make_settings
from analysis.segments import build_segments
from analysis import ext_trig_profiles as baseline
from test_t0_comparison import fixture


class AngularMatch(unittest.TestCase):
    def test_support_and_segment_weighting(self):
        def sample(cells):
            sums = np.ones((len(cells),1,6))
            sums[:,0,1] = np.arange(len(cells))+1
            return dict(cells=np.array(cells),sums=sums)
        pair = [sample([0,0,0,1,2,-1]),sample([0,0,1,1,2,3])]
        pair[1]['sums'][0] *= 3
        _,_,masks = ar.weights(pair,4,2)
        means, curves, ratio = ar.estimate(pair,masks,4,[np.ones(6)]*2)
        np.testing.assert_allclose(ratio,[1.5,.5,0,0])
        np.testing.assert_allclose(curves[2],[1.5,1.5,.5,.5,0,0])
        self.assertAlmostEqual(means[2,0,0],(4.5+3+1.5+2)/7)
        self.assertAlmostEqual(means[1,0,0],23/8)
        _,curves,_ = ar.estimate(pair,masks,4,[np.arange(1.,7),np.arange(6.,0,-1)])
        self.assertAlmostEqual(curves[2][:2].sum()/curves[2].sum(),.6)

    def test_triggered_replay_matches_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            sources = []
            for kind in ar.SAMPLES:
                path = root/(kind+'.hdf5')
                with h5py.File(path,'r+') as f:
                    old = f['events/data'][:]
                    events = np.zeros(2,dtype=old.dtype.descr+[('n_ext_trigs','i4')])
                    for field in old.dtype.names:
                        events[field] = old[field]
                    events['n_ext_trigs'] = [1,0]
                    del f['events/data']
                    f.create_dataset('events/data',data=events)
                    ext = f['events/ext_trigs'][:1]
                    ext['ts'] = 102
                    del f['events/ext_trigs']
                    f.create_dataset('events/ext_trigs',data=ext)
                    lookup = np.array([(0,1)],dtype=[('NONE','u1'),('EXT_TRIG','u1')])
                    f.require_group('sources/0/metadata/combined/t0').attrs['type_lookup']=lookup
                    f.create_dataset('events/t0',data=np.array([(0,0,1,100),(0,1,0,200)],
                        dtype=[('file_id','i8'),('source_event_row','i8'),('type','u1'),('ts','f8')]))
                    hits = f['events/hits'][:]
                    hits['t_drift'][:14] = hits['ts_pps'][:14]-100
                    f['events/hits'][:] = hits
                    tracks = np.array([(0,0,0,[1,1,1]),(0,0,1,[1,1,1]),(0,1,0,[0,1,1])],
                        dtype=[(k,'i8') for k in ar.IDS]+[('pca_dir_physical','f8',(3,))])
                    f.create_dataset('tracks/data',data=tracks)
                sources.append((kind,kind,path))
            seg = root/'paired.h5'
            build_segments(sources,seg,make_settings(face_cuts='none'))
            common = ['--segments',str(seg),'--bootstrap-samples','20']
            baseline.run(baseline.parser().parse_args(common+['--output-dir',str(root/'base')]))
            out = root/'angles'
            ar.run(ar.parser().parse_args(common+['--output-dir',str(out),'--min-mc-tracks','1']))
            report = json.loads((out/'manifest.json').read_text())
            self.assertEqual(report['effective_mc_tracks'],2)
            self.assertEqual(len(list(out.glob('*.pdf'))),6)
            def read(folder,name):
                return np.genfromtxt(folder/(name+'.csv'),delimiter=',',names=True)
            for kind in ['mc','data','weighted_mc']:
                a = read(out,kind+'_profiles')
                b = read(root/'base',('mc' if kind=='weighted_mc' else kind)+'_profiles')
                for metric in ar.METRICS:
                    np.testing.assert_allclose(a[metric],b[metric],equal_nan=True)
            mosaic = read(out,'dqdx_mosaic')
            np.testing.assert_allclose(mosaic['mc_pct'],mosaic['weighted_mc_pct'],equal_nan=True)
            self.assertAlmostEqual(np.nansum(mosaic['mc_pct']),100)
