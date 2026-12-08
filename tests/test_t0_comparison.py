"""Clock references, fixed-segment rebinning, and crossing populations."""
import json
import csv
from collections import Counter
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from matplotlib.axes import Axes
from analysis.t0_plots import regenerate, reference_label

import h5py
import numpy as np

from analysis.config import make_settings
from analysis.segments import build_segments
from analysis.t0_comparison import delta, crossing, run, build_parser, scan_selection, REFERENCES

HIT_DTYPE = np.dtype([(k, 'i8') for k in ['file_id', 'source_event_row', 'selected_track_id',
    'io_group', 'io_channel', 'chip_id', 'channel_id']] +
    [(k, 'f8') for k in ['x', 'y', 'z', 'Q', 't_drift']] + [('ts_pps', 'u8')])


def fixture(root):
    samples = []
    for kind in ['data', 'mc']:
        p = root/(kind+'.hdf5')
        with h5py.File(p, 'w') as f:
            f.attrs.update(status='complete', schema_version='2.0')
            # First event has one full-gap track and one short track. Second
            # full-gap track has the same track ID but a distinct event identity.
            h = np.zeros(21, dtype=HIT_DTYPE)
            h['x'] = np.tile(np.arange(7), 3)
            h['x'][7:14] *= .5
            h['selected_track_id'][7:14] = 1
            h['source_event_row'][14:] = 1
            h['io_group'] = 1
            h['channel_id'] = np.tile([0, 0, 1, 1, 2, 2, 3], 3)
            h['Q'] = 2
            # Earlier hit is at larger x, consistent with a negative drift axis.
            times = np.tile(12-np.arange(7), 3)
            h['ts_pps'] = times+100
            h['ts_pps'][14:] += 100
            h['t_drift'] = times if kind == 'data' else times+20
            f.create_dataset('events/hits', data=h)
            ev = np.zeros(2, dtype=[(k, 'i8') for k in ['file_id', 'source_event_row', 'hit_start', 'hit_stop', 'ts_start']])
            ev['source_event_row'] = [0, 1]
            ev['hit_start'], ev['hit_stop'], ev['ts_start'] = [0, 14], [14, 21], [100, 200]
            f.create_dataset('events/data', data=ev)
            # Data has external timing only for the first event, MC for both.
            ext = np.zeros(1 if kind == 'data' else 2, dtype=[(k, 'i8') for k in ['file_id','source_event_row','ts']])
            ext['ts'][0] = 98
            if len(ext)>1: ext['source_event_row'][1], ext['ts'][1] = 1, 198
            f.create_dataset('events/ext_trigs', data=ext)
            f.require_group('sources/0/metadata/run_info').attrs.update(crs_ticks=.1, rollover_ticks=10000)
            f.require_group('sources/0/metadata/geometry_info').attrs.update(max_drift_distance=6., drift_direction='x')
        samples.append((kind, kind, p))
    seg = root/'segments.hdf5'
    build_segments(samples, seg, make_settings(face_cuts='none'))
    return seg


class TimingTests(unittest.TestCase):
    def test_rollover_and_integer_precision(self):
        np.testing.assert_array_equal(delta(np.array([2**60+3,2**60+8],dtype='u8'),2**60,100),[3,8])
        np.testing.assert_array_equal(delta(np.array([98,2]),99,100),[-1,3])
        with self.assertRaises(ValueError): delta([1, np.nan], 0, 100)

    def test_span_tolerance_and_translation(self):
        self.assertTrue(crossing(46,47,1))
        self.assertTrue(crossing(48,47,1))
        self.assertTrue(crossing(60,47,1))  # requested lower-bound flag
        self.assertFalse(crossing(60,47,1,max_overspan=1))
        self.assertFalse(crossing(45.9,47,1))
        xyz = np.array([0., 20., 47.])
        self.assertEqual(crossing(np.ptp(xyz),47,1),crossing(np.ptp(xyz+200),47,1))

    def test_first_charge_includes_track_rejected_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            with h5py.File(root/'mc.hdf5','r+') as f:
                row=f['events/hits'][7]
                row['selected_track_id']=-1;row['ts_pps']=101
                f['events/hits'][7]=row
            args=build_parser().parse_args(['--segments','unused','--output-dir','unused'])
            edges=np.linspace(-100,100,21)
            hist={p:{n:np.zeros(20,dtype=int) for n in REFERENCES} for p in ['all','common']}
            offsets={n:[] for n in ['anode_minus_start','external_minus_start','anode_minus_external']}
            audit=Counter()
            origins,clocks=scan_selection(root/'mc.hdf5','mc',args,hist,audit,
                csv.writer(StringIO()),csv.writer(StringIO()),offsets,edges)
            self.assertEqual(origins[(0,0)]['first_charge_offset'],1)
            self.assertEqual(offsets['anode_minus_start'][0],6)
            self.assertEqual(clocks[0]['gap_cm'],6)

    def test_end_to_end_profiles_crossings_and_common_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);seg=fixture(root)
            args=build_parser().parse_args(['--segments', str(seg), '--output-dir', str(root/'out'),
                '--profile-range-ticks','0','40','--bins','4','--timing-range-ticks','-10','40',
                '--timing-bins','50','--bootstrap-samples','20','--mc-time-origin','ts-start'])
            run(args)
            out=root/'out';m=json.loads((out/'manifest.json').read_text())
            self.assertEqual(m['status'],'complete')
            self.assertTrue(m['segment_table_verified'])
            self.assertEqual(m['samples']['data']['crossing_track_groups'],2)
            self.assertEqual(m['samples']['data']['crossing_groups_with_external_trigger'],1)
            self.assertEqual(m['samples']['mc']['crossing_groups_with_external_trigger'],2)
            self.assertEqual(m['samples']['data']['histograms']['all']['start']['hits'],14)
            self.assertEqual(m['samples']['data']['histograms']['common']['start']['hits'],7)
            self.assertEqual(m['samples']['data']['histograms']['common']['external']['hits'],7)
            def profile(name):return np.genfromtxt(out/(name+'_profiles.csv'),delimiter=',',names=True)
            new,old=profile('mc'),profile('mc_stored')
            self.assertEqual(new['segments'].sum(),old['segments'].sum())
            np.testing.assert_allclose(new['segments'][:2],old['segments'][2:])
            np.testing.assert_allclose(new['segment_charge'][:2],old['segment_charge'][2:])
            np.testing.assert_array_equal(profile('data')['segments'],profile('data_stored')['segments'])
            flags=np.genfromtxt(out/'crossing_flags.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            self.assertEqual(np.count_nonzero(flags['crossing']),4)
            self.assertTrue(np.all(flags['anode_minus_start_ticks']==6))
            self.assertEqual(len(list(out.glob('*.pdf'))),15)
            self.assertFalse(list(out.glob('*.png'))+list(out.glob('*.npz')))
            with self.assertRaises(FileExistsError):run(args)
            # CSV-only redraw must not open any event/segment HDF5 file. Preserve
            # eligible-hit denominators even when some hits are outside the axes.
            m['samples']['data']['histograms']['all']['start']['hits']=24
            m['samples']['data']['histograms']['all']['start']['above_range']=10
            (out/'manifest.json').write_text(json.dumps(m))
            before={p.name:p.read_bytes() for p in out.glob('*.csv')}
            captured=[]
            original=Axes.stairs
            def stairs(ax, values, *pos, **kw):
                captured.append((kw.get('label',''),np.asarray(values)))
                return original(ax,values,*pos,**kw)
            with patch('h5py.File',side_effect=AssertionError('CSV regeneration opened HDF5')), patch.object(Axes,'stairs',stairs):
                regenerate(out,root/'redrawn')
            self.assertEqual(len(list((root/'redrawn').glob('*.pdf'))),15)
            self.assertEqual(json.loads((root/'redrawn/plot_manifest.json').read_text())['status'],'complete')
            target=[v for label,v in captured if label==reference_label('data','start')+'; 24 hits']
            self.assertEqual(len(target),2)
            for values in target:self.assertAlmostEqual(values.sum(),14/24)
            self.assertEqual(before,{p.name:p.read_bytes() for p in out.glob('*.csv')})
            with self.assertRaises(FileExistsError):regenerate(out,root/'redrawn')
            m['status']='failed'; (out/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,'complete analysis manifest'):regenerate(out,root/'incomplete')

            # Tamper with original segment values: refuse to silently change the
            # scientific population while rebuilding memberships.
            with h5py.File(seg,'r+') as f:
                row=f['segments/data'][0];row['nhits']+=1;f['segments/data'][0]=row
            args.output_dir=str(root/'bad')
            with self.assertRaisesRegex(ValueError,'differ in nhits'):run(args)
            self.assertEqual(json.loads((root/'bad/manifest.json').read_text())['status'],'failed')

if __name__=='__main__':unittest.main()
