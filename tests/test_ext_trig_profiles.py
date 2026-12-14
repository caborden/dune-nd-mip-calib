"""Both samples must use the event-associated, rollover-aware EXT_TRIG reference."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from analysis.config import make_settings
from analysis.ext_trig_profiles import TriggerProfiles, parser, run
from analysis.segments import build_segments
from test_t0_comparison import fixture


class TriggerProfilesTest(unittest.TestCase):
    def test_multi_pixel_weighting_and_sparse_bootstrap(self):
        profile = TriggerProfiles(np.array([0, 1, 2, 3]))
        for track, counts, t in [(1, [2, 2, 1], .5), (2, [5], .5), (3, [1], .5),
                                 (1, [1], 1.5), (2, [1, 1], 1.5),
                                 (1, [2], 2.5), (2, [1], 2.5)]:
            row = dict(file_id=0, source_event_row=0, track_id=track, nhits=sum(counts), dq=10)
            profile.add([row], [np.array(counts)], [t])
        _, _, means, errors = profile.summarize(100, 123)
        np.testing.assert_allclose(means[:, 5], [1, 0, .5])
        np.testing.assert_allclose(means[:, 6], [3, np.nan, 2])
        self.assertAlmostEqual(means[0, 2], means[0, 5]*(means[0, 6]-1))
        self.assertTrue(np.isfinite(errors[:, :6]).all())
        self.assertGreater(errors[0, 6], 0)
        self.assertTrue(np.isnan(errors[1:, 6]).all())

    def test_triggered_members_on_wrapped_clock(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            samples = []
            for kind in ['data', 'mc']:
                path = root/(kind+'.hdf5')
                with h5py.File(path, 'r+') as f:
                    events = f['events/data'][:]
                    del f['events/data']
                    ev = np.zeros(2, dtype=events.dtype.descr + [('n_ext_trigs', 'i4')])
                    for name in events.dtype.names:
                        ev[name] = events[name]
                    ev['ts_start'] = [1, 200]
                    ev['n_ext_trigs'] = [2, 1]
                    f.create_dataset('events/data', data=ev)
                    # Event 1 has an external record but a different assigned t0 type.
                    lookup = np.array([(0, 7, 8)], dtype=[('NONE','u1'),('EXT_TRIG','u1'),('LIGHT_MATCHED','u1')])
                    f.require_group('sources/0/metadata/combined/t0').attrs['type_lookup'] = lookup
                    f.create_dataset('events/t0', data=np.array([(0,1,8,201),(0,0,7,9997)],
                        dtype=[('file_id','i8'),('source_event_row','i8'),('type','u1'),('ts','f8')]))
                    dtype = f['events/ext_trigs'].dtype
                    del f['events/ext_trigs']
                    f.create_dataset('events/ext_trigs',data=np.array([(0,1,201),(0,0,2),(0,0,9999)],dtype=dtype))
                    h = f['events/hits'][:]
                    h['ts_pps'][:14] -= 100
                    h['t_drift'][:14] = h['ts_pps'][:14]+3
                    f['events/hits'][:] = h
                samples.append((kind,kind,path))
            seg = root/'baseline.hdf5'
            build_segments(samples, seg, make_settings(face_cuts='none'))
            args = parser().parse_args(['--segments',str(seg),'--output-dir',str(root/'out'),
                                        '--profile-range-ticks','11','14','--bins','3','--bootstrap-samples','20'])
            run(args)
            out = root/'out'
            manifest = json.loads((out/'manifest.json').read_text())
            self.assertTrue(manifest['segment_table_verified'])
            self.assertEqual(len(list(out.glob('*.pdf'))), 7)
            for name in ['multi_hit_pixels', 'hits_per_multi_hit_pixel']:
                self.assertTrue((out/(name+'.pdf')).is_file())
            with (out/'event_timing.csv').open() as f:
                timing = list(csv.DictReader(f))
            self.assertEqual([float(r['earliest_minus_start_ticks']) for r in timing], [-2,-2])
            for counts in manifest['samples'].values():
                self.assertEqual(counts['events_EXT_TRIG'], 1)
                self.assertEqual(counts['tracks_with_segments'], 2)
                self.assertEqual(counts['segments'], counts['included_segments']+counts['below_range']+counts['above_range'])
            self.assertEqual((out/'data_profiles.csv').read_bytes(), (out/'mc_profiles.csv').read_bytes())
