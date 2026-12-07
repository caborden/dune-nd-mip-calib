"""Membership, electronics identity, timing arithmetic, and end-to-end export."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from analysis.config import make_settings
from analysis.hit_diagnostics import Accumulator, consecutive_pairs, build_parser, run
from analysis.segments import build_segments, SEGMENT_DTYPE
from pixel_dqdx.segments import segment_track_hits

DTYPE = np.dtype([(k, 'i8') for k in ['file_id', 'source_event_row', 'selected_track_id',
                                      'io_group', 'io_channel', 'chip_id', 'channel_id']]
                 + [(k, 'f8') for k in ['x', 'y', 'z', 'Q', 't_drift']] + [('ts_pps', 'u8')])


def accumulator():
    return Accumulator(np.array([0., 10., 20.]), np.array([0., 5., 10.]),
                       np.array([0., 5., 10.]), np.array([0., 20., 40.]),
                       np.arange(12)-.5, 'ts_pps')


class DiagnosticsTests(unittest.TestCase):
    def test_histogram_edges_overflow_and_uncut_profile(self):
        hits = np.zeros(2, dtype=DTYPE)
        hits['Q'] = 100
        hits['t_drift'] = 20  # inclusive final drift edge
        hits['ts_pps'] = [0, 10]  # inclusive final delta edge
        rows = np.zeros(1, dtype=SEGMENT_DTYPE)
        rows['t_drift'], rows['dq'] = 20, 200
        acc = accumulator()
        acc.consume(hits, rows, [np.arange(2)])
        self.assertEqual(acc.hist['delta'][1, -1], 1)
        self.assertEqual(acc.audit['q2_outside_plot_range'], 1)
        self.assertEqual(acc.audit['hits_charge_outside_plot_range'], 1)
        self.assertEqual(acc.summary(0, 0)[1][1, 4], 200)
        self.assertTrue(np.isnan(acc.summary(0, 0)[2]).all())

    def test_membership_preserves_original_and_inclusive_boundaries(self):
        xyz = np.column_stack([np.arange(7), np.zeros((7, 2))])
        q, t = np.arange(7)+1., np.arange(7)*1.
        base = segment_track_hits(xyz, q, t)
        extended = segment_track_hits(xyz, q, t, return_hit_indices=True)
        for name, values in base.items():
            np.testing.assert_array_equal(values, extended[name])
        for i, members in enumerate(extended['hit_indices']):
            self.assertEqual(len(members), base['nhits'][i])
            self.assertEqual(q[members].sum(), base['dq'][i])
        self.assertEqual(len(set(extended['hit_indices'][0]) & set(extended['hit_indices'][1])), 1)

    def test_pairs_exact_arithmetic_three_hits_and_full_address(self):
        hits = np.zeros(5, dtype=DTYPE)
        hits['ts_pps'] = 2**60 + np.array([9, 1, 4, 7, 7], dtype='u8')
        hits['channel_id'] = [0, 0, 0, 1, 1]
        hits['Q'] = [9, 1, 4, 2, 3]
        pairs = list(consecutive_pairs(hits, 'ts_pps'))
        self.assertEqual([p[0] for p in pairs], [3, 5, 0])
        self.assertEqual([p[1:3] for p in pairs], [(1, 4), (4, 9), (2, 3)])
        hits['chip_id'][-1] = 1
        self.assertEqual(len(list(consecutive_pairs(hits, 'ts_pps'))), 2)
        other = np.zeros(3, dtype=[(k, 'f8' if k == 'ts_pps' else DTYPE[k]) for k in DTYPE.names])
        other['ts_pps'] = [1, np.nan, 3]
        self.assertEqual(list(consecutive_pairs(other, 'ts_pps')), [None])

    def test_segment_ratios_scope_empty_bins_and_pair_deduplication(self):
        hits = np.zeros(4, dtype=DTYPE)
        hits['channel_id'] = [0, 0, 1, 1]
        hits['Q'] = [1, 2, 3, 4]
        hits['ts_pps'] = [0, 3, 0, 8]
        hits['t_drift'] = 5
        rows = np.zeros(2, dtype=SEGMENT_DTYPE)
        rows['t_drift'] = 5
        rows['dq'] = [6, 10]
        acc = accumulator()
        acc.consume(hits, rows, [np.array([0, 1, 2]), np.arange(4)])
        # Same track number in a different event is an independent bootstrap unit.
        rows['source_event_row'] = 1
        acc.consume(hits, rows, [np.array([0, 1, 2]), np.arange(4)])
        sums, means, errors, tracks = acc.summary(100, 123)
        np.testing.assert_allclose(means[0], [3.5, 2, 1.5, .75, 8, 2.25])
        self.assertTrue(np.isnan(means[1]).all())
        np.testing.assert_array_equal(tracks, [2, 0])
        np.testing.assert_allclose(errors[0], 0)
        self.assertEqual(acc.hist['delta'].sum(), 4)  # not six from overlap
        self.assertEqual(acc.hist['hits_charge'].sum(), 4)
        np.testing.assert_array_equal(acc.summary(100, 123)[2], errors)
        hits['chip_id'][0] = -1
        with self.assertRaisesRegex(ValueError, 'address'):
            acc.consume(hits, rows, [np.arange(4)])

    def test_end_to_end_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = root/'selection.hdf5'
            hits = np.zeros(14, dtype=DTYPE)
            hits['x'] = np.tile(np.arange(7), 2)
            hits['Q'] = 2
            hits['t_drift'] = 5
            hits['io_group'] = 1
            hits['channel_id'] = np.tile([0, 0, 1, 1, 2, 2, 3], 2)
            hits['ts_pps'] = np.tile(np.arange(7)*3, 2)
            hits['source_event_row'][7:] = 1
            events = np.zeros(2, dtype=[(k, 'i8') for k in ['file_id', 'source_event_row', 'hit_start', 'hit_stop']])
            events['source_event_row'] = [0, 1]
            events['hit_start'], events['hit_stop'] = [0, 7], [7, 14]
            with h5py.File(selection, 'w') as f:
                f.attrs.update(status='complete', schema_version='2.0')
                f.create_dataset('events/data', data=events)
                f.create_dataset('events/hits', data=hits)
                f.require_group('sources/0/metadata/run_info').attrs['crs_ticks'] = .1
            segments = root/'segments.hdf5'
            build_segments([('data', 'Data', selection), ('mc', 'MC', selection)], segments,
                           make_settings(face_cuts='none'))
            args = argparse.Namespace(segments=str(segments), output_dir=str(root/'output'),
                data_selection=None, mc_selection=None, drift_bins=1, drift_range_ticks=[0., 10.],
                time_field='ts_pps', max_delta_ticks=10., hist_bins=5, hit_charge_range=[0., 10.],
                segment_charge_range=[0., 40.], max_hits=10, bootstrap_samples=20, bootstrap_seed=123,
                write_png=True, write_csv=True, write_npz=True, plot_2d=True)
            run(args)
            manifest = json.loads((root/'output/manifest.json').read_text())
            self.assertEqual(manifest['status'], 'complete')
            self.assertTrue(manifest['segment_table_verified'])
            self.assertEqual(len(list((root/'output').glob('*.png'))), 11)
            self.assertEqual(len(list((root/'output').glob('*.pdf'))), 11)
            data = np.load(root/'output/data.npz')
            np.testing.assert_allclose(data['mean'][0, :3], [4, 2.5, 1.5])
            self.assertEqual(data['delta'].sum(), 6)
            self.assertEqual(data['n_tracks'][0], 2)
            with self.assertRaises(FileExistsError):
                run(args)
            defaults = build_parser().parse_args(['--segments', str(segments),
                '--output-dir', str(root/'defaults'), '--drift-bins', '1',
                '--bootstrap-samples', '0'])
            self.assertTrue(defaults.write_csv)
            self.assertFalse(defaults.write_png or defaults.write_npz or defaults.plot_2d)
            defaults.followup_plots = True
            defaults.min_cell_segments = 1
            run(defaults)
            self.assertEqual(len(list((root/'defaults/followups').glob('*.pdf'))), 4)
            profile = np.genfromtxt(root/'defaults/followups/profiles.csv', delimiter=',', names=True, dtype=None, encoding='utf8')
            self.assertIn('later_charge_fraction', profile['metric'])
            self.assertEqual(len(list((root/'defaults').glob('*.pdf'))), 9)
            self.assertEqual(len(list((root/'defaults').glob('*.csv'))), 12)
            self.assertFalse(list((root/'defaults').glob('*.png')))
            self.assertFalse(list((root/'defaults').glob('*.npz')))
            self.assertFalse(list((root/'defaults').glob('*_drift_00.pdf')))
            with h5py.File(segments, 'r+') as f:
                row = f['segments/data'][0]
                row['nhits'] += 1
                f['segments/data'][0] = row
            args.output_dir = str(root/'bad')
            with self.assertRaisesRegex(ValueError, 'differ in nhits'):
                run(args)
            self.assertEqual(json.loads((root/'bad/manifest.json').read_text())['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
