"""Exercise both MC inputs through all six regression products."""
import shutil
import unittest

import h5py

from analysis.io import read_json, write_json
from analysis.simulator_regression import compare
import test_track_output_hdf5 as fixtures


class ReplayTests(unittest.TestCase):
    def test_paired_campaign(self):
        fixture = fixtures.OutputTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        fixture.fixture()
        fixtures.import_selector().run(str(fixture.source), str(fixture.output), False)
        root = fixture.root
        skim = root/'skim.h5'
        with h5py.File(skim, 'w') as f:
            f.create_dataset('segments', shape=(8,))
            f.create_dataset('provenance/events', shape=(2,))
        write_json(root/'manifest.json', dict(scanned_events=4))
        for key in ('old', 'new', 'patched'):
            directory = root/key
            directory.mkdir()
            flow = directory/'flow.h5'
            tracks = directory/'tracks.h5'
            shutil.copy2(fixture.output, tracks)
            shutil.copy2(fixture.source, flow)
            larnd = directory/'larnd.h5'
            revision = {'old': 'a', 'new': 'b', 'patched': 'c'}[key] * 40
            with h5py.File(larnd, 'w') as f:
                f.attrs['GIT_COMMIT'] = revision
                f.create_dataset('packets', shape=(20 if key == 'patched' else 18,))
            write_json(directory/'campaign.json', dict(reference=str(root/'old'), sources=['original'],
                       variant='zero-bound' if key == 'patched' else key, larnd='sim', repos={'sim': dict(commit=revision)}))
            write_json(directory/'summary.json', dict(status='complete', new_flow_files=1,
                       total_tracks=2, output=str(tracks)))
            write_json(directory/'files.json', [dict(index=7, skim=str(skim), larnd=str(larnd), flow=str(flow))])
        output = root/'result'
        compare(root/'old', root/'new', output)
        result = read_json(output/'regression.json')
        self.assertEqual(result['yields']['new'], result['yields']['old'])
        self.assertEqual(result['yields']['new']['flow_prompt_hits'], 242)
        self.assertGreater(result['yields']['new']['analysis_segments'], 0)
        self.assertEqual(set(read_json(output/'mosaic/analysis.json')['counts']), {'old', 'new'})
        timing = read_json(output/'comparisons/timing/analysis/overlay/manifest.json')
        self.assertEqual([s['kind'] for s in timing['samples'].values()], ['mc', 'mc'])

        triple = root/'triple'
        compare(root/'old', root/'new', triple, patched=root/'patched')
        self.assertIn('larnd_packets,18,18,0,20,2,-2', (triple/'yields.csv').read_text())
        self.assertEqual(set(read_json(triple/'mosaic/analysis.json')['counts']), {'old', 'new', 'patched'})
        timing = read_json(triple/'comparisons/timing/analysis/overlay/manifest.json')
        self.assertEqual(len(timing['samples']), 3)
        self.assertEqual(len(read_json(triple/'inclusive/summary.json')['samples']), 3)
        rows = read_json(root/'patched/files.json')
        rows[0]['seed'] = 9
        write_json(root/'patched/files.json', rows)
        with self.assertRaisesRegex(ValueError, 'input/seed'):
            compare(root/'old', root/'new', root/'bad', patched=root/'patched')
