import json
import shutil

import h5py
import numpy as np
import pytest
from scipy.spatial.distance import cdist

import test_track_output_hdf5 as fixtures
from analysis.selection_pilot import freeze
from analysis.selection_validation import Study, check_baseline
from analysis.track_angles import angles
from merge_track_outputs import merge_outputs
from selection_presets import diameter, PRESETS


def test_diameter():
    points = np.random.default_rng(4).normal(size=(1100, 3))
    for dims in (3, 2, 1):
        points[:, dims:] = 0
        d = cdist(points, points)
        i, j = np.unravel_index(d.argmax(), d.shape)
        length, start, end = diameter(points)
        assert length == d.max()
        np.testing.assert_equal([start, end], points[[i,j]])


def vertical_fixture(source):
    fixture = fixtures.OutputTests()
    fixture.source = source
    hits = fixture.fixture()
    t = np.linspace(-.5, .5, 120)
    rng = np.random.default_rng(42)
    for i, phi in enumerate((89, 90)):
        chunk = hits[120*i:120*(i+1)]
        chunk['x'] = 14*t
        chunk['y'] = .372*np.rint(29.388*t/.372) + i*120
        z = 29.388*t/np.tan(np.radians(phi)) + rng.normal(0, .14, len(t))
        chunk['z'] = .372*np.rint(z/.372)
    hits['x'][240:] = np.nan
    with h5py.File(source, 'r+') as f:
        f['charge/calib_prompt_hits/data'][:] = hits


def test_paired(tmp_path):
    selector = fixtures.import_selector()
    source = tmp_path/'source.h5'
    vertical_fixture(source)
    for label in PRESETS:
        path = tmp_path/label
        selector.run(str(source), str(path), False, preset=label)
        with h5py.File(path) as f:
            rows = f['candidates/data'][:]
            tracks = f['tracks/data'][:]
            assert len(rows) == 2 and len(tracks) == rows[label].sum()
            if label == 'A':
                reference = rows
            np.testing.assert_equal(rows, reference)
            assert np.all(rows['D']) and not np.any(rows['B'])
            assert np.all(rows['flow_cm'] > 32)
            assert np.all(rows['legacy_cm'] < 29)
            if label == 'D':
                np.testing.assert_allclose(tracks['length_cm'], rows['flow_cm'])
                print(angles(rows['physical_axis'])['azimuth'],
                      rows[['legacy_cm','flow_cm','projected_cm','standardized_quality','mean_cm']])
    other = tmp_path/'other.h5'
    shutil.copyfile(source, other)
    selector.run(str(other), str(tmp_path/'otherD'), False, preset='D')
    with pytest.raises(ValueError, match='Incompatible selection'):
        merge_outputs([tmp_path/'A', tmp_path/'otherD'], tmp_path/'bad')
    merged = tmp_path/'merged'
    merge_outputs([tmp_path/'D', tmp_path/'otherD'], merged, chunk_rows=1)
    freeze(merged, tmp_path/'pilot')
    assert json.loads((tmp_path/'pilot/pilot.json').read_text())['files'] == 2
    with h5py.File(merged) as f:
        rows = f['candidates/data'][:]
        np.testing.assert_equal(rows['file_id'], [0,0,1,1])
        study = Study()
        for row in np.array_split(rows, 2):
            study.add(row)
        assert study.counts['D_29'] == 4 and study.counts['A_29'] == 0


def test_original_baseline(tmp_path):
    selector = fixtures.import_selector()
    fixture = fixtures.OutputTests()
    fixture.source = tmp_path/'flow.h5'
    fixture.fixture()
    path = tmp_path/'part'
    selector.run(str(fixture.source), str(path), False)
    merged = tmp_path/'merged'
    merge_outputs([path], merged)
    freeze(merged, tmp_path/'pilot')
    with h5py.File(merged) as f:
        check_baseline(f, tmp_path/'pilot/pilot.json')


def test_quality_only_and_strict_flow(tmp_path):
    selector = fixtures.import_selector()
    fixture = fixtures.OutputTests()
    fixture.source = tmp_path/'flow'
    fixture.fixture(noisy=True)
    selector.run(str(fixture.source), str(tmp_path/'C'), False, preset='C')
    with h5py.File(tmp_path/'C') as f:
        row = f['candidates/data'][0]
        assert not row['A'] and not row['B'] and row['C'] and row['D']
        assert len(f['tracks/data']) == 1
    selector.run(str(fixture.source), str(tmp_path/'D'), False, preset='D',
                 min_length_cm=row['flow_cm'])
    with h5py.File(tmp_path/'D') as f:
        assert not f['candidates/data'][0]['pass_flow']
        assert len(f['tracks/data']) == 0
