import csv
import json
import h5py
import numpy as np
import pytest

import test_track_output_hdf5 as fixtures
from analysis import selection_residuals as residuals
from selection_presets import CANDIDATE


def selection(tmp_path, name, missing):
    fixture = fixtures.OutputTests()
    fixture.source = tmp_path/(name+'.flow')
    hits = fixture.fixture()
    # A diagonal A track supplies both y anchors. The other cluster is vertical.
    hits['y'][:120] = 119.226 + .372*np.rint(np.linspace(0,79,120))
    hits['x'][120:240] = 200
    hits['y'][120:240] = 119.226 + .372*np.rint(np.linspace(missing,79,120))
    hits['z'][120:240] = np.arange(120)%2*.372
    hits['x'][240:] = np.nan
    with h5py.File(fixture.source, 'r+') as f:
        f['charge/calib_prompt_hits/data'][:] = hits
    path = tmp_path/name
    fixtures.import_selector().run(str(fixture.source), str(path), False)
    return path


def test_residuals(tmp_path, monkeypatch):
    import sys
    import types
    monkeypatch.setitem(sys.modules, 'h5flow.data', types.SimpleNamespace(H5FlowDataManager=fixtures.Manager))
    data, mc = selection(tmp_path, 'data', 0), selection(tmp_path, 'mc', 3)
    out = tmp_path/'report'
    residuals.run(data, mc, out, True, 1)
    with (out/'regions.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['region']=='focus']
    assert [float(r['gap_pp']) for r in rows] == [0, 0, 0, 100]
    with (out/'mc_focus.csv').open() as stream:
        row, = csv.DictReader(stream)
    assert int(row['lower_rows']) == int(row['end_rows']) == 3
    assert int(row['upper_rows']) == int(row['interior_rows']) == 0
    assert json.loads((out/'manifest.json').read_text())['flow_endpoints']
    with pytest.raises(FileExistsError):
        residuals.run(data, mc, out)
    (tmp_path/'mc.flow').rename(tmp_path/'moved')
    study = residuals.read(mc, out, 'offline', False, 100)
    assert study.counts['focus'].tolist() == [1,1,1,1,0]


def test_edges_and_strict_cuts():
    r = np.zeros(4, dtype=CANDIDATE)
    r['physical_axis'] = [0,1,0]
    r['flow_cm'] = residuals.CUTS
    r['pass_distance'] = True
    r['rows'] = 1
    import io
    s = residuals.Study()
    s.add(r, csv.writer(io.StringIO()))
    assert s.counts['focus'].tolist() == [4,3,2,1,0]
    assert s.maps[27].sum() == 1
    assert np.isnan(residuals.divide(0,0))
    r['span_cm'][:,1] = .5
    with pytest.raises(ValueError, match='grid'):
        residuals.coverage(r)
