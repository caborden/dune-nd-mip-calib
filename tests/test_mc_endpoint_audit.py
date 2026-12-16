import csv
import json
import sys
import types

import h5py
import numpy as np
import pytest

import test_track_output_hdf5 as fixtures
from analysis import mc_endpoint_audit as audit
from analysis import selection_residuals as residuals
from analysis.io import file_identity, write_json

SEG = [('segment_id','i8'),('file_traj_id','i8'),('event_id','i8'),('pdg_id','i8'),
       ('pixel_plane','i8')] + [(k+s,'f8') for k in 'xyz' for s in ('','_start','_end')]
ASSN = [('segment_ids','i8', (2,)),('fraction','f8',(2,))]
BOUNDS = [[0,48],[119.04,148.8],[0,47.616]]


def test_end_to_end(tmp_path, monkeypatch):
    # The manager deliberately reverses hit order. Truth trajectory 7 belongs to
    # skim event 1, whereas the reconstructed event row is 0.
    fixture = fixtures.OutputTests()
    fixture.source = tmp_path/'flow'
    hits = fixture.fixture()
    hits['y'][:120] = 119.226 + .372*np.rint(np.linspace(0,79,120))
    hits['x'][120:240] = 200
    hits['y'][120:240] = 119.226 + .372*np.rint(np.linspace(3,79,120))
    hits['z'][120:240] = np.arange(120)%2*.372
    hits['y'][240:] = 119.226
    hits['x'][240:] = np.nan
    p = np.zeros(245, dtype=[('packet_type','u1'), ('chip_id','u1'), ('channel_id','u1')])
    p['packet_type'] = 1
    p['channel_id'][:242] = np.rint((hits['y']-119.226)/.372)
    p['channel_id'][242:] = [2,1,0]
    frac = np.zeros(len(p), dtype=ASSN)
    frac['segment_ids'][:] = [-1,-1]
    frac['segment_ids'][120:240,0] = 1
    frac['segment_ids'][242:,0] = 1
    frac['fraction'][:,0] = 1
    with h5py.File(fixture.source,'r+') as f:
        f[audit.HITS+'/data'][:] = hits
        del f['charge/packets/data'], f[audit.HITS+'/ref/charge/packets']
        f['charge/packets/data'] = p[:244]
        f['mc_truth/packet_fraction/data'] = frac[:244]
        f[audit.RAW+'/data'] = np.arange(2)
        fixtures.add_links(f, audit.RAW, audit.EVENTS, [[0],[1]])
        fixtures.add_links(f, audit.RAW, audit.PACKETS, [np.arange(243),[243]])
        fixtures.add_links(f, audit.HITS, audit.PACKETS, [[i] for i in range(242)])
    selection = tmp_path/'A'
    fixtures.import_selector().run(str(fixture.source), str(selection), False)
    monkeypatch.setitem(sys.modules, 'h5flow.data', types.SimpleNamespace(H5FlowDataManager=fixtures.Manager))
    monkeypatch.setattr(audit, 'pixel_map', lambda path: dict(enumerate(range(80))))
    residual = tmp_path/'residual'
    residual.mkdir()
    study = residuals.read(selection, residual, 'mc', True, 2)
    write_json(residual/'manifest.json', dict(flow_endpoints=True, inputs=dict(mc=file_identity(selection)),
               samples=dict(mc=dict(focus_pre=1, y_centers_cm=study.limits))))
    seg = np.zeros(2, dtype=SEG)
    seg['segment_id'] = [0,1]
    seg['event_id'], seg['file_traj_id'], seg['pdg_id'] = 1, 7, 13
    for k in 'xz':
        seg[k] = seg[k+'_start'] = seg[k+'_end'] = 2
    seg['y_start'] = [118,119.5]
    seg['y_end'] = [119.5,149]
    seg['y'] = (seg['y_start']+seg['y_end'])/2
    seg['pixel_plane'][0] = 0xbeef
    with h5py.File(tmp_path/'skim','w') as f:
        f.attrs['status'] = 'complete'
        f['segments'] = seg
        f.create_group('provenance').attrs['run_json'] = json.dumps(dict(active_bounds_cm=BOUNDS,
            geometry_sources=[{},dict(path='layout',sha256=audit.LAYOUT_SHA)]))
        prov = dict(output_event_id=1, source_index=3, source_event_id=91, translation_index=2,
                    shift_cm=[0,29.96,0], id_maps=dict(trajectories=[[22,1,1,7,2]]),
                    muons=[dict(source_file_traj_id=22,chord_cm=30)])
        f['provenance/events'] = [b'{}', json.dumps(prov).encode()]
    with h5py.File(tmp_path/'larnd','w') as f:
        f['segments'], f['packets'], f['mc_packets_assn'] = seg, p, frac
    for a,b in [('skim','larnd'),('larnd','flow')]:
        write_json(tmp_path/(b+'.receipt.json'),dict(input=file_identity(tmp_path/a),
                                                    output=file_identity(tmp_path/b)))
    ledger = tmp_path/'files.json'
    write_json(ledger, [dict(index=8, **{k:str((tmp_path/k).resolve()) for k in ('skim','larnd','flow')})])
    out = tmp_path/'report'
    audit.run(selection, residual, ledger, out, expected=1)
    with (out/'candidates.csv').open() as stream:
        r, = csv.DictReader(stream)
    assert [int(r[k+'_lower']) for k in audit.STAGES] == [0,1,0,1,2,3,3,3]
    assert r['persistent_ge2'] == r['first_ge2'] == 'event'
    assert r['invalid_outside']=='1' and r['skim_qualifier']=='True'
    assert r['skim_event']=='1' and r['source_traj_id']=='22'
    assert audit.read_json(out/'manifest.json')['failed_29']==1
    with pytest.raises(FileExistsError):
        audit.run(selection, residual, ledger, out, expected=1)


def test_ambiguous_and_zero_fractions(tmp_path):
    seg = np.zeros(2, dtype=SEG)
    seg['pdg_id'], seg['segment_id'], seg['file_traj_id'] = 13, [0,1], [7,8]
    frac = np.array([([0,1],[.5,.5]),([1,-1],[0,0])], dtype=ASSN)
    assert audit.packet_mask(frac,[1]).tolist()==[True,False]
    with h5py.File(tmp_path/'skim','w') as f:
        f['segments'] = seg
        with pytest.raises(ValueError, match='Ambiguous'):
            audit.match(f,frac)
