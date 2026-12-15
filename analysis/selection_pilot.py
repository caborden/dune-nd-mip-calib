"""Freeze an angularly blind subset of the original merged selection's FLOW inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import h5py

from .io import file_identity, write_json


def freeze(selection, out, target=2500, ledger=None):
    sources = []
    with h5py.File(selection) as f:
        if f.attrs.get('status') != 'complete':
            raise ValueError('Incomplete reference selection')
        tracks = len(f['tracks/data'])
        for group in f['sources'].values():
            m = group['metadata'].attrs
            if (group.attrs['status'] != 'complete' or m['min_length_cm'] != 29
                    or m.get('max_events', -1) != -1 or m['is2x2']):
                raise ValueError(f'Unexpected FSD reference settings in {group.name}')
            sources.append(dict(path=str(m['input_file']), size=int(m['input_size_bytes']),
                                mtime_ns=int(m['input_mtime_ns'])))
    paths = {s['path'] for s in sources}
    if not tracks or not paths or len(paths) != len(sources) or target < 1:
        raise ValueError('Empty or duplicate sources, empty reference or invalid target')
    if ledger:
        rows = json.loads(Path(ledger).read_text())
        if len(rows) != len(paths) or {r['flow'] for r in rows} != paths:
            raise ValueError('MC files.json disagrees with merged sources')
    sources.sort(key=lambda s: hashlib.sha256(('prc8-v1/'+s['path']).encode()).digest())
    n = min(len(paths), max(4, math.ceil(target*len(paths)/tracks)))
    for s in sources[:n]:
        if file_identity(s['path']) != s:
            raise ValueError(f"Changed FLOW input: {s['path']}")
        with h5py.File(s['path']) as f:
            for key in ('charge/events/data', 'charge/calib_prompt_hits/data'):
                if key not in f:
                    raise ValueError(f"{s['path']} missing {key}")
    out.mkdir(parents=True)
    write_json(out/'pilot.json', dict(selection=file_identity(selection), tracks=tracks,
               ledger=file_identity(ledger) if ledger else None, target=target, files=n,
               order='sha256(prc8-v1/ + absolute path)', events='all', ranked_sources=sources))
    (out/'inputs.txt').write_text(''.join(s['path']+'\n' for s in sources[:n]))
    print(f'{n}/{len(paths)} files, estimated {tracks*n/len(paths):.0f} baseline tracks',
          out/'inputs.txt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--target', type=int, default=2500)
    parser.add_argument('--ledger', type=Path)
    freeze(**vars(parser.parse_args()))
