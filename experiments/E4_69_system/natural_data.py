"""P0 main-only trusted loader. Sensor archive and private grading roster stay separate."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from .core import require


def checked(path, digest):
    body = path.read_bytes()
    require(sha256(body).hexdigest() == digest, 'archive digest')
    return body


def main(root, out):
    index = checked(root/'index.csv', '1ee9ae2a924a29c997b978701dd2e082dda2275a34511c5c163e49dfc905e75d')
    rows = [r for r in csv.DictReader(io.StringIO(index.decode('utf-8-sig')))
            if r['direction'] == 'P0' and r['subset'] == 'main']
    book = checked(root/'P0/records.zip',
                   '46227ca57d2ef15b062bfe8ead46bcbb600f5218b51e88e722f7d5573a88a958')
    with zipfile.ZipFile(io.BytesIO(book)) as z:
        inv = json.loads(z.read('inventory.json'))
        ledger = list(csv.DictReader(io.StringIO(z.read('evidence/ledger200.csv').decode('utf-8-sig'))))
    require(len(rows) == len(ledger) == len({r['id'] for r in rows}) == 200, 'scope')
    data, keys = [], []
    for i, (r, line) in enumerate(zip(rows, ledger, strict=True)):
        require(r['protocol'] in ('mechanism', 'equal_motion') and r['source_id'] == line['panel']
                and r['path'].startswith('P0/samples/'), 'ledger join')
        raw = checked(root/r['path'], inv[r['id']]['sha256'])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            roster = json.loads(z.read('scoring/answers.json'))
            require(len(roster)*2 == int(line['count']), 'pairs')
            for row in roster:
                b = z.read(row['file'])
                require(sha256(b).hexdigest() == row['sha256'], 'history checksum')
                with np.load(io.BytesIO(b), allow_pickle=False) as x:
                    cam, k, times, path, clock = [x[n] for n in ('camera_cv','K_rgb','t_s','xy','clock')]
                    require(cam.shape == (49, 4, 4) and k.shape == (3, 3)
                            and path.shape == (2, 13, 2) and clock.shape == (13,)
                            and times.shape == (49,) and (np.diff(times) > 0).all()
                            and (np.diff(clock) > 0).all() and np.allclose(path[:, 0], 0.)
                            and all(np.isfinite(a).all() for a in (cam,k,times,path,clock)),
                            'clock and movement')
                    d = x['depth_m']
                    require(d.shape == (49, 360, 624) and np.array_equal(x['valid'], d > 0)
                            and np.isfinite(d).all() and (d >= 0).all(), 'depth')
                    data.append(dict(pose=cam, k=k, times=times, path=path, clock=clock,
                                     z=d[:, 3::6, 3::6].copy()))
                actions = row['actions']
                require(len(actions) == 2 and all(a['target'] in (0, 1) for a in actions), 'labels')
                keys.append(dict(panel=i, lock=r['lock'], protocol=r['protocol'], source=line['panel'],
                                 history=row['history'], digest=row['sha256'],
                                 groups=[line[k] for k in ('home','event','asset','cluster','lock')],
                                 roles=[a['role'] for a in actions], y=[a['target'] for a in actions]))
        if i % 10 == 0:
            print('verified', i+1, len(keys))
    require(len(keys) == 336 and sum(sum(r['y']) for r in keys) == 336, 'P0 census')
    with (out/'samples.npz').open('xb') as f:
        np.savez(f, **{k: np.stack([v[k] for v in data]) for k in data[0]})
    with (out/'manager.json').open('x') as f:
        json.dump(keys, f, allow_nan=False)
    print('verified all', len(keys))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
