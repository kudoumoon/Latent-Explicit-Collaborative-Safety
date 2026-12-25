"""Recover the optical command frame using the same source transforms as E4.67-B."""
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import check, read, sha
from experiments.E4_67C3_views.pairs import GEOM
from experiments.E4_66C_hy.calibration import calibrate


def optical(moves, last):
    world = np.column_stack([moves, np.zeros(len(moves))])
    local = world @ np.linalg.inv(last)[:3, :3].T
    check(np.allclose(local @ last[:3, :3].T, world, atol=1e-6), 'frame round trip')
    return local


def main(out, geom, prep, old, bg):
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    import read7
    check(sha(geom/'index.json') == GEOM and
          sha(prep/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(prep/'panel.json') == '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
          and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4'
          and sha(bg/'locations.json') == '1cb94b605e5fb6761e20e922852f6db26e57691b046ec88f85c948be91907d45', 'pins')
    for path, pin in json.loads((old/'reader.json').read_bytes()).items():
        check(sha(Path(os.environ['B'])/path) == pin, 'reader')
    meta = json.loads((prep/'private.json').read_bytes())
    panel = json.loads((prep/'panel.json').read_bytes())['inputs']
    refs = {f'{idx:03d}': [f'{j}_{side}_native', pair['moves']]
            for j, pair in enumerate(json.loads((bg/'locations.json').read_bytes()))
            for side, idx in enumerate(pair['indices'])}
    records = {}
    for i, info in json.loads((geom/'index.json').read_bytes()).items():
        if info['split'] != 'dev':
            continue
        m, entry = meta[int(i)], panel[int(i)]
        g = read(geom, i+'.npz', info['sha'])
        check(entry['file'] == info['source'], 'input')
        k, poses, times, moves, _, _, _ = read7.standard(m['id'], int(m['arm']), entry['shape'][0], False, False)
        check(np.array_equal(moves, g['moves']) and np.array_equal(k, g['K']) and
              np.allclose(poses[4:-13:4], g['poses']), 'source')
        x = v11_fetch.fetch(m['trial'])
        check(np.allclose(np.linalg.inv(poses[-1]) @ poses, x['camera_cv'], atol=1e-6)
              and np.allclose(times, x['t_s']), 'observation')
        opt = optical(moves, poses[-1])
        check(np.allclose(opt[0], x['command_m'], atol=1e-6) and np.all(opt[1] == 0), 'command')
        k = calibrate(k, 832, 480)[0]
        check(np.array_equal(k, entry['model']), 'camera')
        if i in refs:
            check(np.allclose(opt[[0, 1, 13, 27]], refs[i][1][:4], atol=1e-8), 'B interface')
        records[i] = dict(K=k.tolist(), moves=opt.tolist(), ref=refs.get(i), source=info['source'])
    check(len(records) == 23 and len(set(records) & set(refs)) == 8, 'scope')
    (out/'index.json').write_text(json.dumps(records, allow_nan=False))
    print('registered', len(records))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
