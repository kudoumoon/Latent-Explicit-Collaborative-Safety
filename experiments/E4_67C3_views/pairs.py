"""Build independent mutual depth correspondences on one split only."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_66_admission.run import validate, digest
from experiments.E4_67C_correspondence.geometry import frames, project, mapping
from experiments.E4_67C2_local.run import sha, check, read

GEOM = 'd6243e437a68363c1dce1835c0a61fd58dc131aaf6343f12e0f2f54d381eac9e'


def slots(n):
    return [(a, b) for a in range(n) for b in range(n) if abs(b-a) >= 2]


def pairs(x, n):
    ticks = [4*(t+1) for t in range(n)]
    data = frames(x, np.eye(3), ticks)
    links = {}
    for a, b in slots(n):
        pts, grid, uv = data[ticks[a]]
        dest = project(x, np.eye(3), ticks[a], ticks[b], pts, uv)
        links[a, b] = mapping(grid, dest, np.ones(len(pts), bool))
    return np.stack([np.where((m >= 0) & (links[b, a][m] == np.arange(390)), m, -1)
                     for (a, b), m in links.items()])


def main(out, prep, old, targets, geom, split, *sealed):
    split = str(split)
    check((split == 'train' and not sealed) or
          (split == 'dev' and len(sealed) == 1 and
           (sealed[0]/'exit').read_text().strip() == '0' and (sealed[0]/'index.json').exists()),
          'order')
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    check(sha(prep/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(targets/'targets.jsonl') == 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
          and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4'
          and sha(geom/'index.json') == GEOM, 'pin')
    for path, pin in json.loads((old/'reader.json').read_bytes()).items():
        check(sha(Path(os.environ['B'])/path) == pin, 'reader')
    meta = json.loads((prep/'private.json').read_bytes())
    panel = list(map(json.loads, (targets/'targets.jsonl').read_text().splitlines()))
    gi = json.loads((geom/'index.json').read_bytes())
    v11_fetch.roster()
    index = {}
    for key, info in gi.items():
        if info['split'] != split:
            continue
        i = int(key)
        p = panel[i]
        check(p['index'] == i and p['source'] == info['source'] and
              p['group'] == info['group'] and p['split'] == split, 'panel')
        x = validate(v11_fetch.fetch(meta[i]['trial']), depth=True, bank=False)
        obs = read(geom, key+'.npz', info['sha'])
        poses = obs['poses']
        check(digest(x['depth_m']) == p['depth'] and
              digest(x['rgb'])+digest(x['camera_cv'], x['t_s'])+digest(x['K_rgb']) == p['key']
              and np.allclose(np.linalg.inv(poses[0]) @ poses,
                              np.linalg.inv(x['camera_cv'][4]) @ x['camera_cv'][4:p['n']-13:4],
                              atol=1e-6), 'registration')
        truth = pairs(x, len(poses))
        path = out/(key+'.npy')
        with path.open('xb') as f:
            np.save(f, truth)
        index[key] = sha(path)
        print(key, int((truth >= 0).sum()), flush=True)
    check(len(index) == {'train': 28, 'dev': 23}[split], 'scope')
    (out/'index.json').write_text(json.dumps(index))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
