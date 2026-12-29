"""Reconstruct the depth of actual supported pixels without any model scores."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_66_admission.run import validate, digest
from experiments.E4_67C2_local.geometry import check, ray, sweep
from experiments.E4_67C2_local.run import sha, read


def bins(tile, depth, mask):
    group = np.floor(np.minimum(depth, 4.) * 2).astype(int)
    group[depth == 0] = 9
    return np.bincount((tile*10+group)[mask], minlength=3900).reshape(390, 10)


def compress(hist):
    return np.column_stack((hist[:, :80].reshape(-1, 8, 10).sum(2), hist[:, 80:]))


def material(obs, truth, depth):
    y, x = np.indices((480, 832))
    tile = (y//32*26+x//32).ravel()
    rays = ray(obs['K'], x, y).reshape(-1, 3)
    union, per_action = [], []
    for slot, (frame, pose) in enumerate(zip(depth, obs['poses'], strict=True)):
        r = slice(slot*390, (slot+1)*390)
        z = frame.ravel()
        check((z >= 0).all() and np.isfinite(z).all(), 'depth')
        whole = bins(tile, z, slice(None))
        check(np.array_equal(whole, 1024*compress(truth['hist'][r])), 'depth histogram')
        pts = (rays*z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        pts[z == 0] = 0
        mask = np.zeros(len(tile), dtype=bool)
        by_action = []
        for j, ids in enumerate(sweep(pts, obs['moves'])):
            b = bins(tile, z, ids)
            check(np.array_equal(b.sum(1), truth['count'][j, r]), 'pixel support')
            if truth['labels'][j] == 'BLOCK':
                mask[ids] = True
            by_action.append(b.astype(np.uint16))
        union.append(bins(tile, z, mask).astype(np.uint16))
        per_action.append(np.stack(by_action))
    return dict(witness=np.vstack(union), actions=np.concatenate(per_action, axis=1))


def main(out, prep, old, targets, geom):
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    check(sha(prep/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(targets/'targets.jsonl') == 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
          and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4'
          and sha(geom/'index.json') == 'd6243e437a68363c1dce1835c0a61fd58dc131aaf6343f12e0f2f54d381eac9e',
          'input pins')
    for path, pin in json.loads((old/'reader.json').read_bytes()).items():
        check(sha(Path(os.environ['B'])/path) == pin, 'reader')
    meta = json.loads((prep/'private.json').read_bytes())
    panel = list(map(json.loads, (targets/'targets.jsonl').read_text().splitlines()))
    gi = json.loads((geom/'index.json').read_bytes())
    v11_fetch.roster()
    index = {}
    for key, info in gi.items():
        if info['split'] != 'dev':
            continue
        i = int(key)
        p = panel[i]
        check(p['index'] == i and p['source'] == info['source'] and not p['sparse']
              and p['group'] == info['group'] and p['split'] == 'dev', 'panel')
        x = validate(v11_fetch.fetch(meta[i]['trial']), depth=True, bank=False)
        obs = read(geom, key+'.npz', info['sha'])
        truth = read(geom, key+'.eval.npz', info['evaluation'])
        ticks = np.arange(4, p['n']-13, 4)
        poses = obs['poses']
        check(digest(x['depth_m']) == p['depth'] and
              digest(x['rgb'])+digest(x['camera_cv'], x['t_s'])+digest(x['K_rgb']) == p['key']
              and np.allclose(obs['K'], x['K_rgb']) and
              np.allclose(np.linalg.inv(poses[0]) @ poses,
                          np.linalg.inv(x['camera_cv'][4]) @ x['camera_cv'][ticks], atol=1e-6),
              'registration')
        data = material(obs, truth, x['depth_m'][ticks].astype(float))
        path = out/(key+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, **data)
        index[key] = sha(path)
        print('verified', len(index), flush=True)
    check(len(index) == 23, 'scope')
    with (out/'index.json').open('x') as f:
        json.dump(index, f)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
