"""Sealed physical returns on the original C2 addresses. No learned predictions here."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_66_admission.run import validate, digest
from experiments.E4_67C2_local.geometry import addresses, observe, ray, sweep
from experiments.E4_67C2_local.run import sha, check, read
from experiments.E4_67C3_views.pairs import GEOM

STATES = ('support', 'through', 'unobserved', 'mixed')


def classify(support, total, clear, blocked, invalid):
    check(np.all((clear+blocked+invalid <= total) & (total >= 0)), 'probe partition')
    value = np.full(total.shape, 3, dtype=np.uint8)
    value[(total > 0) & (clear == total)] = 1
    value[(total > 0) & (blocked+invalid == total)] = 2
    value[support] = 0
    return value


def probes(k, pose, moves, depth):
    # Four integer neighbours of each of the four C2 half-pixel rays.
    y, x = np.indices((15, 26)).reshape(2, -1)
    dy, dx = np.meshgrid([7, 8, 23, 24], [7, 8, 23, 24], indexing='ij')
    u, v = x[:, None]*32+dx.ravel(), y[:, None]*32+dy.ravel()
    measured = depth[v, u].ravel()
    r = ray(k, u, v).reshape(-1, 3) @ pose[:3, :3].T
    z = (np.arange(80)+.5)*.05
    xyz = r[:, None, :]*z[:, None]+pose[:3, 3]
    results = []
    for ids in sweep(xyz.reshape(-1, 3), moves):
        d = measured[ids//80]
        zz = z[ids % 80]
        margin = np.maximum(.02, .01*zz)
        block = ids//1280
        bins = [np.bincount(block, minlength=390)]
        for flag in (d > zz+margin, (d > 0) & (d < zz-margin), d == 0):
            bins.append(np.bincount(block[flag], minlength=390))
        results.append(bins)
    return np.asarray(results, dtype=np.int32).transpose(1, 0, 2)


def returns(obs, rgb, depth, y):
    k, poses, moves = (obs[n] for n in ('K', 'poses', 'moves'))
    truth, colors = observe(k, poses, moves, rgb, depth)
    check(np.array_equal(truth['count'], y['count']) and np.array_equal(colors, obs['R']),
          'original physical counts and colors')
    mask = addresses(k, poses, moves)[0].sum(-1) > 0
    counts = np.concatenate([probes(k, p, moves, d) for p, d in zip(poses, depth, strict=True)], 2)
    state = classify(truth['count'] > 0, *counts)
    return dict(state=state, mask=mask, counts=counts.astype(np.int16))


def main(out, prep, old, targets, geom, split, *sealed):
    split = str(split)
    check((split == 'train' and not sealed) or
          (split == 'dev' and len(sealed) == 2 and
           (sealed[0]/'exit').read_text().strip() == '0' and
           sha(sealed[0]/'index.json') == str(sealed[1])), 'order')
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
    files = {}
    for key, info in gi.items():
        if info['split'] != split:
            continue
        i = int(key)
        p = panel[i]
        check(p['index'] == i and p['source'] == info['source'] and
              p['group'] == info['group'] and p['split'] == split and not p['sparse'], 'panel')
        x = validate(v11_fetch.fetch(meta[i]['trial']), depth=True, bank=False)
        obs = read(geom, key+'.npz', info['sha'])
        poses = obs['poses']
        ticks = np.arange(4, p['n']-13, 4)
        check(digest(x['depth_m']) == p['depth'] and
              digest(x['rgb'])+digest(x['camera_cv'], x['t_s'])+digest(x['K_rgb']) == p['key']
              and np.allclose(obs['K'], x['K_rgb']) and
              np.allclose(np.linalg.inv(poses[0]) @ poses,
                          np.linalg.inv(x['camera_cv'][4]) @ x['camera_cv'][ticks], atol=1e-6),
              'registration')
        y = read(geom, key+'.eval.npz', info['evaluation'])
        data = returns(obs, x['rgb'][ticks], x['depth_m'][ticks].astype(float), y)
        path = out/(key+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f, **data)
        files[key] = sha(path)
        print('verified', key, flush=True)
    check(len(files) == {'train': 28, 'dev': 23}[split], 'scope')
    with (out/'index.json').open('x') as f:
        json.dump(dict(split=split, files=files, geom=GEOM,
                       prediction=str(sealed[1]) if sealed else None), f)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
