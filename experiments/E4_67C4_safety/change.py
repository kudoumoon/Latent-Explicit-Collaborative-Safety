"""Frozen matched-observation diagnostics, paired within each layout."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.fixtures import check, sha, STATES
from experiments.E4_67C3_views.model import unit

SCENES = 'f07c0bde299e740283a498749efa5b60fa18efcfe672cdfa954fc266787e7562'
PANEL = 'af4e8dd9cfe079b95a4da961eba91aa728157dcfed2560521cafc90aecd7b9a6'
B = '13902bff0dd24d8ed66b8670f6bf6e857a37b0318a0a9cd4a63ae11988ae8ac8'
C3 = '3470f60ace97601d481add7215f4bd3b1ce3e605c1cdc301a5edfee264b2eb63'


def patch(a, loc):
    n, h, w = a.shape[:3]
    j = (np.arange(h)+.5)*15//h
    i = (np.arange(w)+.5)*26//w
    tile = j[:, None]*26+i
    return np.array([np.abs(a[0, tile == p].astype(float)-a[1, tile == p]).mean()
                     for p in loc])


def measure(h, b, model):
    a, z = unit(h-model['H'])
    delta = h[1]-h[0]
    scores = dict(H=np.linalg.norm(delta, axis=1),
                  HH=1-(unit(a @ model['HH'])*z).sum(1))
    for m in ('joint', 'risk', 'full'):
        scores[m] = np.linalg.norm((delta/b['H_scale']) @ b[m+'__H'], axis=1)
    return scores


def compare(p, q):
    margins = np.array(p)-np.array(q)
    credit = (margins > 0).astype(float)+.5*(margins == 0)
    groups = credit.reshape(18, 2).mean(1)
    return dict(n=len(credit), wins=int((margins > 0).sum()), ties=int((margins == 0).sum()),
                rate=float(groups.mean()), median=float(np.median(margins)),
                leave=[float((groups.sum()-f(groups))/17) for f in (max, min)],
                thin=float(credit.reshape(18, 2)[np.arange(18), np.arange(18) % 2].mean()))


def summarize(rows):
    results = {}
    for name in rows[0]['scores']:
        scores = np.array([r['scores'][name] for r in rows if r['seen']]).reshape(18, 5, 2)
        main = lambda j: np.diagonal(scores[:, j:j+2], axis1=1, axis2=2).ravel()
        removed, color = main(1), main(3)
        intact = scores[:, [1, 2], [1, 0]].ravel()
        static = scores[:, 0].ravel()
        results[name] = {k: compare(removed, v) for k, v in
                         [('static', static), ('other', intact), ('color', color)]}
        results[name]['color_static'] = compare(color, static)
        results[name]['medians'] = list(map(float, map(np.median, [static, removed, intact, color])))
    return results


def main(out, pack, cap, job, pred):
    check(sha(pack/'index.json') == SCENES and sha(pack/'truth.json') == PANEL, 'scenes')
    check(sha(job/'fitted.npz') == B and sha(pred/'model.npz') == C3, 'weights')
    b = dict(np.load(job/'fitted.npz'))
    model = dict(np.load(pred/'model.npz'))
    ix = json.loads((cap/'index.json').read_bytes())
    check(ix['source'] == SCENES and len(ix['records']) == 108, 'capture')
    entries = json.loads((pack/'index.json').read_bytes())
    rows, drift = [], []
    for row in json.loads((pack/'truth.json').read_bytes()):
        i = row['i']
        if not row['seen'] and row['state'] != 'static':
            rows.append(dict(i=i, seen=False, scores=None))
            continue
        p = cap/f'{i:03d}.pt'
        rgb = pack/'numeric'/f'{i:03d}.npz'
        obs = pack/f'{i:03d}.npz'
        check(sha(p) == ix['records'][i]['file'] and sha(rgb) == entries[i]['file']
              and sha(obs) == row['obs'], 'hash')
        with np.load(rgb) as f:
            poses = f['camera_cv']
            seen = np.array_equal(poses[4], poses[8])
            check(seen == row['seen'], 'pose')
            images = f['rgb'][[4, 8]]
        h = torch.load(p, map_location='cpu', weights_only=True)
        check(h.shape == (4, 30, 52, 2048) and h.dtype == torch.bfloat16, 'shape')
        if not seen:
            rows.append(dict(i=i, seen=False, scores=None))
            continue
        v = dict(np.load(obs))
        loc = v['loc']
        cells = h[1:3].reshape(2, 15, 2, 26, 2, 2048).double().mean((2, 4)).reshape(2, 390, -1).numpy()
        if row['state'] == 'static':
            ref = cells[0].copy()
        else:
            drift.append(float(np.linalg.norm(cells[0]-ref)/np.linalg.norm(ref)))
        scores = measure(cells[:, loc], b, model)
        scores.update(rgb=patch(images, loc), high=patch(v['high'], loc),
                      low=patch(v['dep'][[4, 8]], loc))
        rows.append(dict(i=i, seen=True, scores={k: x.tolist() for k, x in scores.items()}))
    check(len(rows) == 180 and len(drift) == 72, 'panel')
    summary = dict(metrics=summarize(rows), prechange_relative_H=dict(n=len(drift),
                   nonzero=sum(v > 0 for v in drift), median=float(np.median(drift)), max=max(drift)),
                   gpu=sha(cap/'index.json'), blind_layouts=18)
    (out/'rows.json').write_text(json.dumps(rows, allow_nan=False))
    (out/'summary.json').write_text(json.dumps(summary, allow_nan=False))
    print(summary['prechange_relative_H'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
