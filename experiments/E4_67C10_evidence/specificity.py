"""Retrospective test of history-specific, single-block nominations in C10-E/G."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from .corridor import PREP
from .field_eval import N, evidence, pairs, sealed
from .separability import records

REGISTRY = Path('docs/goal/E4_67C10')


def registered(folder, stage, task):
    with (REGISTRY/stage/'runs.csv').open() as f:
        row, = [r for r in csv.DictReader(f) if r['task'] == task]
    pin = sha(folder/'done.json')
    require(row['exit'] == (folder/'exit').read_text().strip() == '0'
            and pin == row['evidence_sha256'], 'unregistered or failed '+task)
    return pin


def load(stage, task, pred, score, parts, pins):
    pred_pin = registered(pred, stage, 'cx27'+task+'1')
    score_pin = registered(score, stage, 'cx27'+task+'score1')
    values, sources = sealed(pred, parts)
    meta = json.loads((score/'done.json').read_bytes())
    require(json.loads((pred/'done.json').read_bytes())['prep'] == PREP
            and meta['pred'] == pred_pin and meta['parts'] == sources == pins
            and sha(score/'cases.npz') == meta['cases']
            and sha(score/'summary.json') == meta['summary'], 'score provenance')
    table = json.loads((score/'summary.json').read_bytes())['methods']
    require(set(table) == set(values), 'method coverage')
    with np.load(score/'cases.npz', allow_pickle=False) as f:
        cases = dict(f)
    ix = cases['ix']
    require(ix.shape == (30, 3, 34) and ix.dtype.kind in 'iu'
            and np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and cases['scene'].shape == (30,)
            and np.array_equal(np.unique(cases['scene']), np.arange(22)), 'development index')
    for name, raw in values.items():
        require(np.array_equal(raw.reshape(-1, 3)[ix], cases['proposals_'+name]),
                'proposal mismatch '+name)
    return cases, table, meta, dict(pred=pred_pin, score=score_pin)


def availability(points, u, v):
    """Partition all pairs before examining any proposals."""
    bits = np.packbits(points > 0, axis=1)
    left, right = bits[u], bits[v]
    a, b = left.any(1), right.any(1)
    common = (left & right).any(1)
    x, y = (left & ~right).any(1), (right & ~left).any(1)
    masks = dict(both_empty=~a & ~b, one_empty=a ^ b, equal=common & ~x & ~y,
                 nested=common & (x ^ y), overlap=common & x & y, disjoint=~common & x & y)
    require((np.sum(list(masks.values()), axis=0) == 1).all(), 'label partition')
    return masks, x & y


def outcomes(points, u, v, addr):
    """Read both nominated blocks in both histories. Positive counts are binary here."""
    a, b = addr[u], addr[v]
    aa, bb = points[u, a] > 0, points[v, b] > 0
    ab, ba = points[u, b] > 0, points[v, a] > 0
    return dict(correct=aa & bb & ~ab & ~ba, reverse=ab & ba & ~aa & ~bb,
                same=a == b, shared=(aa & ba) | (bb & ab),
                own_both=aa & bb, own_one=aa ^ bb, own_none=~aa & ~bb)


def counts_by_scene(masks, scene):
    rows = np.stack([np.bincount(scene[m], minlength=int(scene.max())+1)
                     for m in masks.values()], axis=1)
    return dict(counts=dict(zip(masks, rows.sum(0).tolist())), by_scene=rows.tolist())


def scene_effect(delta, eligible, scene):
    den = np.bincount(scene[eligible])
    num = np.bincount(scene[eligible], weights=delta[eligible])
    rates = num[den > 0]/den[den > 0]
    leave = (rates.sum()-rates)/(len(rates)-1) if len(rates) > 1 else None
    return dict(scenes=len(rates), wins=int((rates > 0).sum()), losses=int((rates < 0).sum()),
                mean=float(rates.mean()) if len(rates) else None,
                leave_range=[float(leave.min()), float(leave.max())] if leave is not None else None)


def replay(counts, cases, name, result):
    addr = cases['proposals_'+name][..., 0].astype(int)
    def pick(a):
        return np.take_along_axis(counts, a[..., None], axis=-1)[..., 0]
    own = pick(addr)
    swaps = [pick(np.roll(addr, k, axis=1)) > 0 for k in (1, 2)]
    require(np.array_equal(np.stack([own, *swaps], axis=-1), cases['replay_'+name])
            and int((own > 0).sum()) == result['all']['hits']
            and [int(x.sum()) for x in swaps] == result['all']['swapped_hits'], 'replay '+name)
    return addr.ravel()


def main(out, e_pred, e_score, g_pred, g_score, *parts):
    require(len(parts) == 3, 'D partition count')
    pins = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    e, et, em, ep = load('E', 'field', e_pred, e_score, parts, pins)
    g, gt, gm, gp = load('G', 'group', g_pred, g_score, parts, pins)
    require(em['source'] == gm['source'] and em['risk'] == gm['risk']
            and all(json.loads((p/'done.json').read_bytes())['source'] == em['source']['geo']
                    for p in parts), 'input alignment')
    for key in ('ix', 'scene', 'support', 'pairs_history', 'y', 'gate'):
        require(np.array_equal(e[key], g[key]), 'E/G mismatch '+key)
    ix = e['ix']
    counts = evidence(records(parts), ix)
    support = counts.any(-1)
    u, v, both, separate = dict(pairs(support, counts))['history']
    require(np.array_equal(e['support'], support) and support.sum() == 342
            and np.array_equal(e['pairs_history'], np.stack((u, v, both, separate)))
            and len(u) == 2970 and both.sum() == 320 and separate.sum() == 2, 'D coverage')
    points = counts.reshape(-1, N)
    scenes = np.broadcast_to(e['scene'][:, None, None], ix.shape).ravel()
    scene = scenes[u]
    labels, eligible = availability(points, u, v)
    require(np.array_equal(scene, scenes[v]) and np.array_equal(separate, labels['disjoint'])
            and labels['one_empty'].sum() == 44, 'history pairing')
    report = dict(pairs=len(u), eligible=int(eligible.sum()), scenes=len(np.unique(scene[eligible])),
                  label_columns=list(labels), labels=counts_by_scene(labels, scene), methods={})
    arrays = dict(ix=ix, scene=scene, u=u, v=v, eligible=eligible, **labels)
    deltas = {}
    for stage, cases, table in [('E', e, et), ('G', g, gt)]:
        for name, row in table.items():
            key = stage+'_'+name
            addr = replay(counts, cases, name, row)
            flags = outcomes(points, u, v, addr)
            require(not ((flags['correct'] | flags['reverse']) & ~eligible).any()
                    and int((both & flags['own_both']).sum()) == row['history']['both']['joint'],
                    'pair replay '+key)
            if name == 'prior' or name.endswith('_template'):
                require(flags['same'].all(), 'history-independent control '+key)
            delta = flags['correct'].astype(int)-flags['reverse']
            deltas[key] = delta
            offered = {k: m & eligible for k, m in flags.items()}
            report['outcome_columns'] = list(flags)
            report['methods'][key] = dict(hits=row['all']['hits'], net=int(delta.sum()),
                                          effect=scene_effect(delta, eligible, scene),
                                          **counts_by_scene(offered, scene))
            arrays['addr_'+key] = addr
            arrays['flags_'+key] = np.stack(list(flags.values()), axis=1)
    report['contrasts'] = {k: scene_effect(deltas['G_H']-v, eligible, scene)
                           for k, v in deltas.items() if k != 'G_H'}
    with (out/'cases.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    save(out/'summary.json', report)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                               E=ep, G=gp, parts=pins, prep=PREP))
    print('eligible', report['eligible'], 'scenes', report['scenes'], 'methods', len(deltas))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
