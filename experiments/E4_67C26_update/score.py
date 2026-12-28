"""Frozen CF factorial contrasts and a fixed-cost offline priority x nomination table."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C25_response import pairs as p
from experiments.E4_67C11_value.intake import dump, digest
from wms.safemove import require
from . import factor as f

OLD = {r['task']: r['receipt'] for r in csv.DictReader(
    Path('docs/goal/E4_67C25/runs.csv').read_text().splitlines())}
PRIOR = {2401: 'c25a1', 2402: 'c25rep2', 2403: 'c25rep3'}
NEW = ('early_set', 'late_set', 'stride_set')
ALL = ('C24', 'G', 'geo', 'early', 'late', *NEW)
DIFF = (('early_set', 'early'), ('late_set', 'late'), ('early_set', 'late_set'),
        ('early', 'late'), ('stride_set', 'early_set'), ('early_set', 'C24'), ('late_set', 'C24'))


def archive(folder, seed):
    tag = 'c25pairs'+str(seed-2400)
    info = p.check(folder, OLD[tag])
    require(info['inputs']['C25'] == OLD[PRIOR[seed]], 'matching seed')
    file = folder/'private.npz'
    require(digest(file) == info['private'], 'sealed roster')
    with np.load(file, allow_pickle=False) as z:
        return dict(z)


def inputs(folder, pin, previous):
    a = p.check(folder, pin)
    seed = a['seed']
    pred = p.read(folder, 'predictions', a['predictions'],
                  ['actions', 'ids']+[k+'__'+arm for arm in f.ARMS for k in ('idx','risk')])
    x = archive(previous, seed)
    require(all(np.array_equal(pred[k], x[k]) for k in ('actions', 'ids')), 'same actions and IDs')
    for name in f.ARMS:
        idx, score = (pred[k+'__'+name] for k in ('idx', 'risk'))
        require(idx.shape == (90, 34, 4) and score.shape == (90, 34)
                and (np.diff(np.sort(idx, axis=2)) > 0).all() and np.isfinite(score).all()
                and ((idx >= 0) & (idx < 144)).all(), 'slate')
        x['idx__'+name+'_set'], x['risk__'+name+'_set'] = idx, score
    return x, seed


def compare(a, b, unit, scene):
    diff = a.astype(float)-b
    ids, v = p.scoring.by_scene([diff], unit, scene)
    return dict(gain=int((diff > 0).sum()), loss=int((diff < 0).sum()), scenes=ids.tolist(),
                delta=v.ravel().tolist(), macro=float(v.mean()), leave=p.scoring.leave(v.ravel()).tolist())


def score(x):
    rows, ctrl, unit = p.panels(x)
    label, proof = x['label'], x['proof']
    block = label == 'BLOCK'
    binary = block | (label == 'FREE')
    possible = proof.any(-1)
    can = x['actions'].any(-1) & (x['v3'] == 'UNKNOWN')
    result, arrays, slates, queues = {}, {}, {}, {}
    for k in ALL:
        s = x['risk__'+k]
        queues[k] = p.c16.queues(p.decision.triage(s, can), can, 4)
        if k != 'G':
            picks = np.take_along_axis(proof, x['idx__'+k], axis=2)
            slates[k] = picks.any(-1)
        require(queues[k].sum() == 352, 'cost')
        arrays[k+'_queue'] = queues[k]
        z = dict(brier=float(np.mean((expit(s[binary])-block[binary])**2)),
                 alarm=int(((s >= 0) & block).sum()),
                 alarm_no_proof=int(((s >= 0) & block & ~possible).sum()),
                 stable_flip=int((np.diff((s.ravel()[ctrl['matched_free']] >= 0), axis=1)).sum()),
                 selected_danger=int((block & queues[k]).sum()))
        if k != 'G':
            z.update(first=int((block & picks[..., 0]).sum()), four=int((block & slates[k]).sum()),
                     silent=int((block & slates[k] & (s < 0)).sum()))
            arrays[k+'_hits'] = picks
        for panel, keys in rows.items():
            m = p.flags(panel, s.ravel()[keys], None if k == 'G' else slates[k].ravel()[keys])
            z[panel] = dict(n=len(keys), **{h: int(v.sum()) for h, v in m.items()})
            for h, v in m.items():
                arrays[k+'_'+panel+'_'+h] = v
        result[k] = z
    slates['dual_geo'] = x['hit__dual_geo']
    cross = {k: {a: int((v & block & take).sum()) for a, v in slates.items()}
             for k, take in queues.items()}
    require(result['C24']['within']['joint'] == 235 and cross['G']['C24'] == 26 and
            cross['C24']['C24'] == 23 and (block & can & possible).sum() == 34, 'reference')
    changes = {l+'-'+r: {k: compare(arrays[l+'_within_'+k], arrays[r+'_within_'+k],
                unit['within'], x['data__scene']) for k in ('joint','ordered','proof')} for l,r in DIFF}
    # The same witness pool and matched pairs must be used for all arms.
    use = possible.ravel()[rows['within'][:, 0]]
    require(use.sum() == 369, 'witnessable')
    avail_changes = {l+'-'+r: compare(arrays[l+'_within_joint'][use], arrays[r+'_within_joint'][use],
                     unit['within'][use], x['data__scene']) for l,r in DIFF}
    return dict(arms=result, queued_hits=cross, changes=changes, available=avail_changes,
                requests=1408, actions=352, direct=369, physical_decisions=None), arrays


def main(out, trained, pin, old):
    data, seed = inputs(trained, pin, old)
    report, arrays = score(data)
    dump(out/'done.json', dict(script=digest(__file__), seed=seed, trained=pin,
         old=OLD['c25pairs'+str(seed-2400)], private=f.cf.b.save(out, 'audit', arrays),
         summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
