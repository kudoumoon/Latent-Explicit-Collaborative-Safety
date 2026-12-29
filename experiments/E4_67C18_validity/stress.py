"""C18-E3. Frozen C17 readouts on an unseen set of controlled layout prefixes."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from wms.safemove import require
from experiments.E4_67C5_value.signals import tensor
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import transfer, intent, replay, feedback, mechanism
from . import ray

PANEL = 'd77cc204df6908c0da27935ac323e2654dafeb8500eae02a615b5696e4d1a061'


def inputs(folder):
    m = check(folder, PANEL)
    cam, records = (json.loads(_checked(folder/(k+'.json'), m[k])) for k in ('index', 'v3'))
    require(len(cam) == len(records) == 108, 'panel size')
    return m, cam, records


def observed(folder, hy, pin):
    m, index, records = inputs(folder)
    g = check(hy, pin)
    h = json.loads(_checked(hy/'index.json', g['index']))
    require(g['source'] == PANEL and h['source'] == m['index']
            and len(h['records']) == 108, 'backbone')
    items, cues = [], []
    for i, (camera, obs, token) in enumerate(zip(index, records, h['records'], strict=True)):
        name = f'{i:03d}.npz'
        require(obs['i'] == i, 'order')
        cam = _npz(folder/'numeric'/name, camera['file'], ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        data = _npz(folder/name, obs['obs'], ('dep', 'old', 'axes', 'loc'))
        state = tensor(hy/f'{i:03d}.pt', token['file'], (4, 30, 52, 2048))
        item = transfer.evidence(cam, data, state[1:3].float().numpy())
        base = [[q['decision'] for q in arm] for arm in obs['query']]
        require(np.isin(base, d.OUTCOMES).all(), 'V3 choice')
        items.append(dict(**item, base=np.asarray(base)))
        cues.append(ray.cues(cam, data))
    return {k: np.stack([x[k] for x in items]) for k in items[0]}, np.stack(cues)


def frozen(a, parent):
    weights = replay.load(parent, mechanism.RECEIPTS['C'], 'weights')
    pred = {}
    for name in transfer.MODES:
        params = tuple(tuple(weights[f'{name}_{k}_{i}'] for i in range(3))
                       for k in ('risk', 'tile'))
        risk, tile = feedback.read(params, intent.design(a, name))
        r = feedback.nominate(risk, tile, a['old'], a['base'])
        pred.update({name+'_'+k: v for k, v in dict(risk=risk, tile=tile, **r).items()})
    return pred


def replies(folder, a):
    _, _, rows = inputs(folder)
    result = []
    for i, r in enumerate(rows):
        depth = _npz(folder/f'new{i:03d}.npz', r['audit'], ('fresh',))['fresh']
        require(depth.shape == (480, 832) and np.isfinite(depth).all() and depth.min() > 0,
                'review panel')
        result.append(intent.old_features(depth, a['ids'][i], a['pose'][i], a['axes'][i])[1])
    return np.stack(result)


def pairs(delta, truth):
    mask = truth != 0
    margin = (delta*truth)[mask]
    return dict(pairs=len(margin), win=int((margin > 0).sum()), tie=int((margin == 0).sum()))


def decisions(base, pred, plan, proof):
    measured = {}
    for prefix, selection in [('single_', pred), ('extra_', plan)]:
        for key in selection:
            if not key.endswith('_request'):
                continue
            name = key[:-8]
            hit = np.take_along_axis(proof, selection[name+'_rank'][:, :, None], 2).squeeze(2) > 0
            measured[prefix+name] = feedback.certify(base, selection[key], hit, np.ones_like(hit))
    return measured


def evaluate(a, pred, result, y, locked):
    danger = y == 'PENETRATION'
    scope = result > 0
    stats = {}
    base = a['base']
    for name in transfer.MODES:
        risk, alert, req, rank = (pred[name+'_'+k] for k in ('risk', 'alert', 'request', 'rank'))
        hit = np.take_along_axis(scope, rank[:, :, None], 2).squeeze(2)
        final = feedback.certify(base, req, hit, np.ones_like(hit))
        require(np.array_equal(final, locked['single_'+name]), 'unsealed decision')
        r, target = (x.reshape(12, 9, 2, 3) for x in (risk, danger.astype(int)))
        stats[name] = dict(brier=float(((risk-danger)**2).mean()),
                           alarm={v: int((alert & (y == v)).sum()) for v in d.Y},
                           first=int((danger & hit).sum()),
                           first_on_missed=int((danger & hit & (base == 'PASS')).sum()),
                           first_by_layout=(danger & hit).reshape(12, -1).sum(1).tolist(),
                           queries=int(req.sum()),
                           same_command=pairs(r[:, 1:]-r[:, :1], target[:, 1:]-target[:, :1]),
                           same_history=pairs(np.diff(r, axis=2), np.diff(target, axis=2)),
                           **d.counts(y, base, final))
    return stats


def main(out, folder, hy, pin, parent):
    torch.set_num_threads(1)
    a, counts = observed(folder, hy, pin)
    observed_pin = d.seal(out/'observed.npz', dict(**a, changes=counts))
    pred = frozen(a, parent)
    rows = {k: pred['H_'+k] for k in ('request', 'rank')}
    policies = replay.policies(a, rows)
    plan = ray.policies(a, dict(**rows, **{'policy_'+k: v for k, v in policies.items()}), counts)
    proposal = d.seal(out/'requests.npz', {**pred, **{'extra_'+k: v for k, v in plan.items()}})
    proof = replies(folder, a)
    second = d.seal(out/'replies.npz', dict(counts=proof))
    locked = decisions(a['base'], pred, plan, proof)
    require(len(locked) == len(transfer.MODES)+len(plan)//2, 'strategy set')
    choice = d.seal(out/'decisions.npz', locked)
    truth = json.loads(_checked(folder/'truth.json', check(folder, PANEL)['truth']))
    require([x['i'] for x in truth] == list(range(108)), 'join')
    y = np.array([x['y'] for x in truth])
    events = np.array([x['event'] for x in truth])
    family = np.array([x['family'] for x in truth])
    stats = evaluate(a, pred, proof, y, locked)
    report, verdicts = ray.score(a, plan, counts, proof, y, family, events)
    require(all(np.array_equal(locked['extra_'+name], value)
                for name, value in verdicts.items()) and digest(out/'decisions.npz') == choice,
            'changed extra verdict')
    supported = proof.any(2)
    require(not (supported & (y != 'PENETRATION')).any(), 'measurement contradicts physical truth')
    baseline = d.counts(y, a['base'], a['base'])
    groups = {}
    for k in np.unique(events):
        keep = events == k
        groups[k] = {name: d.counts(y[keep], a['base'][keep], v[keep])
                     for name, v in {'V3': a['base'], **verdicts}.items()}
    summary = dict(truth={v: int((y == v).sum()) for v in d.Y}, supported=int(supported.sum()),
                   reachable_missed=int((supported & (a['base'] == 'PASS')).sum()),
                   V3=baseline, readouts=stats, by_event=groups, **report)
    dump(out/'done.json', dict(source=PANEL, hy=pin, weights=mechanism.RECEIPTS['C'],
                               observed=observed_pin, requests=proposal, replies=second, decisions=choice,
                               private=d.seal(out/'private.npz', dict(y=y, events=events, **verdicts)),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]))
