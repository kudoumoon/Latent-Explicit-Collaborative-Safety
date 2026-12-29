"""C17-D. Separate memory retention leads from a counterfactual opportunity to re-observe."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C5_value.signals import tensor
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d
from . import feedback as fb, intent, transfer as c, evaluate

C = 'ec09731bab70bde3fbe736e07c0fef46422ae696f5fa4ba4ee11782365012acf'
MODES = ('length', 'geometry', 'H')


def self_template(ids, pose, obs, h):
    """Old observation and within-slot local contrast. No refreshed slot."""
    result = []
    for axis, tiles in zip(obs['axes'], ids, strict=True):
        row, col = divmod(int(tiles[0]), 26)
        v, u = np.indices((96, 96))
        v, u = v+32*row, u+32*col
        xyz = d.unproject(u, v, obs['old'][v, u], pose)
        mask = d.support(xyz, axis, d.LENGTHS[-1]).reshape(96, 96)
        w = mask.reshape(6, 16, 6, 16).mean((1, 3))
        region = h[2*row:2*row+6, 2*col:2*col+6]
        result.append(d.template(w, np.stack((region, region))))
    return np.stack(result)


def local(old, gap, h, mode):
    """Only historic support and old gap, never a substitute for present depth."""
    require(mode in MODES and old.shape == gap.shape and old.shape[:-1] == h.shape,
            'prior inputs')
    length = np.broadcast_to(fb.LENGTH, old.shape)
    r, q = [length[..., 0, :]], [length]
    if mode != 'length':
        r.extend([old.sum(-2) > 0, np.log1p(old.sum(-2)), gap.min(-2)])
        q.extend([old > 0, np.log1p(old), gap])
    if mode == 'H':
        b = np.broadcast_to(h[..., None], old.shape)
        r.extend([b[..., 4, :], b.max(-2), b.min(-2)])
        q.extend([b, b*(old > 0)])
    return np.stack(r, -1), np.stack(q, -1)


def training(root, bank):
    panel, hy = (d.Archive(root, k) for k in ('panel', 'hy'))
    records = json.loads(hy.read('index.json'))
    require(records['source'] == panel.pins['index.json'], 'C5 training capture')
    raw = []
    for g in range(24):
        file = f'{7*g:03d}.npz'
        pose = panel.numeric('numeric/'+file, ('rgb', 'camera_cv', 'K_rgb', 't_s'))['camera_cv'][4]
        obs = panel.numeric(file, ('dep', 'old', 'axes', 'loc'))
        p = f'prefix{g:03d}.pt'
        require(all(t['prefix'] == hy.pins[p] for t in records['records'][g*7:g*7+7]),
                'prefix alignment')
        h = tensor(hy.folder/p, hy.pins[p], (2, 30, 52, 2048))[1].float().numpy()
        ids = np.stack([d.slate(k) for k in obs['loc']])
        gap, old = intent.old_features(obs['old'], ids, pose, obs['axes'])
        raw.append((old, gap, self_template(ids, pose, obs, h), ids))
    old, gap, h, ids = [np.repeat(np.stack(z), 7, axis=0) for z in zip(*raw, strict=True)]
    meta = check(bank, intent.BANK)
    schedule = _npz(bank/'schedule.npz', meta['schedule'],
                    ('ids', 'axes', 'pose', 'signature', 'top', 'position'))
    require(np.array_equal(ids, schedule['ids']), 'addresses for supervision')
    replies = _npz(bank/'measurements.npz', meta['measurements'], ('counts',))['counts'] > 0
    weights = {}
    for key in MODES:
        x = local(old, gap, h, key)
        for j, y in enumerate((replies.any(-2), replies)):
            for i, v in enumerate(fb.fit(x[j], y)):
                weights[f'{key}_{j}_{i}'] = v
    return weights


def hidden(panel, hy, phys):
    rows = []
    for i in range(5, 108, 6):
        file = f'{i:03d}.npz'
        obs = c.old_observation(panel.read(file))
        cam = _npz(panel.folder/'numeric'/file, panel.pins['numeric/'+file],
                   ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        pose = cam['camera_cv'][4]
        require(not np.array_equal(pose, cam['camera_cv'][8]) and
                not phys.index['queries'][i]['seen'] and np.array_equal(cam['K_rgb'], d.K),
                'no matched review')
        ids = np.stack([d.slate(k) for k in obs['loc']])
        gap, old = intent.old_features(obs['old'], ids, pose, obs['axes'])
        p = f'{i:03d}.pt'
        require(hy.index['records'][i]['file'] == hy.pins[p], 'H provenance')
        h = tensor(hy.folder/p, hy.pins[p], (4, 30, 52, 2048))[1].float().numpy()
        base = [[q['decision'] for q in arm] for arm in phys.index['queries'][i]['full']]
        rows.append(dict(ids=ids, pose=pose, axes=obs['axes'], base=base, old=old, gap=gap,
                         H=self_template(ids, pose, obs, h),
                         old_digest=hashlib.sha256(obs['old'].tobytes()).hexdigest()))
    return {k: np.stack([z[k] for z in rows]) for k in rows[0]}


def propose(a, weights):
    out = {}
    for name in (*MODES, 'wrong_layout'):
        key = name if name in MODES else 'H'
        h = a['H']
        if name == 'wrong_layout':
            h = np.roll(h.reshape(3, 3, 2, 2, 9), 1, 1).reshape(h.shape)
        x = local(a['old'], a['gap'], h, key)
        state = [[weights[f'{key}_{j}_{i}'] for i in range(3)] for j in range(2)]
        risk, tile = fb.read(state, x)
        proposal = fb.nominate(risk, tile, a['old'], a['base'])
        out.update({name+'_'+k: v for k, v in dict(**proposal, risk=risk, tile=tile).items()})
    out['H_retain'] = out['H_alert'] | a['old'].any(2)
    out['H_source'] = np.take_along_axis(a['ids'], out['H_rank'], axis=-1)
    return out


def sibling(panel, folder, a):
    """Travel to another camera path only after the original outputs have been sealed."""
    meta = check(folder, C)
    names = ('i', 'wide', 'base', 'ids', 'gap', 'old', 'low', 'H', 'RGB', 'axes', 'pose',
             'all_base', 'seen', 'prefix')
    x = _npz(folder/'observed.npz', meta['observed'], names)
    require(np.array_equal(x['i'], np.arange(108).reshape(18, 6)[:, :5].ravel())
            and np.array_equal(x['all_base'][5::6], a['base']), 'C sibling order')
    for field in ('ids', 'pose', 'axes', 'old', 'gap'):
        require(np.array_equal(x[field], np.repeat(a[field], 5, 0)), 'sibling '+field)
    for i in x['i']:
        prev = c.old_observation(panel.read(f'{i:03d}.npz'))['old']
        require(hashlib.sha256(prev.tobytes()).hexdigest() == a['old_digest'][i//6],
                'sibling old frame')
    return _npz(folder/'replies.npz', meta['replies'], ('counts',))['counts'].reshape(
        18, 5, 2, 9, 3)


def decomposition(risk, y):
    rate = y.mean(1)
    floor = float((rate*(1-rate)).mean())
    excess = float(((rate-risk)**2).mean())
    brier = float(((y-risk[:, None])**2).mean())
    require(abs(floor+excess-brier) < 1e-12, 'Brier identity')
    return dict(brier=brier, floor=floor, excess=excess)


def assess(a, q, y, bank):
    base = np.broadcast_to(a['base'][:, None], y.shape)
    danger = y == 'PENETRATION'
    old = np.broadcast_to(a['old'].any(2)[:, None], y.shape)
    require(np.array_equal(danger[:, 0], old[:, 0]) and danger.sum() == 192
            and (danger.sum(1) == 4).sum() == 48, 'old vs static')
    pair = np.stack([danger[:, 0], np.stack([danger[:, 1, 0], danger[:, 2, 1]], 1)], 1)
    report = dict(no_refresh=d.counts(y, base, base),
                  trust_old=d.counts(y, base, np.where(old, 'REJECT', base)))
    result = {}
    for name in (*MODES, 'wrong_layout'):
        p = q[name+'_risk']
        mid = p[..., 1].reshape(3, 3, 2, 2)
        ranks = evaluate.signs(mid[:, :1]-mid[:, 1:])
        rec = dict(five=decomposition(p, danger), two=decomposition(p, pair), mid=ranks,
                   thresholds=evaluate.quality(np.broadcast_to(p[:, None], y.shape), y),
                   static=evaluate.quality(p, y[:, 0]), requests=int(q[name+'_request'].sum()),
                   risk_alerts=int(q[name+'_alert'].sum()))
        report[name] = rec
        result[name] = q[name+'_rank'], q[name+'_request']
    for key, k in [('centre', np.full_like(q['H_rank'], 4)), ('max_old', a['old'].argmax(2)),
                   ('min_gap', a['gap'].argmin(2))]:
        result[key] = k, q['H_request']
    outcomes, raw = {}, {}
    for name, (rank, request) in result.items():
        hist = np.take_along_axis(a['old'], rank[:, :, None], 2).squeeze(2) > 0
        pick = np.broadcast_to(rank[:, None, :, None, :], (*y.shape[:3], 1, 3))
        proof = np.take_along_axis(bank, pick, 3).squeeze(3) > 0
        check_mask = np.broadcast_to(request[:, None], y.shape)
        revised = fb.certify(base, check_mask, proof, np.ones_like(proof))
        outcomes[name] = dict(requests=int(request.sum()), history_hit=int(hist.sum()),
                              possible_hit=int((danger & proof).sum()),
                              **d.counts(y, base, revised))
        raw[name] = revised
    report['if_refreshed'] = outcomes
    report['retained_actions'] = int(q['H_retain'].sum())
    return report, raw


def main(out, root, bank, folder):
    import torch
    torch.set_num_threads(1)
    w = training(root, bank)
    fit = d.seal(out/'weights.npz', w)
    panel, hy, phys = (c.Archive(root, k) for k in ('s67c4scene1', 's67c4gpu1', 's67c4phys1'))
    a = hidden(panel, hy, phys)
    observed = d.seal(out/'observed.npz', a)
    q = propose(a, _npz(out/'weights.npz', fit, w))
    requests = d.seal(out/'requests.npz', q)
    responses = sibling(panel, folder, a)
    replies = d.seal(out/'siblings.npz', dict(counts=responses))
    truth = json.loads(panel.read('truth.json'))
    require(len(truth) == 180 and all(
        r['group'] == j//10 and r['seen'] == (j%10 < 5)
        and r['state'] == c.fixtures.STATES[j%5] and r['i'] == 6*(j//10)+min(j%10, 5)
        for j, r in enumerate(truth)), 'event order')
    worlds = np.array([r['truth'] for r in truth]).reshape(18, 10, 2, 3)
    require(np.array_equal(worlds[:, :5], worlds[:, 5:]), 'paired world')
    report, raw = assess(a, q, worlds[:, 5:], responses)
    private = d.seal(out/'private.npz', dict(**raw, worlds=worlds))
    dump(out/'done.json', dict(archive=C, bank=intent.BANK, observed=observed,
                               requests=requests, weights=fit, siblings=replies, private=private,
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
