"""C19-D3. Transfer review utility and address selection without target-side fitting."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from wms.safemove import require
from experiments.E4_67C5_value.signals import tensor
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import intent, replay, transfer, feedback as fb
from experiments.E4_67C18_validity import clearance, renewal, stress
from . import adapter, bridge, residual, value

LEARN = 'f3b74db923689ff3aeb59fcab2368c62a1a0d10ce2ff44f85965ba2a71ca53ea'
ADDRESS = '20e4328468ff814919f12f69b0bb6682f53b8b861cdc0e7681cb312cbeb90be3'
INPUT = '4cf382ee1735d3c4e1f6763e62e9e6847ccfa424815cad54d39bb65420f5378a'


def coarse(depth, valid, pose, axes, ids):
    v, u = np.nonzero(valid)
    x = d.unproject((u+.5)*832/80-.5, (v+.5)*480/60-.5, depth[v, u], pose)
    tile = (v*8+4)//32*26 + np.floor((u+.5)*832/80/32).astype(int)
    return np.array([[np.bincount(tile[d.support(x, axis, length)], minlength=390)[seq]
                      for length in d.LENGTHS] for axis, seq in zip(axes, ids, strict=True)]).transpose(0, 2, 1)


def certify(image, axes):
    return [[clearance.assess(clearance.SENSORS['full'], image[239], axis, length)[0]
             for length in d.LENGTHS] for axis in axes]


def inputs(folder, adapted, hy, pin):
    m = check(folder, adapter.INPUT)
    idx = json.loads(_checked(folder/'index.json', m['index']))
    records = json.loads(_checked(folder/'v3.json', m['v3']))
    b = check(adapted, INPUT)
    numeric = json.loads(_checked(adapted/'index.json', b['index']))
    model = check(hy, pin)
    h = json.loads(_checked(hy/'index.json', model['index']))
    require(b['source'] == adapter.INPUT and model['source'] == INPUT
            and h['source'] == b['index'] and len(records) == 108, 'source')
    rows, old = [], []
    for i, (rec, before, after, tok) in enumerate(zip(records, idx, numeric, h['records'], strict=True)):
        name = f'{i:03d}.npz'
        require(rec['i'] == i and adapter.adapt(before) == after, 'numeric contract')
        cam = _npz(folder/'numeric'/name, before['file'], ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        obs = _npz(folder/name, rec['obs'], ('dep', 'old', 'axes', 'loc'))
        pose, axes = cam['camera_cv'][8], obs['axes']
        expected = [[1., 0., 0., 0.], [0., 0., 1., -.3], [0., -1., 0., 1.], [0., 0., 0., 1.]]
        require(np.array_equal(cam['K_rgb'], d.K) and np.allclose(pose, expected, atol=1e-10, rtol=0.),
                'camera calibration')
        old.append(certify(obs['old'], axes))
        state = tensor(hy/name.replace('.npz', '.pt'), tok['file'], (4, 30, 52, 2048))
        features = transfer.evidence(cam, obs, state[1:3].float().numpy())
        full = features.pop('low')
        for k, phase in bridge.PHASES.items():
            mask = bridge.visibility(phase)[8]
            masked = np.where(mask, obs['dep'][8], np.nan)
            low = coarse(masked, mask, pose, axes, features['ids'])
            require(np.array_equal(low, coarse(np.where(mask, masked, .11), mask, pose,
                                                axes, features['ids'])), 'sensor visibility')
            if phase is None:
                require(np.array_equal(low, full), 'C17 coarse')
            features[k+'_low'] = low
            features[k+'_base'] = np.asarray(rec['decisions'][k])
        rows.append(features)
    a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    return a, renewal.certify(np.asarray(old), np.full((108, 2, 3), 'UNKNOWN')), records


def prepare(out, a, old, weights, params, parent, receipts):
    bank = {}
    for name in bridge.PHASES:
        x = {k: a[k] for k in ('axes', 'ids', 'pose', 'gap', 'old', 'H', 'RGB')}
        x.update(low=a[name+'_low'], base=a[name+'_base'])
        pred = stress.frozen(x, parent)
        forecast, _ = value.models(x, pred, old, weights=weights)
        plans = value.plan(x, pred, old, forecast)
        address = residual.nominate(x, params, pred['H_rank'], pred['H_request'])
        if name != 'full':
            for m in residual.methods(address):
                if m != 'C17_H':
                    require(np.array_equal(address[m], bank['full'][-1][m]), 'phase blind address')
                if m+'_scores' in address:
                    require(np.array_equal(address[m+'_scores'], bank['full'][-1][m+'_scores']),
                            'phase blind scores')
        bank[name] = x, pred, forecast, plans, address
        for stage, arrays in zip(('pred', 'forecast', 'plans', 'address'), bank[name][1:], strict=True):
            key = name+'_'+stage
            receipts[key] = d.seal(out/(key+'.npz'), arrays)
    return bank


def measure(folder, records, a):
    lines, tiles = [], []
    for i, record in enumerate(records):
        image = _npz(folder/f'new{i:03d}.npz', record['audit'], ('fresh',))['fresh']
        lines.append(certify(image, a['axes'][i]))
        tiles.append(intent.old_features(image, a['ids'][i], a['pose'][i], a['axes'][i])[1])
    return renewal.certify(np.asarray(lines), np.full((108, 2, 3), 'UNKNOWN')), np.stack(tiles)


def main(out, folder, adapted, hy, pin, parent, train, address):
    torch.set_num_threads(1)
    weights = replay.load(train, LEARN, 'weights')
    params = replay.load(address, ADDRESS, 'weights')
    a, old, records = inputs(folder, adapted, hy, pin)
    receipts = dict(observed=d.seal(out/'observed.npz', dict(**a, certificate=old)))
    bank = prepare(out, a, old, weights, params, parent, receipts)
    reply, counts = measure(folder, records, a)
    receipts['measurement'] = d.seal(out/'measurement.npz', dict(reply=reply, counts=counts))
    frozen = {}
    for k, (x, pred, _, _, q) in bank.items():
        final = value.branch(old, x['base'], reply)
        first, acts = residual.review(q, counts)
        acts['original'] = fb.certify(x['base'], q['original'], first['C17_H'],
                                      np.ones_like(q['original']))
        frozen[k] = final, first, acts
        receipts[k+'_final'] = d.seal(out/(k+'_final.npz'), {**final, **acts})
    y = value.labels(folder, adapter.INPUT)
    require(not (counts.any(2) & (y != 'PENETRATION')).any(), 'invalid block proof')
    results = {}
    for k, (x, pred, forecast, plans, q) in bank.items():
        final, first, acts = frozen[k]
        r = value.score(y, old, x['base'], reply, pred, forecast, plans, final)
        eligible = q['request'] & first['available']
        full = bank['full'][-1]
        common = q['request'] & full['request']
        extra = q['request'] & ~full['request']
        r['block'] = dict(
            common_requests=int(common.sum()), extra_requests=int(extra.sum()),
            common_provable=int((common & first['available']).sum()),
            extra_provable=int((extra & first['available']).sum()),
            random_hits=float((counts > 0).mean(2)[q['empty']].sum()),
            extra_hits={m: int((extra & first[m]).sum()) for m in residual.methods(q)},
            intersection=residual.opportunity(q['empty'], q['prior'], x['base'] == 'PASS',
                                              first['available'], q['original']),
            requested=int(q['request'].sum()), original_requested=int(q['original'].sum()),
            missed=int((q['empty'] & (y == 'PENETRATION')).sum()),
            first={m: int((q['empty'] & first[m]).sum()) for m in residual.methods(q)},
            new={m: int((eligible & ~q['original'] & first[m]).sum()) for m in residual.methods(q)},
            table={m: clearance.metrics(y, x['base'], v) for m, v in acts.items()})
        results[k] = r
    dump(out/'done.json', dict(panel=adapter.INPUT, adapted=INPUT, hy=pin,
                               learned=LEARN, address=ADDRESS, **receipts,
                               summary=dump(out/'summary.json', results)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5], *map(Path, sys.argv[6:]))
