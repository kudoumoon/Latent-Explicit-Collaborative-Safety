"""C17-A. Physical feedback training on five families, offline scoring on the sixth."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d, exchange as f, scope
from . import feedback as fb

BANK = 'c75339eb409f35ad1e70fd5f0a3377133350e0833aae0eb48e0b836e279f1865'
FOLD = np.arange(d.N)//28


def old_features(image, ids, pose, axes):
    old = [[read_tile(image, k, pose, axis) for k in seq]
           for seq, axis in zip(ids, axes, strict=True)]
    return tuple(np.array([[r[k] for r in row] for row in old]) for k in ('gap', 'count'))


def inputs(panel, transfer):
    m = check(transfer, scope.TRANSFER)
    require(m['script'] == digest(f.__file__) and m['controlled'] == digest(d.__file__),
            'F provenance')
    a = _npz(transfer/'addresses.npz', m['addresses'],
             ('side', 'base', 'gaps', 'axes', 'pose', 'prefix', 'common', 'z_old', 'ids',
              'coarse', 'affinity', 'weights', 'donors', 'picks', 'scores', 'changed'))
    gaps, counts = [], []
    for i in range(d.N):
        x = panel.numeric(f'{i:03d}.npz', ('dep', 'old', 'axes', 'loc'))
        require(np.array_equal(x['loc'], a['ids'][i, :, 4])
                and np.array_equal(x['axes'], a['axes'][i]), 'old anchor alignment')
        g, c = old_features(x['old'], a['ids'][i], a['pose'][i], x['axes'])
        gaps.append(g)
        counts.append(c)
    require(len(set(a['prefix'])) == 24 and all(
        len(set(q)) == 1 for q in a['prefix'].reshape(-1, 7)), 'family block')
    return dict(base=a['base'], ids=a['ids'], wide=a['side'], old=np.stack(counts),
                gap=np.stack(gaps), low=a['coarse'][:, :, 0], H=a['affinity'][:, :, 2],
                Z=a['affinity'][:, :, 1], RGB=a['scores'][:, :, 0],
                c16=a['picks'][:, 0, f.METHODS.index('rgb_delta')])


def design(a, mode):
    require(mode in fb.MODES, 'unknown modality')
    visual = a['H'][:, ::-1] if mode == 'opposite_H' else a.get(mode)
    return fb.features(a['gap'], a['old'], a['low'], visual, mode == 'action')


def fold_read(train_x, replies, test_x):
    require(replies.shape == train_x[1].shape[:-1], 'feedback')
    states = (fb.fit(train_x[0], replies.any(-2)), fb.fit(train_x[1], replies))
    return fb.read(states, test_x), states


def learn(a, feedback):
    results, params = {}, {}
    require(feedback.dtype == bool and feedback.shape == (168, 2, 9, 3)
            and (np.diff(feedback.astype(int), axis=-1) >= 0).all(), 'physical feedback')
    for name in fb.MODES:
        x = design(a, name)
        risk, tile = np.empty((168, 2, 3)), np.empty(feedback.shape)
        for k in range(6):
            tr, te = FOLD != k, FOLD == k
            (risk[te], tile[te]), states = fold_read(
                tuple(z[tr] for z in x), feedback[tr], tuple(z[te] for z in x))
            for j, state in enumerate(states):
                for b, value in enumerate(state):
                    params[f'{name}_{k}_{j}_{b}'] = value
        results[name] = dict(risk=risk, tile=tile, **fb.nominate(risk, tile, a['old'], a['base']))
    return results, params


def queue(a, r):
    """Offline six-candidate re-use audit. Zero-value ties still cost a query."""
    passed = a['base'] == 'PASS'
    idx = np.arange(len(passed))
    wide = a['wide']
    assertive = (r['H']['risk']*passed).sum(-1)
    conflicts = r['H']['conflict'].sum(-1)
    c16 = a['ids'][idx, wide] == a['c16'][:, None]
    require((c16.sum(-1) == 1).all(), 'RGB baseline lookup')
    q = {}
    for key, result in r.items():
        if key == 'action':
            continue
        value = (result['tile']*passed[:, :, None]).sum(-1)
        score = value.max(-1)
        s = score.argmax(1)
        k = value.argmax(2)
        q[key] = np.stack((s, k[idx, s], score[idx, s]), -1)
        if key == 'H':
            for tag, side, priority in [('wide', wide, score), ('warn', assertive.argmax(1), assertive),
                                        ('old', conflicts.argmax(1), conflicts)]:
                for which, tile in [('anchor', np.full(d.N, 4)), ('H', k[idx, side])]:
                    q[tag+'_'+which] = np.stack((side, tile, priority[idx, side]), -1)
    q['C16_RGB'] = np.stack((wide, c16.argmax(-1), conflicts[idx, wide]), -1)
    return q


def replay(a, outputs, batch, counts):
    """Look up only designated indices for each counterfactual policy, after sealing."""
    passed = a['base'] == 'PASS'
    single, multi = {}, {}
    for k, row in outputs.items():
        proof = np.take_along_axis(counts, row['rank'][:, :, None], axis=2).squeeze(2) > 0
        single[k] = proof
    idx = np.arange(d.N)
    for k, query in batch.items():
        s, tile = query[:, :2].astype(int).T
        match = np.zeros_like(passed)
        match[idx, s] = counts[idx, s, tile] > 0
        multi[k] = match
    return single, multi


def label(root, a):
    rows = json.loads(d.Archive(root, 'geo').read('labels.json'))
    ref = json.loads(d.Archive(root, 'audit').read('dynamic.json'))['visible']
    y = np.array([r['truth'] for r in rows])
    events = np.array([r['event'] for r in rows])
    require(np.array_equal([r['group'] for r in rows], np.arange(d.N)//7)
            and np.array_equal([r['decisions']['V3'] for r in ref], a['base'].ravel())
            and np.array_equal([r['truth'] for r in ref], y.ravel())
            and np.isin(y, d.Y).all(), 'label alignment')
    return y, events


def main(out, root, transfer, bounds):
    from .evaluate import summarize

    a = inputs(d.Archive(root, 'panel'), transfer)
    obs = d.seal(out/'observed.npz', a)
    m = check(bounds, BANK)
    schedule = _npz(bounds/'schedule.npz', m['schedule'],
                    ('ids', 'axes', 'pose', 'signature', 'top', 'position'))
    require(np.array_equal(schedule['ids'], a['ids']), 'training bank addresses')
    counts = _npz(bounds/'measurements.npz', m['measurements'], ('counts',))['counts']
    r, params = learn(a, counts > 0)
    q = queue(a, r)
    weights = d.seal(out/'weights.npz', params)
    requests = d.seal(out/'requests.npz', {
        **{k+'_'+n: v for k, vals in r.items() for n, v in vals.items()}, **q})
    single, multi = replay(a, r, q, counts)
    reply = d.seal(out/'replies.npz', {**{'single_'+k: v for k, v in single.items()}, **multi})
    y, events = label(root, a)
    data, verdicts = summarize(a, r, q, single, multi, y, events, counts > 0)
    private = d.seal(out/'private.npz', dict(truth=y, event=events, **verdicts))
    dump(out/'done.json', dict(transfer=scope.TRANSFER, bank=BANK, parents=d.RUNS,
                               observed=obs, weights=weights, requests=requests, replies=reply,
                               private=private, summary=dump(out/'summary.json', data)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
