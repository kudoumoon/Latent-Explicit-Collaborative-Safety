"""C14-L. Test source-specific pairing at fixed geometric motion and budget."""
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability import scoring as s
from . import affinity, link, transport, outcomes, overlap, binding

C = '6559b4343c48996e48fbd397d687abf0b192b0173623f80625593ccf4bb4256b'
D = 'dd09e07a16b15a6c9cf1e316f7d7a1346a624882ed8ce08053bb84f9f614e52e'
F = '35004eef8cd304b8923d3757fce40768ebe15fdb9bf9740e19b5d7825a4893b4'
FIXED = ('fixed_shift', 'fixed_shuffle', 'fixed_geo')
NAMES = (*affinity.METHODS, 'delta', *FIXED)
SIZES = (1, 4, 12)


def pair(q, g):
    require(q.shape == (len(g), 144) and g.shape[2] == 144, 'axes')
    raw = q[:, None]*g
    mean = np.repeat(q.reshape(len(q), 12, 12).mean(-1), 12, axis=-1)
    expected = mean[:, None]*g
    return raw, expected


def closest(f):
    # broadcast_arrays returns the four context columns AND closest itself.
    require(f.shape[-1] == 13, 'link geometry schema')
    g = f[..., 7:11].max(-1)
    require((g > 0).all() and (g <= 1).all() and np.array_equal(g, f[..., 4])
            and np.array_equal(g**2, f[..., 5]), 'proximity')
    return g


def blind(out, bank, prediction, blind_replay):
    reg = check(prediction, C)
    n = transport.TRAIN
    x = {k: v[n:] for k, v in transport.read_bank(bank, reg['bank']).items()}
    p = _npz(prediction/'pred.npz', reg['pred'], affinity.METHODS)
    q = {k: v[n:, :, 10] for k, v in p.items()}
    q['delta'] = q['H']-q['geo']
    fm = check(blind_replay, F)
    require(fm['names'][:4] == ['H', 'shift', 'shuffle', 'geo'], 'frozen comparator order')
    f1 = binding.load_fields(blind_replay/'replay.npz', fm['data'], ['motion', 'ids', 'actions'])
    require(np.array_equal(f1['motion'][0, ..., 10], q['H'])
            and np.array_equal(x['id'], f1['ids']) and np.array_equal(x['actions'], f1['actions']),
            'F1 registration')
    for i, key in enumerate(FIXED):
        q[key] = f1['motion'][i+1, ..., 10]
    f = np.stack([link.features(x, i, 'geo', z) for i, z in enumerate(p['geo'][n:])])
    require(x['valid'].all(), 'valid nominations')
    g = closest(f)
    scores = {'g': g.mean(2)}
    for k, v in q.items():
        actual, expected = pair(v, g)
        scores[k+'_support'] = np.broadcast_to(v.mean(-1, keepdims=True), g.shape[:2])
        # Joint rotation preserves every contribution after undoing the renaming.
        for j in range(12):
            alt, null = pair(binding.rotate(v, j), g)
            simultaneous, _ = pair(binding.rotate(v, j), binding.rotate(g, j))
            require(np.array_equal(binding.rotate(simultaneous, -j), actual)
                    and np.allclose(expected, null, atol=1.e-14, rtol=1.e-13), 'equivariance')
            scores[f'{k}_{j}'] = alt.mean(-1)
        scores[k+'_null'] = expected.mean(-1)
        scores[k+'_cov'] = scores[k+'_0']-scores[k+'_null']
        require(np.allclose(np.mean([scores[f'{k}_{j}'] for j in range(12)], axis=0),
                            scores[k+'_null'], atol=1.e-14, rtol=1.e-13), 'permutation mean')
    require(all(np.isfinite(z).all() for z in scores.values()), 'finite scalar')
    with (out/'sealed.npz').open('xb') as f:
        np.savez_compressed(f, **scores, g_cell=g, ids=x['id'], actions=x['actions'],
                            **{'q_'+k: q[k] for k in NAMES})
    dump(out/'done.json', dict(prediction=C, fixed=F, data=digest(out/'sealed.npz'), names=list(scores)))


def order(z, data, rows, rect, levels):
    results, flags, rates = {}, {}, {}
    for name in ('main', 'within', 'across'):
        if name == 'main':
            t = s._scores(z.ravel()[data['ix']], rect, False, False)[0]
            flag = t['primary']
        else:
            t = s.pair_outcomes(z.ravel()[rows[name]])
            flag = t['ordered']
        require(len(flag) == len(rows[name]), 'pairs')
        results[name] = dict(ordered=int(flag.sum()), ties=int(t['tie'].sum()), n=len(flag))
        rates[name] = s.by_scene([flag], levels[name], data['scene'])[1][:, 0]
        flags[name] = flag
    results.update(s.statistics(rates)[0])
    return results, (rates, flags)


def score(out, forecast, pin, scored, rank, table, clock):
    m, d = check(forecast, pin), check(scored, D)
    r = check(rank, d['forecast'])
    require(r['fit'] == m['prediction'] == C, 'C and D')
    slate = _npz(rank/'scores.npz', r['data'], ('ids', 'actions', 'rank', 'risk'))
    x = _npz(forecast/'sealed.npz', m['data'], m['names']+['ids', 'actions', 'g_cell']
             + ['q_'+k for k in NAMES])
    a = overlap.private(scored, d, ['ids', 'proof', 'unit', 'mask__BLOCK', 'mask__absent', 'mask__proposed', 'mask__matched', 'ix'])
    data, _, rows, rect = s.cohort(table, clock)
    require(np.array_equal(data['ix'], a['ix']) and np.array_equal(a['ids'], x['ids'])
            and all(np.array_equal(x[key], slate[key]) for key in ('ids', 'actions')), 'registration')
    levels = s.levels(data['ix'], data['scene'], rows)
    reports, states, hit, first = {}, {}, {}, {}
    for k in m['names']:
        reports[k], states[k] = order(x[k], data, rows, rect, levels)
    for k in NAMES:
        for suffix in ('_0', '_cov'):
            key = k+suffix
            refs = [k+'_null', 'g', 'geo'+suffix]
            if k == 'H':
                refs.extend(j+suffix for j in ('shift', 'shuffle', 'Z', 'rgb', *FIXED))
                if suffix == '_0':
                    refs.extend(f'H_{j}' for j in range(1, 12))
            reports[key]['vs'] = {j: s.paired(*states[key], states[j]) for j in refs if key != j}
    cells = {'g': x['g_cell']}
    for k in NAMES:
        q = x['q_'+k]
        raw, expected = pair(q, cells['g'])
        cells[k+'_support'] = np.broadcast_to(q[:, None], raw.shape)
        cells[k+'_null'] = expected
        cells[k+'_cov'] = raw-expected
        for j in range(12):
            cells[f'{k}_{j}'] = binding.rotate(q, j)[:, None]*cells['g']
    for k, value in cells.items():
        require(np.allclose(value.mean(-1), x[k], atol=1.e-14, rtol=1.e-13), 'frozen score')
        first[k] = outcomes.first_hit(value, a['proof'])
        require(np.array_equal(first[k] > 0, a['proof'].any(-1)), 'coverage')
        hit[k] = {}
        top = np.sort(-value, axis=-1)
        for size in SIZES:
            ok = binding.hit(first[k], size)
            hit[k][str(size)] = {tag: outcomes.metrics(ok, a['mask__'+tag], a['unit'], data['scene'])
                                 for tag in ('BLOCK', 'absent', 'matched', 'proposed')}
            hit[k][str(size)]['ties'] = int((a['mask__BLOCK'] & (top[..., size-1] == top[..., size])).sum())
    for k in ('H_0', 'H_cov'):
        suf = k[1:]
        for size in SIZES:
            hit[k][str(size)]['vs'] = {
                j: outcomes.compare(binding.hit(first[k], size), binding.hit(first[j], size),
                                    a['mask__BLOCK'], a['unit'], data['scene'])
                for j in ('g', 'H_null', 'geo'+suf, 'shift'+suf, 'shuffle'+suf, 'Z'+suf, 'rgb'+suf)}
    negatives = {k: int((x['q_'+k] < 0).sum()) for k in NAMES}
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **first)
    dump(out/'done.json', dict(prediction=pin, scoring=D, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', dict(order=reports, hits=hit,
                                                                     negative=negatives))))


if __name__ == '__main__':
    if sys.argv[1] == 'blind':
        blind(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == 'score':
        score(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[2:])))
    else:
        raise ValueError('mode')
