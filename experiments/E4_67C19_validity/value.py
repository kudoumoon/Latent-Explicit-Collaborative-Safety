"""C19-A. Predict a physical reply, then score its value against a particular decision."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.review_value import adjudicate, inclusion_by_group, opportunity
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import feedback as fb, replay
from experiments.E4_67C18_validity import clearance, renewal, stress

SCORED = '15a9917072fe6f51e27e75d8fdec2f2aa049bf7ac8018f1dccd6abc5e537064d'
OLD = '75d7533251b465d25fb615853a754280914715738f7a746a71e8ac0e84def85b'
ROW = '590ad46b27413f8d26f211f2d6d87f1ae174db67fe7e877ea9149ac5d55eddd7'
FAMILY = np.arange(108)//36
MODES = ('H', 'E', 'RGB', 'opposite_H', 'prior')
BUDGET = (9, 18, 27, 36)


def features(a, pred, old, mode):
    gap = a['gap'].min(2)
    cols = [fb.LENGTH, old == 'PASS', old == 'REJECT', gap, abs(gap),
            np.log1p(a['old'].sum(2))]
    if mode != 'prior':
        cols += [np.log1p(a['low'].sum(2)), pred[mode+'_risk'], pred[mode+'_tile'].max(2)]
    x = np.stack(np.broadcast_arrays(*cols), -1)
    require(x.shape[:-1] == old.shape and np.isfinite(x).all(), 'physical context')
    return x


def fit(x, y):
    known = y != 'UNKNOWN'
    return fb.fit(x, known), fb.fit(x[known], y[known] == 'REJECT')


def apply(params, x):
    return np.stack([fb.logistic(fb.matrix(x, p) @ p[2]) for p in params], -1)


def crossfit(x, reply, groups):
    out = np.empty(reply.shape+(2,))
    for group in np.unique(groups):
        hold = groups == group
        out[hold] = apply(fit(x[~hold], reply[~hold]), x[hold])
    return out


def models(a, pred, old, reply=None, weights=None):
    require((reply is None) != (weights is None), 'fit or apply')
    params, forecasts = {}, {}
    for mode in MODES:
        x = features(a, pred, old, mode)
        if weights is not None:
            w = tuple(tuple(weights[f'{mode}_{i}_{j}'] for j in range(3)) for i in range(2))
            forecasts[mode] = apply(w, x)
            continue
        forecasts[mode] = crossfit(x, reply, FAMILY)
        for group in range(3):
            hold = FAMILY == group
            test = reply.copy()
            test[hold] = np.roll(reply[hold], 1, axis=0)
            require(np.array_equal(forecasts[mode][hold],
                                   apply(fit(x[~hold], test[~hold]), x[hold])), 'fold leakage')
        for i, pack in enumerate(fit(x, reply)):
            for j, value in enumerate(pack):
                params[f'{mode}_{i}_{j}'] = value
    return forecasts, params


def requests(a, pred, old, forecasts, base):
    disagree = (old != 'UNKNOWN') & (a['base'] != 'UNKNOWN') & (old != a['base'])
    gate = clearance.prompts(a, pred)['H'].any((1, 2)).astype(float)
    score = dict(random=np.zeros(len(old)), conflict=disagree.sum((1, 2)),
                 gate=gate, risk=pred['H_risk'].sum((1, 2)),
                 old_H=renewal.conflict(old, pred['H_risk']))
    for mode in ('E', 'H', 'RGB'):
        score['raw_'+mode] = renewal.conflict(base, pred[mode+'_risk'])
    for mode, p in forecasts.items():
        score[mode] = opportunity(base, p[..., 0], p[..., 1]).sum((1, 2))
    return dict(native=gate, **{f'{k}_{n}': inclusion_by_group(x, FAMILY, n)
                               for k, x in score.items() for n in BUDGET})


def plan(a, pred, old, forecasts):
    return {ref+'__'+k: w for ref, base in [('old', old), ('V3', a['base'])]
            for k, w in requests(a, pred, old, forecasts, base).items()}


def branch(old, base, reply):
    return {ref+'__'+tag: state for ref, x in [('old', old), ('V3', base)]
            for tag, state in zip(('skip', 'read'), adjudicate(x, reply,
                                 np.full(base.shape, ref == 'V3')), strict=True)}


def count_by_layout(mask, selection):
    return (mask.sum((1, 2))*selection).reshape(12, 9).sum(1)


def score_ref(y, base, skip, read, plans):
    danger = y == 'PENETRATION'
    gains = dict(fix=danger & (base == 'PASS') & (read == 'REJECT'),
                 recover=~danger & (base == 'REJECT') & (read == 'PASS'),
                 resolve=(base == 'UNKNOWN') & (read != 'UNKNOWN'))
    total = sum(v.astype(int) for v in gains.values()).sum((1, 2))
    table = {}
    layout = {}
    for tag, w in plans.items():
        require(w.shape == (108,) and ((0 <= w) & (w <= 1)).all(), 'row weight')
        g = {k: count_by_layout(v, w) for k, v in gains.items()}
        stats = {k: float(v.sum()) for k, v in g.items()}
        stats['rows'] = float(w.sum())
        for label in d.Y:
            for state in d.OUTCOMES:
                a = count_by_layout((y == label) & (skip == state), 1.-w)
                b = count_by_layout((y == label) & (read == state), w)
                stats[label+'_'+state] = float((a+b).sum())
        require(abs(sum(stats[k+'_'+s] for k in d.Y for s in d.OUTCOMES)-648) < 1e-8,
                'complete outcomes')
        stats['new_harm'] = float(count_by_layout(
            ((base != 'PASS') & (read == 'PASS') & danger)
            | ((base != 'REJECT') & (read == 'REJECT') & ~danger), w).sum())
        table[tag] = stats
        if tag == 'native' or tag.endswith('_18'):
            layout[tag] = {k: v.tolist() for k, v in g.items()}
    upper = {str(n): int(np.sort(total.reshape(3, 36))[:, -n:].sum()) for n in BUDGET}
    return dict(start=clearance.metrics(y, base, base), policies=table, by_layout=layout,
                oracle_total=upper)


def score(y, old, base, reply, pred, forecast, plans, final):
    danger = y == 'PENETRATION'
    known = reply != 'UNKNOWN'
    require(y.shape == (108, 2, 3) and np.isin(y, d.Y).all()
            and not (known & (danger != (reply == 'REJECT'))).any(), 'false physical proof')
    wrong = lambda v: (v != 'UNKNOWN') & (danger != (v == 'REJECT'))
    common = wrong(old) & wrong(base)
    summary = dict(common=int(common.sum()), common_danger=int((danger & common).sum()),
                   common_provable=int((common & known).sum()), risk={}, forecast={})
    for mode, p in forecast.items():
        prob = p[..., 0]*p[..., 1]
        summary['forecast'][mode] = dict(
            brier_known=float(np.mean((p[..., 0]-known)**2)),
            brier_block_reply=float(np.mean((prob-(reply == 'REJECT'))**2)),
            brier_danger=float(np.mean((prob-danger)**2)))
    for m in ('H', 'E', 'RGB', 'opposite_H'):
        risk = pred[m+'_risk']
        summary['risk'][m] = dict(brier=float(np.mean((risk-danger)**2)),
                                   alarm={k: int(((risk >= .5) & (y == k)).sum()) for k in d.Y})
    for ref, v in [('old', old), ('V3', base)]:
        sub = {k.split('__')[1]: w for k, w in plans.items() if k.startswith(ref+'__')}
        summary[ref] = score_ref(y, v, final[ref+'__skip'], final[ref+'__read'], sub)
        summary[ref]['side'] = [dict(missed=int((wrong(v) & danger & mask).sum()),
                                           denied=int((wrong(v) & ~danger & mask).sum()),
                                           unknown=int(((v == 'UNKNOWN') & mask).sum()))
                                for mask in (np.arange(2)[None, :, None] == i for i in range(2))]
    return summary


def labels(folder, pin):
    records = json.loads(_checked(folder/'truth.json', check(folder, pin)['truth']))
    require(len(records) == 108 and all(r['i'] == i and r['group'] == i//9 for i, r in enumerate(records)),
            'labels')
    return np.asarray([r['y'] for r in records])


def main(out, folder, scored, old_run, row_run):
    require(check(scored, SCORED)['source'] == stress.PANEL
            and check(old_run, OLD)['parent'] == check(row_run, ROW)['parent'] == SCORED,
            'C18 alignment')
    a = replay.load(scored, SCORED, 'observed')
    pred = replay.load(scored, SCORED, 'requests')
    old = replay.load(old_run, OLD, 'requests', ('old',))['old']
    response = replay.load(row_run, ROW, 'measurements', ('full',))['full']['response']
    reply = renewal.certify(response, np.full(old.shape, 'UNKNOWN'))
    forecast, weights = models(a, pred, old, reply=reply)
    plans = plan(a, pred, old, forecast)
    data = dict(requests=d.seal(out/'requests.npz', plans),
                forecast=d.seal(out/'forecast.npz', forecast),
                weights=d.seal(out/'weights.npz', weights))
    final = branch(old, a['base'], reply)
    data['decisions'] = d.seal(out/'decisions.npz', final)
    y = labels(folder, stress.PANEL)
    result = score(y, old, a['base'], reply, pred, forecast, plans, final)
    data.update(summary=dump(out/'summary.json', result), panel=stress.PANEL,
                scored=SCORED, prior=OLD, measurement=ROW)
    dump(out/'done.json', data)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
