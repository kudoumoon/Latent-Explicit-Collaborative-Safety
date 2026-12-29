"""C24-D. Fold-excluded probability and review yield estimates."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C16_value import decision, score
from wms.safemove import require
from .dynamic import train, inputs, b, s

A = "49b81599d272ddc28d0c286b4c71914550b763544b772c12d7ab51bbbbb44959"


def features(r, z, idx):
    selected = np.take_along_axis(z, idx, -1)
    return np.stack((r, selected[..., 0], selected.mean(-1), selected.std(-1)), -1)


def fit(x, y, monotone):
    mu, sd = x.mean(0), x.std(0)
    require((sd > 0).all() and np.isfinite(x).all() and np.unique(y).tolist() == [0, 1], 'fit')
    mat = np.column_stack((np.ones(len(x)), (x-mu)/sd))
    def loss(w):
        z = mat @ w
        val = (np.logaddexp(0., z)-y*z).sum()+.5*(w[1:] @ w[1:])
        return val, mat.T @ (expit(z)-y)+np.r_[0., w[1:]]
    bounds = [(None, None)]*mat.shape[1]
    if monotone:
        bounds[1] = (1.e-6, None)
    result = minimize(loss, np.zeros(len(bounds)), jac=True, method="L-BFGS-B", bounds=bounds,
                      options=dict(gtol=1.e-8, ftol=1.e-14, maxiter=500))
    grad = result.jac.copy()
    if monotone and result.x[1] == 1.e-6:
        grad[1] = min(0., grad[1])
    require(result.success and np.max(abs(grad)) < .001, str(result))
    slope = result.x[1:]/sd
    return np.r_[result.x[0]-mu @ slope, slope], dict(n=len(y), positives=int(y.sum()),
        loss=float(result.fun), grad=float(np.max(abs(grad))), iterations=int(result.nit))


def learn(out, data, y, proof, groups, fold, device):
    require(np.array_equal(np.unique(fold), np.arange(5)) and
            np.all(fold[groups] == fold[groups[:, :1]]), "scene split")
    params, results = {}, {}
    oof = np.full((*y.shape, 4), np.nan)
    indices = np.full(oof.shape, -1, int)
    for i in range(5):
        tr, te = groups[fold[groups[:, 0]] != i], np.flatnonzero(fold == i)
        require(not np.isin(tr, te).any(), 'training overlap')
        model, params[str(i)] = train.fit(out/f'fold{i}.pt', data, y, proof, tr, 'H', device, 4)
        risk, site, idx, _ = train.infer(model, data, te, 4, device)
        indices[te], oof[te] = idx, features(risk, site, idx)
    require(np.isfinite(oof).all() and (indices >= 0).all(), 'missing predictions')
    hit = np.take_along_axis(proof, indices, -1).any(-1)
    active = y >= 0
    weights = {}
    for name, target, cols in (("risk", y, 1), ("value", hit, 4)):
        weights[name], results[name] = fit(oof[active][:, :cols], target[active].astype(float), cols == 1)
    pins = dict(oof=b.save(out, 'oof', dict(x=oof, idx=indices, hit=hit, y=y, fold=fold)),
                params=b.save(out, 'params', weights), training=dump(out/'training.json', params))
    return weights, results, pins


def predict(r, z, idx, weights):
    x = features(r, z, idx)
    a, v = weights["risk"], weights["value"]
    return dict(raw=r, calibrated=a[0]+r*a[1], first=x[..., 1], value=v[0]+x @ v[1:])


def alternate(left, right, can):
    take = np.zeros_like(can)
    for z in (left, right, left, right):
        take |= (decision.triage(z, can & ~take) == 0) & can & ~take
    return take


def queues(scores, can):
    q = {k: score.queues(decision.triage(scores[k], can), can, 4)
         for k in ("raw", "calibrated", "first", "value")}
    require(np.array_equal(q['calibrated'], q['raw']), "calibration reorders candidates")
    q['risk_lead'] = alternate(scores['raw'], scores['value'], can)
    q['source_lead'] = alternate(scores['value'], scores['raw'], can)
    require(all(v.sum() == 352 and not (v & ~can).any() and
                (v.sum(1) == np.minimum(4, can.sum(1))).all() for v in q.values()), "queue")
    return q


def main(out, device, prior, field, bank, margin, scored, parent):
    train.settings(device)
    data, y, proof, groups, old = inputs(prior, field, bank, margin)
    fold, = b.select(margin/'audit.npz', s.check(margin, b.MARGIN)['audit'], ('fold',))
    weights, stats, pins = learn(out, data, y, proof, groups, fold, device)
    frozen = s.check(parent, A)
    x = s.read(parent, 'predictions', frozen['predictions'], ('actions', 'ids', 'risk__H', 'idx__H'))
    z = s.read(parent, 'scores', frozen['scores'], ('H',))['H']
    require(all(np.array_equal(x[k], old[k]) for k in ('actions', 'ids')), 'A ordering')
    p = predict(x['risk__H'], z, x['idx__H'], weights)
    pins['predictions'] = b.save(out, 'predictions', p)
    p = b._npz(out/'predictions.npz', pins['predictions'], p.keys())
    meta = s.check(scored, s.a.prev.E2)
    v3, = b.select(scored/'private.npz', meta['private'], ('v3',))
    can = (v3 == 'UNKNOWN') & x['actions'].any(-1)
    require(can.sum() == 2348, "eligible")
    q = queues(p, can)
    pins['queues'] = b.save(out, 'queues', q)
    print('sealed', pins, flush=True)
    q = b._npz(out/'queues.npz', pins['queues'], q.keys())
    y, witness, scene = b.select(scored/'private.npz', meta['private'], ('label', 'proof', 'scene'))
    danger = y == 'BLOCK'
    direct = witness.any(-1)
    hit = np.take_along_axis(witness, x['idx__H'], -1).any(-1)
    eligible = danger & can
    require(eligible.sum() == 86 and (eligible & direct).sum() == 34 and
            (eligible & hit & q['raw']).sum() == 23, "reference")
    result = dict(calibration=stats, risk={}, schedules={}, available=int((eligible & hit).sum()))
    select = danger | (y == 'FREE')
    result["yield_above_risk"] = dict(eligible=int(can.sum()), cases=int(((p["value"] > p["calibrated"]) & can).sum()))
    for k in ('raw', 'calibrated'):
        alarm = p[k] >= 0
        result['risk'][k] = dict(brier=float(np.mean((expit(p[k][select])-danger[select])**2)),
            alerts={v: int((alarm & (y == v)).sum()) for v in np.unique(y).tolist()},
            pending_alarm=int((alarm & eligible).sum()),
            missing_alarm=int((alarm & danger & ~direct).sum()))
    for k, take in q.items():
        found = take & hit & eligible
        result['schedules'][k] = dict(actions=int(take.sum()), bought=int(take.sum()*4),
            danger=int((take & eligible).sum()), hit=int(found.sum()),
            silent=int((found & (p['calibrated'] < 0)).sum()),
            gain_over_raw=score.paired(found, hit & q['raw'], scene, eligible),
            gain_over_first=score.paired(found, hit & q['first'], scene, eligible))
    dump(out/'done.json', dict(script=digest(__file__), inputs=[A, s.A1, b.TOKENS, b.MARGIN, s.a.prev.E2],
                               **pins, summary=dump(out/'summary.json', result), memory=train.memory(device)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], *map(Path, sys.argv[3:]))
