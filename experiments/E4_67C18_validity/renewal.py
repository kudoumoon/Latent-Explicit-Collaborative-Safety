"""C18-H. Which old certificates to recheck? Post-G offline development audit."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from . import clearance, panel, stress


BUDGETS = (27, 54, 81, 108)


def inclusion(score, budget):
    """Exact marginal inclusion for a uniform subset of the boundary stratum."""
    require(score.ndim == 1 and np.isfinite(score).all() and 0 < budget <= score.size,
            'scores/budget')
    edge = np.sort(score)[-budget]
    above, tied = score > edge, score == edge
    n, draw = int(tied.sum()), budget-int(above.sum())
    weights = above.astype(float) + tied*(draw/n)
    require(abs(weights.sum()-budget) < 1e-10 and 0 < draw <= n, 'invalid tie')
    return weights, dict(boundary=float(edge), tied=n, draw=draw)


def conflict(old, risk):
    require(old.shape == risk.shape and np.isin(old, d.OUTCOMES).all()
            and ((risk >= 0.) & (risk <= 1.)).all(), 'risk/old')
    return np.where(old == 'REJECT', 1.-risk, np.where(old == 'PASS', risk, 0.)).sum((1, 2))


def certify(response, base):
    return clearance.decide(base, response, np.ones(response.shape, bool), False)


def proposals(folder, a, pred):
    m, index, records = stress.inputs(folder)
    rows, delta_rgb, delta_dep = [], [], []
    pose = np.array([[1., 0., 0., 0.], [0., 0., 1., -.3],
                     [0., -1., 0., 1.], [0., 0., 0., 1.]])
    for i, rec in enumerate(records):
        name = f'{i:03d}.npz'
        cam = _npz(folder/'numeric'/name, index[i]['file'], ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        obs = _npz(folder/name, rec['obs'], ('dep', 'old', 'axes', 'loc'))
        rgb, dep = cam['rgb'], obs['dep']
        require(rec['i'] == i and np.array_equal(obs['axes'], a['axes'][i])
                and np.array_equal(cam['camera_cv'][4], cam['camera_cv'][8])
                and np.array_equal(cam['camera_cv'][8], a['pose'][i])
                and np.allclose(a['pose'][i], pose, rtol=0., atol=1e-10)
                and np.array_equal(cam['K_rgb'], d.K), 'registration')
        if i % len(panel.EVENTS) == 0:
            prefix, high, low = panel.prefix(rgb), obs['old'], dep[:5]
        require(prefix == index[i]['prefix'] == panel.prefix(rgb)
                and np.array_equal(high, obs['old']) and np.array_equal(low, dep[:5]),
                'inconsistent layout prefix')
        delta_rgb.append(np.any(rgb[4] != rgb[8], axis=-1).sum())
        delta_dep.append((dep[4] != dep[8]).sum())
        rows.append([[clearance.assess(clearance.SENSORS['full'], obs['old'][239],
                                       axis, length)[0] for length in d.LENGTHS]
                     for axis in obs['axes']])
    base = a['base']
    require(base.shape == (108, 2, 3) and np.isin(base, d.OUTCOMES).all(), 'base')
    old = certify(np.asarray(rows), np.full(base.shape, 'UNKNOWN'))
    scores = {k: conflict(old, pred[k+'_risk']) for k in ('H', 'E', 'RGB', 'opposite_H')}
    disagree = (old != 'UNKNOWN') & (base != 'UNKNOWN') & (base != old)
    scores.update(risk=pred['H_risk'].sum((1, 2)), V3=disagree.sum((1, 2)),
                  pixels=np.array(delta_rgb), any_rgb=np.array(delta_rgb) > 0,
                  depth=np.array(delta_dep), random=np.zeros(len(old)))
    return m, old, scores


def counts(y, old, base, fresh, update):
    danger, passed, blocked = y == 'PENETRATION', fresh == 'PASS', fresh == 'REJECT'
    require(not ((danger & passed) | (~danger & blocked)).any(), 'invalid new proof')
    events = dict(recovered=(old == 'REJECT') & ~danger & passed,
                  fixes=(old == 'PASS') & danger & blocked,
                  solved=(old == 'UNKNOWN') & (fresh != 'UNKNOWN'),
                  free=(y == 'FREE') & passed, contact=(y == 'CONTACT') & passed,
                  danger=danger & blocked,
                  v3_fixes=danger & (base == 'PASS') & (update == 'REJECT'),
                  v3_recovered=~danger & (base == 'REJECT') & (update == 'PASS'))
    return {k: x.sum((1, 2)) for k, x in events.items()}


def evaluate(y, old, base, fresh, update, weights):
    stale = clearance.metrics(y, old, old)
    v3 = clearance.metrics(y, base, base)
    require(v3['normal_reject'] == v3['unresolved'] == 0, 'V3 scope')
    totals = counts(y, old, base, fresh, update)
    rows = {}
    for tag, w in weights.items():
        values = {k: (v*w).reshape(12, 9) for k, v in totals.items()}
        s = {k: float(v.sum()) for k, v in values.items()}
        s.update(unknown=y.size-s['danger']-s['free']-s['contact'],
                 danger_unknown=int((y == 'PENETRATION').sum())-s['danger'],
                 v3_unsafe=v3['unsafe']-s['v3_fixes'])
        rows[tag] = dict(total=s,
                         layout={k: v.sum(1).tolist() for k, v in values.items()},
                         event={k: v.sum(0).tolist() for k, v in values.items()})
    return dict(stale=stale, V3=v3, full=clearance.metrics(y, old, fresh),
                full_V3=clearance.metrics(y, base, update), events=panel.EVENTS, rows=rows)


def main(out, folder, scored, pin, g, ping):
    require(check(scored, pin)['source'] == stress.PANEL, 'E3')
    a = replay.load(scored, pin, 'observed')
    m, old, scores = proposals(folder, a, replay.load(scored, pin, 'requests'))
    base = a['base']
    weights, ties = {}, {}
    for name, score in scores.items():
        for k in BUDGETS:
            tag = f'{name}_{k}'
            weights[tag], ties[tag] = inclusion(score, k)
    first = d.seal(out/'requests.npz', dict(old=old, **scores, **weights))
    require(check(g, ping)['parent'] == pin, 'G')
    response = replay.load(g, ping, 'measurements')['full']['response']
    unknown = np.full(base.shape, 'UNKNOWN')
    fresh, update = certify(response, unknown), certify(response, base)
    prior = replay.load(g, ping, 'decisions')
    require(np.array_equal(fresh, prior['full_only'])
            and np.array_equal(update, prior['full_always_shared']), 'full G reproduction')
    second = d.seal(out/'decisions.npz', dict(expired=unknown, stale=old, base=base,
                                             refreshed=fresh, updated=update))
    labels = json.loads(_checked(folder/'truth.json', m['truth']))
    require(all(r['i'] == i and r['group'] == i//9 and r['event'] == panel.EVENTS[i % 9]
                for i, r in enumerate(labels)), 'evaluation order')
    y = np.asarray([r['y'] for r in labels])
    require(y.shape == base.shape and np.isin(y, d.Y).all(), 'labels')
    static = np.repeat(y[::9], 9, axis=0)
    start = clearance.metrics(static, old, old)
    require(start['normal_reject'] == start['unsafe'] == 0, 'invalid old proof')
    report = evaluate(y, old, base, fresh, update, weights)
    report.update(static=start, ties=ties)
    dump(out/'done.json', dict(panel=stress.PANEL, parent=pin, clearance=ping,
                               requests=first, decisions=second,
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]), sys.argv[6])
