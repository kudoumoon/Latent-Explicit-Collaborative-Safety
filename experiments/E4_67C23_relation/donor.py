"""C23-H. One-site paired interventions on sealed development responses."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from . import contrast as f
from .relation import s, b, e, TOL, dump, digest, blocks

F3 = '604642a4190a9415b51894bc9069d9e44fc985d69b6ce50c92f7d7befced5232'
PARENTS = dict(A=f.SOURCE, F=F3, prior=s.A1, field=b.tokens.FIELD)
HEADS = dict(base='base', true='H', opposite='opposite')


def donor(j):
    return j//12*12+(j-1) % 12


def match(proof, hits, near, scores):
    """One pair. Last two arrays have axes [action, address, channel]."""
    choices = []
    clean = 0
    for j in hits:
        if proof[donor(j)]:
            continue
        clean += 1
        for k in range(12):
            l = j//12*12+k
            if proof[l] or proof[donor(l)] or len({j, l, donor(j), donor(l)}) != 4:
                continue
            gaps = [np.mean((v[:, j]-v[:, l])**2) for v in (near, scores)]
            choices.append((sum(gaps), j, l, *gaps))
    if not choices:
        return 'no_control' if clean else 'no_clean_target', None
    _, j, l, g, h = min(choices)
    before = np.mean(np.asarray(choices)[:, 3:], axis=0)
    return 'matched', (j, l, donor(j), donor(l), len(choices), g, h, *before)


def intervene(h, rolled, target):
    """Use the projected response AT the recipient, never the donor's geometry."""
    x = h.copy()
    i = np.arange(len(target))
    x[i, :, target] = rolled[i, :, target]
    return x


def inputs(source, contrast, prior, field):
    a, t, p, c = [s.check(root, pin) for root, pin in
                  zip((source, contrast, prior, field), PARENTS.values(), strict=True)]
    require(t['parent'] == f.SOURCE and t['parents'] == a['parents'] == s.PARENTS
            and a['script'] == digest(f.r.__file__) and t['script'] == digest(f.__file__),
            'source registration')
    keys = ('ids', 'actions', 'idx__A')
    x = s.read(source, 'predictions', a['predictions'], (*keys, 'risk__H', 'risk__roll'))
    z = s.read(contrast, 'predictions', t['predictions'],
               (*keys, *('risk__'+name+end for name in HEADS.values() for end in ('', '_roll'))))
    old = s.read(prior, 'predictions', p['predictions'],
                 ('ids', 'actions', 'idx__H', 'scores__H', 'scores__roll'))
    raw_keys = ('ids', 'actions', 'row__within', 'scene', 'proof', 'hit__A')
    raw = s.read(source, 'private', a['private'], raw_keys)
    check = s.read(contrast, 'private', t['private'], raw_keys)
    require(all(np.array_equal(raw[k], check[k]) for k in raw_keys)
            and all(np.array_equal(z[k], x[k]) for k in keys)
            and all(np.array_equal(raw[k], v[k]) for k in keys[:2] for v in (old, x))
            and np.array_equal(x['idx__A'], old['idx__H'])
            and np.array_equal(x['risk__H'], z['risk__base'])
            and np.array_equal(x['risk__roll'], z['risk__base_roll']), 'DEV registration')
    w = s.read(contrast, 'weights', t['weights'], ('scales', *HEADS))
    base = s.read(source, 'H', a['weights']['H'], ('scales', 'weight'))
    require(np.array_equal(w['base'], base['weight']) and np.array_equal(w['scales'], base['scales']),
            'original readout')
    phi = []
    for i, key in enumerate(b.KEYS[b.N:]):
        row = s.read(field, key, c['records'][key], e.FIELDS)
        require(np.array_equal(row['id'], x['ids'][i])
                and np.array_equal(row['actions'], x['actions'][i]), 'geometry order')
        phi.append(e.geometry(row, row['actions'])[0])
    return raw, z, w, (s.movement(x['actions']), np.stack(phi), old['scores__H'], old['scores__roll'])


def read(m, p, h, w):
    features = blocks(m, p, h, 'H')
    return {k: e.readout(features, dict(scales=w['scales'], weight=w[k])) for k in HEADS}


def prepare(raw, z, w, state):
    motion, phi, native, rolled = state
    for end, v in [('', native), ('_roll', rolled)]:
        for k, risk in read(motion, phi, v, w).items():
            require(np.array_equal(risk, z['risk__'+HEADS[k]+end]), 'DEV replay '+k+end)
    rows = raw['row__within']
    d, u = rows.T
    idx = z['idx__A'].reshape(-1, 4)[d]
    proof = raw['proof'].reshape(-1, 144)[d]
    marks = np.take_along_axis(proof, idx, 1)
    ok = marks.any(1)
    require(rows.shape == (856, 2) and (d//34 == u//34).all()
            and np.array_equal(ok, raw['hit__A'].ravel()[d]) and ok.sum() == 251
            and len(np.unique(d[ok])) == 61 and (marks.sum(1) == 1).sum() == 40, 'A denominator')
    rows, proof, marks, idx = (v[ok] for v in (rows, proof, marks, idx))
    m, p, h, alt = [v[rows//34, rows % 34] for v in state]
    near = p.reshape(len(rows), 2, 144, 3, 4).max(-2)
    status, chosen = [], []
    for i in range(len(rows)):
        reason, entry = match(proof[i], idx[i, marks[i]], near[i], h[i])
        status.append(reason)
        if entry is not None:
            chosen.append(entry)
    trace = dict(rows=rows, scene=raw['scene'][rows[:, 0]//34], hits=marks.sum(1),
                 status=np.array(status), nominated=idx, verified=marks)
    ok = trace['status'] == 'matched'
    choices = np.asarray(chosen).reshape(-1, 9)
    trace.update(address=choices[:, :4].astype(int), options=choices[:, 4].astype(int),
                 balance=choices[:, 5:])
    for k, name in HEADS.items():
        trace[k] = z['risk__'+name].ravel()[rows]
    if ok.any():
        for key, pos in zip(('proof', 'control'), trace['address'][:, :2].T, strict=True):
            changed = intervene(h[ok], alt[ok], pos)
            for k, risk in read(m[ok], p[ok], changed, w).items():
                trace[k+'__'+key] = risk
        for k, risk in read(m[ok], p[ok], h[ok], w).items():
            require(np.array_equal(risk, trace[k][ok]), 'pair replay')
        def size(pos):
            return np.square(alt[ok]-h[ok])[np.arange(len(pos)), :, pos].mean((1, 2))
        trace['perturbation_mse'] = np.column_stack([size(j) for j in trace['address'][:, :2].T])
    return trace


def margin(v):
    return v[:, 0]-v[:, 1]


def equal(d, values):
    _, ix, counts = np.unique(d, return_inverse=True, return_counts=True)
    return np.bincount(ix.ravel(), weights=values)/counts


def cluster(d, scene, values):
    ids, first = np.unique(d, return_index=True)
    effect = equal(d, values)
    group = scene[first]
    require(len(ids) == len(effect), 'action weighting')
    levels = np.unique(group)
    leave = [float(effect[group != j].mean()) for j in levels] if len(levels) > 1 else []
    return dict(pair=float(values.mean()), action=float(effect.mean()),
                positive_actions=int((effect > TOL).sum()), negative_actions=int((effect < -TOL).sum()),
                scene_action_mean={str(j): float(effect[group == j].mean()) for j in levels},
                omit_range=[min(leave), max(leave)] if leave else None)


def panel(trace, eligible):
    d = trace['rows'][:, 0]
    scene = trace['scene']
    matched = trace['status'] == 'matched'

    def population(mask):
        return dict(n=int(mask.sum()), actions=len(np.unique(d[mask])),
                    histories=len(np.unique(d[mask]//34)), scenes=len(np.unique(scene[mask])),
                    ordered={k: int((margin(trace[k][mask]) > TOL).sum()) for k in HEADS})

    out = dict(total=population(eligible), matched=population(eligible & matched),
               unmatched=population(eligible & ~matched))
    for reason in ('no_clean_target', 'no_control'):
        out[reason] = population(eligible & (trace['status'] == reason))
    ok, take = matched & eligible, eligible[matched]
    if not ok.any():
        return out
    per = d[ok]
    columns = ('near', 'native', 'near_before', 'native_before', 'proof_change', 'control_change')
    vals = np.column_stack([trace['balance'], trace['perturbation_mse']])[take]
    out['balance_rms'] = {name: float(np.sqrt(equal(per, x).mean()))
                          for name, x in zip(columns, vals.T, strict=True)}
    gaps = {}
    for k in HEADS:
        orig = margin(trace[k][ok])
        after = {}
        card = {}
        for key in ('proof', 'control'):
            other = margin(trace[k+'__'+key][take])
            after[key] = other
            card[key] = dict(drop=float(equal(per, orig-other).mean()),
                             lost=int(((orig > TOL) & (other <= TOL)).sum()),
                             gained=int(((orig <= TOL) & (other > TOL)).sum()))
        a, c = after['proof'], after['control']
        gaps[k] = c-a
        card.update(gap=cluster(per, scene[ok], c-a),
                    control_only_ordered=int(((c > TOL) & (a <= TOL)).sum()),
                    proof_only_ordered=int(((a > TOL) & (c <= TOL)).sum()))
        out[k] = card
    for k in ('base', 'opposite'):
        out['true_minus_'+k] = cluster(per, scene[ok], gaps['true']-gaps[k])
    return out


def main(out, source, contrast, prior, field):
    trace = prepare(*inputs(source, contrast, prior, field))
    report = {key: panel(trace, mask) for key, mask in
              [('all', trace['hits'] > 0), ('one', trace['hits'] == 1)]}
    dump(out/'done.json', dict(parents=PARENTS, script=digest(__file__),
                               traces=b.save(out, 'traces', trace),
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
