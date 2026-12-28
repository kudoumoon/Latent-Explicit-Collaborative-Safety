"""C22-A. OOF multi-source supervision, four-address bottleneck, CF development only."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C17_intent import focus as e, natural as b
from experiments.E4_67C21_review import implicit as prev
from . import learn_score

EVENTS = ('proof', 'proxy_only', 'proxy_clear', 'unresolved')
K = 4


def events(role, gap, proof):
    """A unique nearby mesh is only a proxy. No attribution to an actual part."""
    n, m, a, channels = proof.shape
    require(channels == 1 and proof.dtype == bool and role.shape == (n, m)
            and np.isin(role, [-1, 0, 1]).all() and gap.shape == (n, 2, a)
            and (np.isfinite(gap) | np.isposinf(gap)).all(), 'teacher shapes')
    # Missing or ambiguous associations never index either proxy as a valid actor.
    distance = np.full((n, m, a), np.nan)
    i, j = np.nonzero(role >= 0)
    distance[i, j] = gap[i, role[i, j]]
    require(np.isfinite(distance[i, j]).all(), 'no mesh for proxy')
    direct = proof[..., 0]
    penetrating = distance < -.001
    clear = distance > .001
    require(not (direct & ~penetrating).any(), 'unattributed proof')
    return np.stack([direct, penetrating & ~direct, clear, ~(penetrating | clear)], -1)


def targets(folder, ids, y, proof):
    meta = check(folder, b.transport.A)
    role, gap, valid, kinds = b.select(folder/'train.npz', meta['train']['data'],
                                      ('role', 'gap', 'valid', 'kinds'))
    require(valid.dtype == bool and valid.shape == role.shape == (len(y), 18720)
            and np.take_along_axis(valid, ids, 1).all(), 'training observations')
    assigned = np.take_along_axis(role, ids, 1)
    i, j = np.nonzero(assigned >= 0)
    require((kinds[i, assigned[i, j]] == 1).all(), 'non-mesh attribution')
    values = events(assigned, gap, proof)
    active = values.transpose(0, 2, 1, 3)[y >= 0]
    counts = active.sum((0, 1))
    require((counts > 0).all() and (active.sum(-1) == 1).all(), 'missing class or overlap')
    stats = dict(events=dict(zip(EVENTS, counts.tolist())), grid=int(valid.size),
                 missing_grid=int((~valid).sum()), observed_off_slate=int(valid.sum()-ids.size),
                 observed_slate=int(ids.size), no_unique_proxy=int((assigned < 0).sum()),
                 multi_direct=int((active[..., 0].sum(1) > 1).sum()),
                 no_direct=int((active[..., 0].sum(1) == 0).sum()))
    return values, stats


def teach(phi, values, y):
    """Separate linear outputs share only the design, not the target columns."""
    fits = [e.teachers(phi, values[..., i:i+1], y) for i in range(len(EVENTS))]
    return np.concatenate([v for v, _ in fits], -1), [r for _, r in fits]


def select(scores, direct):
    """Two direct then two remaining actor scores. Never consult another action."""
    p = scores[..., 0]
    require(p.shape[-1] >= K and np.isfinite(scores).all(), 'address strengths')
    order = np.argsort(-p, axis=-1, kind='stable')
    if direct:
        return order[..., :K]
    first = order[..., :2]
    actor = p+scores[..., 1]
    np.put_along_axis(actor, first, -np.inf, axis=-1)
    other = np.argsort(-actor, axis=-1, kind='stable')[..., :2]
    return np.concatenate([first, other], -1)


def bind(movement, phi, info, scores, *, direct=False, misplaced=False):
    """Every history-dependent term passes through the four nominated positions."""
    order = select(scores, direct)
    strength = np.take_along_axis(scores, order[..., None], 2)
    if misplaced:
        # Rotate within each 12-address slot. Preserve all four predicted strengths.
        order = order//12*12+(order+1) % 12
    near = np.take_along_axis(phi, order[..., None], 2)
    meta = np.take_along_axis(info[:, None], order[..., None], 2)
    require(np.all(np.diff(np.sort(order, -1), axis=-1) > 0), 'duplicate address')
    # Pair-wise means keep the direct and proxy branches distinct.
    def pools(x):
        return np.concatenate([x[..., :2, :].mean(2), x[..., 2:, :].mean(2)], -1)

    evidence = strength[..., :1] if direct else strength
    blocks = [movement, pools(evidence), pools(near), pools(meta), pools(near*evidence[..., :1])]
    return order, blocks


def project(phi, coef):
    return np.stack([e.nominate(phi, c) for c in np.split(coef, len(EVENTS), -1)], -1)


def predict(actions, phi, context, info, visual, weights, *, direct=False, misplaced=False):
    """Read a single movement or an independent batch. Returns indices, risk, strengths."""
    w = {k: weights['fold-1__'+k] for k in ('mu', 'scale', 'coef', 'centre')}
    movement = b.basis(actions, context[:, :1, -len(b.RAY_COLS):])[0]
    scores = project(phi, e.response(context, visual, w))
    idx, blocks = bind(movement, phi, info, scores, direct=direct, misplaced=misplaced)
    return idx, e.readout(blocks, weights), scores


def blind(out, field, bank, margin, target):
    ids, act, rays, records, y, groups, proof, old = b.inputs(field, bank, margin, target)
    n = len(y)
    require(n == 231 and len(ids) == 321 and old['positive'] == 6232, 'C17 training panel')
    fold, = b.select(margin/'audit.npz', check(margin, b.MARGIN)['audit'], ('fold',))
    values, audit = targets(target, ids[:n], y, proof)
    phi, context, info = e.panel(field, ids, act, rays)
    teacher, residual = teach(phi[:n], values, y)
    motion = b.basis(act, rays[:, :1])[0]
    training = dict(fold=fold, teacher=teacher, events=values, ids=ids[:n], eligible=y >= 0)
    x = dict(ids=ids[n:], actions=act[n:])
    params, fits = {}, {}
    action, fits['action'] = b.fit_risk([motion[:n]], y, groups, act[:n])
    x['risk__action'] = e.readout([motion[n:]], action)
    params['action'] = b.save(out, 'action', action)

    def export(name, visual, weights, **flags):
        args = context[n:], info[n:], visual, weights
        idx, risk, scores = predict(act[n:], phi[n:], *args, **flags)
        rev = predict(act[n:, ::-1], phi[n:, ::-1], *args, **flags)
        require(all(np.array_equal(a, v[:, ::-1]) for a, v in zip((idx, risk, scores), rev)),
                'candidate order '+name)
        x['idx__'+name], x['risk__'+name] = idx, risk
        if name not in ('direct', 'misplaced'):
            x['scores__'+name] = scores
        else:
            require(np.array_equal(scores, x['scores__H']), 'frozen source intervention')

    for mode in ('geo', 'H'):
        v = None if mode == 'geo' else e.role.column(bank, records, ids, 'H')
        tr, dev = (None, None) if v is None else (v[:n], v[n:])
        coef, source, record = e.fit_sources(context[:n], tr, teacher, fold)
        training['oof__'+mode] = coef
        scores = project(phi[:n], coef)
        for name in (('H', 'direct') if mode == 'H' else ('geo',)):
            direct = name == 'direct'
            idx, blocks = bind(motion[:n], phi[:n], info[:n], scores, direct=direct)
            risk, stat = b.fit_risk(blocks, y, groups, act[:n])
            training['idx__'+name] = idx
            training['features__'+name] = np.concatenate(blocks, -1)
            fits[name] = dict(risk=stat, sources=record)
            params[name] = b.save(out, name, dict(**source, **risk))
            path = out/(name+'.npz')
            require(digest(path) == params[name], 'weights')
            with np.load(path, allow_pickle=False) as sealed:
                w = dict(sealed)
            export(name, dev, w, direct=direct)
            if name == 'H':
                export('misplaced', dev, w, misplaced=True)
                perm = np.roll(np.arange(144).reshape(12, 12), 1, 1).ravel()
                export('roll', dev[:, perm], w)
                # Hold movement fixed. Null the entire fitted evidence contribution.
                mu, mult = w['scales']
                d = motion.shape[-1]
                x['risk__cut'] = b.ll.accumulate((motion[n:]-mu[:d])*mult[:d],
                                                 w['weight'][1:d+1], w['weight'][0])
            print('fit', name, stat, flush=True)
    report = dict(train=n, dev=len(ids)-n, eligibility=old, supervision=audit, residual=residual,
                  ridge=e.RIDGE, fits=fits, budget=K)
    stamps = dict(weights=params, training=b.save(out, 'training', training),
                  predictions=b.save(out, 'predictions', x))
    return report, stamps, x.keys()


def main(out, field, bank, margin, target, scored):
    report, stamps, keys = blind(out, field, bank, margin, target)
    print('sealed before evaluation', stamps, flush=True)
    x = b._npz(out/'predictions.npz', stamps['predictions'], keys)
    metrics, raw = learn_score.evaluate(scored, x)
    dump(out/'done.json', dict(parents=dict(**b.PARENTS, score=prev.E2), script=digest(__file__),
                               evaluator=digest(learn_score.__file__), **stamps,
                               private=b.save(out, 'private', raw),
                               summary=dump(out/'summary.json', dict(training=report, **metrics))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
