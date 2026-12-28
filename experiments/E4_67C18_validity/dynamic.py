"""C18-D. Check old motion hypotheses against later observed anchors, before any query."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import KEYS, _npz
from experiments.E4_67C15_sources import role
from experiments.E4_67C17_intent import focus as e, natural as b

E1 = 'd766df75811c2426036db85a6ba7ce8387f73a47e3d484f5343e234ce5c6871d'
MODES = ('geo', 'H')
READS = (*MODES, 'wrong', 'shuffle')
CLOCKS = dict(early=np.array([0., 1., 2., 3., 3.])/3.,
              late=np.array([0., 0., 1., 2., 3.])/3.)


def paths(row):
    known = row['support'][:, :2].astype(bool)
    enabled = np.column_stack((np.ones(len(known), bool), known))
    tracks = np.stack((np.zeros_like(row['cv']), row['cv'], row['quad']), 1)
    return enabled, np.where(enabled[..., None, None], tracks, 0.)


def links(row):
    """Back-evaluate C14 polynomials on observed times only. Never identify an actor."""
    p, t = row['xyz'], row['time']
    clock = t.reshape(12, 12)[:, 0]
    require(np.array_equal(t, np.repeat(clock, 12)) and np.all(np.diff(clock) > 0.)
            and clock[-1] <= 0. and p.shape == (144, 3), 'observed clock')
    enabled, path = paths(row)
    # Newton interpolation at 0, 1/4 and 1/2 s recovers the whole quadratic.
    u = 4.*clock[:, None]
    diff = np.diff(path, axis=2)
    offset = (path[:, :, :1]+u*diff[:, :, :1]
              +.5*u*(u-1.)*(diff[:, :, 1:2]-diff[:, :, :1]))
    delta = p[:, None, None, None, :]-p.reshape(12, 12, 3)
    residual = np.broadcast_to(delta, (144, 3, 12, 12, 3)).copy()
    residual[..., 0] += offset[..., 0, None]
    residual[..., 2] += offset[..., 1, None]
    d2 = np.sum(residual**2, -1)
    eligible = enabled[..., None] & (clock > t[:, None, None])
    near = eligible/(1.+d2.min(-1)/.2**2)
    index = d2.argmin(-1)
    count = eligible.sum(-1)
    support = np.concatenate((count/12., near.sum(-1)/np.maximum(count, 1),
                              near[..., -1]), -1)
    require(np.isfinite(support).all(), 'support')
    return support, near, index


def contrast(h, near, index):
    """Subtract the entire destination slot's mean cosine from the nearest match."""
    norm = np.linalg.norm(h, axis=-1, keepdims=True)
    require(np.all(norm > 0.) and np.isfinite(norm).all(), 'H norm')
    unit = h/norm
    sim = (unit @ unit.T).reshape(144, 12, 12)
    centred = sim-sim.mean(-1, keepdims=True)
    value = np.take_along_axis(centred[:, None], index[..., None], -1)[..., 0]
    count = (near > 0.).sum(-1)
    weighted = near*value
    return np.concatenate((weighted.sum(-1)/np.maximum(count, 1), weighted[..., -1]), -1)


def approach(row, actions, fractions):
    """Continuous closest approach along each of four piecewise linear segments."""
    require(fractions.shape == (5,) and fractions[0] == 0 and fractions[-1] == 1
            and (np.diff(fractions) >= 0.).all(), 'arrival fractions')
    p = row['xyz']
    enabled, path = paths(row)
    agent = actions[:, None, None, None, (0, 2)]*fractions[:, None]
    delta = p[:, (0, 2)][:, None, None]+path-agent
    step = np.diff(delta, axis=-2)
    v = delta[..., :-1, :]
    den = np.sum(step**2, -1)
    t = np.divide(-np.sum(v*step, -1), den, out=np.zeros_like(den), where=den > 0.)
    closest = v+np.clip(t, 0., 1.)[..., None]*step
    vertical = np.maximum(abs(p[:, 1])-.30, 0.)
    d2 = np.sum(closest**2, -1)+vertical[:, None, None]**2
    return (enabled[..., None]/(1.+d2/.2**2)).reshape(len(actions), len(p), 12)


def panel(field, ids, actions, rays, n):
    records = check(field, b.tokens.FIELD)['records']
    rows = []
    probes = {k: [] for k in CLOCKS}
    for i, key in enumerate(KEYS):
        values = b.select(field/(key+'.npz'), records[key], e.FIELDS)
        row = dict(zip(e.FIELDS, values, strict=True))
        require(np.array_equal(row['id'], ids[i]) and np.array_equal(row['actions'], actions[i]),
                'address registration')
        phi, context, info = e.geometry(row, actions[i])
        rows.append((phi, np.column_stack((context, rays[i])), info, *links(row)))
        if i >= n:
            require(np.allclose(phi, approach(row, actions[i], np.arange(5)/4.),
                                rtol=0., atol=1.e-12), 'C17 clock reproduction')
            for name, clock in CLOCKS.items():
                probes[name].append(approach(row, actions[i], clock))
    return tuple(map(np.stack, zip(*rows, strict=True))), {k: np.stack(v) for k, v in probes.items()}


def features(panel_data, visual):
    phi, base, info, support, near, index = panel_data
    channels = [support]
    if visual is not None:
        channels.append(np.stack([contrast(*args) for args in zip(visual, near, index, strict=True)]))
    evidence = np.concatenate(channels, -1)
    return phi, np.concatenate((base, evidence), -1), info, evidence


def blocks(actions, rays, phi, info, evidence, score):
    # Same top-four as C17-E. For each hypothesis keep its own support at approach.
    idx = np.argsort(-score, axis=-1, kind='stable')[..., :e.K, None]
    close = np.take_along_axis(phi, idx, 2).reshape(*idx.shape[:-1], 3, 4)
    support = np.take_along_axis(evidence[:, None], idx, 2).reshape(*idx.shape[:-1], -1, 3)
    extra = [(close*channel[..., None]).mean(2).reshape(*actions.shape[:2], 12)
             for channel in np.moveaxis(support, 3, 0)]
    result = [b.basis(actions, rays[:, :1])[0], e.ordinary(phi), *e.focused(phi, info, score),
              np.concatenate(extra[:3], -1)]
    if len(extra) > 3:
        result.append(np.concatenate(extra[3:], -1))
    return result


def predict(actions, rays, data, visual, weights):
    phi, context, info, evidence = data
    w = {k: weights['fold-1__'+k] for k in ('mu', 'scale', 'coef', 'centre')}
    score = e.nominate(phi, e.response(context, visual, w))
    return score, e.readout(blocks(actions, rays, phi, info, evidence, score), weights)


def sensitivity(raw, name):
    moving = raw['actions'].any(-1)
    early, late = (k+'_'+name for k in CLOCKS)
    a, b0 = (raw['logit__'+k] for k in (early, late))
    delta = a-b0
    orders = [np.argsort(-raw['source__'+k], axis=-1, kind='stable')[..., :e.K]
              for k in (early, late)]
    changed = np.any(np.sort(orders[0]) != np.sort(orders[1]), -1)
    return dict(moving=int(moving.sum()), mean_abs_logit_delta=float(abs(delta[moving]).mean()),
                early_higher=int((moving & (delta > 0.)).sum()),
                late_higher=int((moving & (delta < 0.)).sum()),
                alarm_flip=int((moving & ((a >= 0.) != (b0 >= 0.))).sum()),
                changed_top4_set=int((moving & changed).sum()))


def blind(out, field, bank, margin, target):
    ids, actions, rays, records, y, groups, proof, events = b.inputs(field, bank, margin, target)
    fold, = b.select(margin/'audit.npz', check(margin, b.MARGIN)['audit'], ('fold',))
    n = len(y)
    panel_data, probes = panel(field, ids, actions, rays, n)
    teacher, err = e.teachers(panel_data[0][:n], proof, y)
    raw = dict(actions=actions[n:], ids=ids[n:])
    training = dict(fold=fold, teacher=teacher)
    audit, weights = {}, {}
    dev = tuple(x[n:] for x in panel_data)

    def export(name, items, v, w):
        scores, z = predict(actions[n:], rays[n:], items, v, w)
        reverse = (items[0][:, ::-1], *items[1:])
        sr, zr = predict(actions[n:, ::-1], rays[n:], reverse, v, w)
        require(np.array_equal(sr[:, ::-1], scores) and np.array_equal(zr[:, ::-1], z),
                'candidate order')
        raw['source__'+name], raw['logit__'+name] = scores, z

    for name in MODES:
        h = None if name == 'geo' else role.column(bank, records, ids, 'H')
        phi, context, info, evidence = features(panel_data, h)
        coef, params, record = e.fit_sources(context[:n], None if h is None else h[:n],
                                             teacher, fold)
        scores = e.nominate(phi[:n], coef)
        train = blocks(actions[:n], rays[:n], phi[:n], info[:n], evidence[:n], scores)
        risk, fit = b.fit_risk(train, y, groups, actions[:n])
        training['oof__'+name] = coef
        training['features__'+name] = np.concatenate(train, -1)
        weights[name] = b.save(out, name, dict(**params, **risk))
        with np.load(out/(name+'.npz'), allow_pickle=False) as archive:
            w = dict(archive)
        v = None if h is None else h[n:]
        history = context[n:], info[n:], evidence[n:]
        export(name, (phi[n:], *history), v, w)
        for clock, query in probes.items():
            export(clock+'_'+name, (query, *history), v, w)
        if h is not None:
            wrong = np.roll(v, 1, axis=0)
            export('wrong', features(dev, wrong), wrong, w)
            del wrong, v, h
            shuffle = role.column(bank, records, ids, 'shuffle')[n:].copy()
            export('shuffle', features(dev, shuffle), shuffle, w)
        audit[name] = dict(sources=record, risk=fit, sensitivity=sensitivity(raw, name))
        print('sealed', name, fit, flush=True)
    summary = dict(train=n, dev=len(ids)-n, events=events, teacher_error=err, fits=audit,
                   ridge=e.RIDGE, budget=e.K, clocks={k: t.tolist() for k, t in CLOCKS.items()})
    dump(out/'done.json', dict(stage='blind', script=digest(__file__), parents=b.PARENTS,
                               weights=weights, training=b.save(out, 'training', training),
                               private=b.save(out, 'private', raw),
                               summary=dump(out/'summary.json', summary)))


def sealed(folder, pin):
    meta = check(folder, pin)
    require(meta['stage'] == 'blind' and meta['script'] == digest(__file__)
            and meta['parents'] == b.PARENTS and set(meta['weights']) == set(MODES)
            and digest(folder/'summary.json') == meta['summary']
            and digest(folder/'training.npz') == meta['training']
            and all(digest(folder/(k+'.npz')) == v for k, v in meta['weights'].items()),
            'C18 provenance')
    reads = [*READS, *(k+'_'+m for k in CLOCKS for m in MODES)]
    names = ['ids', 'actions', *(p+k for k in reads for p in ('logit__', 'source__'))]
    x = _npz(folder/'private.npz', meta['private'], names)
    for name in reads:
        z, v = x['logit__'+name], x['source__'+name]
        require(z.shape == (90, 34) and v.shape == (90, 34, 144)
                and np.isfinite(z).all() and np.isfinite(v).all(), 'forecast shape')
    return x


def score(out, folder, pin, prior, audit, old, table, clock):
    x, previous = sealed(folder, pin), e.sealed(prior, E1)
    require(all(np.array_equal(x[k], previous[k]) for k in ('actions', 'ids')), 'C17 alignment')
    z, ref, data, masks, rows, rect = b.load_panel(x, audit, old, table, clock)
    risk = {k: x['logit__'+k] for k in READS}
    ranks = {k: x['source__'+k] for k in READS}
    for name in e.READS:
        risk['E_'+name] = previous['logit__'+name]
        ranks['E_'+name] = previous['source__'+name]
    risk.update(G=z['logit__G'], X=z['logit__X'], C15_H=z['logit__H'])
    report = b.risk_report(risk, z, data, masks, rows, rect)
    scope = b.panels(z, risk['H'])
    location, raw = e.locate(ranks, z, ref, scope, data['scene'])
    hits = {k[5:]: v for k, v in raw.items() if k.startswith('hit__')}
    queue, chosen = e.budget(risk, hits, z)
    require(all(item['eligible'] == 2348 and item['selected'] == 352 for item in queue.values())
            and location['4']['E_H']['BLOCK']['hits'] == 60
            and location['4']['dual_geo']['BLOCK']['hits'] == 69
            and location['4']['E_H']['unknown']['hits'] == 25
            and location['4']['E_geo']['unknown']['hits'] == 23
            and queue['E_geo']['sources']['E_geo']['hit'] == 23
            and queue['E_H']['sources']['E_H']['hit'] == 23, 'development roster')
    raw.update(chosen)
    raw.update(z)
    raw.update({'scope__'+k: v for k, v in scope.items()})
    raw.update({'risk__'+k: v for k, v in risk.items()})
    raw.update({'data__'+k: v for k, v in data.items()})
    raw.update({'row__'+k: v for k, v in rows.items()})
    population = dict(sizes=b.s.SIZES, pairs={k: len(v) for k, v in rows.items()},
                      scopes={k: int(v.sum()) for k, v in scope.items()})
    summary = dict(population=population, risk=report, location=location, budget=queue)
    parents = dict(blind=pin, focus=E1, gaps=e.c16.PIN, rolescore=b.gaps.PINS['rolescore1'],
                   table=b.s.EVAL, clock=b.s.CLOCK)
    dump(out/'done.json', dict(stage='score', script=digest(__file__), parents=parents,
                               private=b.save(out, 'private', raw),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'blind':
        blind(*map(Path, args))
    elif mode == 'score':
        score(Path(args[0]), Path(args[1]), args[2], *map(Path, args[3:]))
    else:
        raise ValueError(mode)
