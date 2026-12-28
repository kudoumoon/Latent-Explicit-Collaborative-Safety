"""C17-E. Learn address-specific responses to three explicit motion hypotheses."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import KEYS, _npz
from experiments.E4_67C14_relations import link, outcomes
from experiments.E4_67C15_sources import role
from experiments.E4_67C16_value import decision, score as c16
from . import natural as b

B1 = '89df8d34989719f1842e1828a166be571944346ce52e6a074b5e50801dc1863b'
MODES = ('geo', 'H', 'shift')
READS = (*MODES, 'roll')
FOLDS = tuple(range(5))
K = 4
RIDGE = role.RIDGE
FIELDS = ('id', 'actions', 'xyz', 'time', 'score', 'cv', 'quad', 'support')


def geometry(row, actions):
    """One history. Use only observed positions and the C14 depth-only extrapolations."""
    p, support = row['xyz'], row['support']
    require(support.shape == (len(p), 10) and np.isin(support[:, :2], [0, 1]).all()
            and np.isfinite(support).all(), 'motion support')
    usable = support[:, :2].astype(bool)
    paths = [np.zeros_like(row['cv']), *(np.where(usable[:, i, None, None], row[name], 0.)
              for i, name in enumerate(('cv', 'quad')))]
    observed = np.column_stack([np.ones(len(p), bool), usable])
    # Distances are synchronous minima in each quarter of the one-second query.
    near = []
    for j, path in enumerate(paths):
        d = link.proximity(p, path, actions[:, (0, 2)])
        near.append(observed[None, :, j, None]/(1.+(d/.2)**2))
    phi = np.concatenate(near, -1)
    span = support/[1., 1., 12., 12., 2., 2., 1., 1., 1., 1.]
    audit = np.column_stack([row['time']/2., np.abs(p[:, 1])/(1.+np.abs(p[:, 1])), span])
    context = np.column_stack([audit, p/(1.+np.linalg.norm(p, axis=1)[:, None]), row['score'],
                               *(np.tanh(v.reshape(len(p), -1)/.2) for v in paths[1:])])
    require(all(np.isfinite(a).all() for a in (phi, context)), 'motion features')
    return phi, context, audit


def panel(field, ids, actions, rays):
    records = check(field, b.tokens.FIELD)['records']
    phi = np.empty((*actions.shape[:2], ids.shape[1], 12))
    features, audit = [], []
    for i, key in enumerate(KEYS):
        row = dict(zip(FIELDS, b.select(field/(key+'.npz'), records[key], FIELDS), strict=True))
        require(np.array_equal(row['id'], ids[i]) and np.array_equal(row['actions'], actions[i]),
                'history registration')
        phi[i], context, info = geometry(row, actions[i])
        features.append(context)
        audit.append(info)
    return phi, np.concatenate((np.stack(features), rays), -1), np.stack(audit)


def teachers(phi, proof, y):
    """Supervise each address only on its own eligible actions, in its own history."""
    require(proof.shape == (len(y), phi.shape[2], phi.shape[1], 1)
            and phi.shape[:2] == y.shape and proof.dtype == bool, 'target axes')
    response = np.empty((len(y), *phi.shape[2:]))
    error = 0.
    for i in range(len(y)):
        active = y[i] >= 0
        require(active.any(), 'empty movement set')
        x = phi[i, active].transpose(1, 0, 2)
        left = x.swapaxes(-2, -1)/active.sum()
        lhs = left @ x+RIDGE*np.eye(phi.shape[-1])
        rhs = left @ proof[i][:, active]
        coef = np.linalg.solve(lhs, rhs)
        error = max(error, float(np.max(abs(lhs @ coef-rhs))))
        response[i] = coef[..., 0]
    require(error < 1.e-10 and np.isfinite(response).all(), 'teacher equations')
    return response, error


def moments(context, visual, target, use):
    """One disjoint scene fold. Retain sums rather than expanding H for every action."""
    cols = context.shape[-1]
    rows = int(use.sum())*context.shape[1]
    width = cols if visual is None else cols+visual.shape[-1]
    x = np.empty((rows, width))
    x[:, :cols] = context[use].reshape(rows, cols)
    if visual is not None:
        x[:, cols:] = visual[use].reshape(rows, -1)
    y = target[use].reshape(rows, -1)
    return rows, x.sum(0), y.sum(0), x.T @ x, x.T @ y


def regress(parts, cols):
    """Fit means, separate trace scales and ridge on the supplied folds only."""
    n, x, y, gram, xy = (sum(items) for items in zip(*parts, strict=True))
    mu, centre = x/n, y/n
    cov = gram/n-np.outer(mu, mu)
    rhs = xy/n-np.outer(mu, centre)
    scales = np.empty_like(mu)
    for sl in ([slice(cols)] if cols == len(x) else [slice(cols), slice(cols, None)]):
        scales[sl] = np.sqrt(np.trace(cov[sl, sl]))
    require(np.isfinite(scales).all() and (scales > 0).all(), 'source scale')
    lhs = cov/scales[:, None]/scales
    lhs.flat[::len(x)+1] += RIDGE
    rhs /= scales[:, None]
    coef = np.linalg.solve(lhs, rhs)
    err = float(np.max(abs(lhs @ coef-rhs)))
    require(err < 1.e-10, 'source ridge equations')
    return dict(mu=mu, centre=centre, scale=scales, coef=coef), err


def response(context, visual, weights):
    """Map history features to the twelve synchronous approach coefficients."""
    cols = context.shape[-1]
    mu, scale = weights['mu'], weights['scale']
    require((visual is None and cols == len(mu)) or
            (visual is not None and visual.shape[:2] == context.shape[:2]
             and cols+visual.shape[2] == len(mu)), 'visual registration')
    slope = weights['coef']/scale[:, None]
    z = weights['centre']-mu @ slope+context @ slope[:cols]
    if visual is not None:
        z += visual @ slope[cols:]
    return z


def fit_sources(context, visual, target, fold):
    """Out-of-fold training features. No statistics from the predicted fold enter its model."""
    require(len(context) == len(target) == len(fold)
            and np.array_equal(np.unique(fold), FOLDS), 'scene folds')
    parts = [moments(context, visual, target, fold == j) for j in FOLDS]
    oof = np.empty_like(target)
    archive, audit = {}, {}
    for j in (*FOLDS, -1):
        w, err = regress([v for i, v in enumerate(parts) if i != j], context.shape[-1])
        if j >= 0:
            use = fold == j
            oof[use] = response(context[use], None if visual is None else visual[use], w)
        archive.update({f'fold{j}__{k}': v for k, v in w.items()})
        audit[str(j)] = dict(histories=int((fold != j).sum()), residual=err)
    return oof, archive, audit


def nominate(phi, coef):
    require(coef.shape == (len(phi), *phi.shape[2:]), 'source binding')
    score = np.einsum('hait,hit->hai', phi, coef, order='C', optimize=False)
    require(np.isfinite(score).all(), 'source scores')
    return score


def ordinary(phi):
    """Action and geometry without any learned address scores."""
    ordered = np.sort(phi, axis=2)[:, :, ::-1]
    return np.concatenate([ordered[:, :, :k].mean(2) for k in b.LEVELS], -1)


def focused(phi, info, sources):
    """One candidate at a time. Keep disagreement separate from missing tracks."""
    order = np.argsort(-sources, axis=-1, kind='stable')[..., :max(b.LEVELS)]
    sorted_score = np.take_along_axis(sources, order, -1)
    profile = np.stack([sorted_score[..., :k].mean(-1) for k in b.LEVELS], -1)
    idx = order[..., :K, None]
    evidence = np.take_along_axis(phi, idx, axis=2)
    meta = np.take_along_axis(info[:, None], idx, axis=2)
    stat, cv, quad = np.split(evidence, 3, axis=-1)
    a, c = meta[..., 2:3], meta[..., 3:4]
    dispute = np.concatenate([a*abs(stat-cv), c*abs(stat-quad), a*c*abs(cv-quad)], -1)
    return [profile, evidence.mean(2), np.concatenate([meta, dispute], -1).mean(2)]


def readout(blocks, weights):
    features = np.concatenate(blocks, -1)
    mu, mul = weights['scales']
    w = weights['weight']
    return b.ll.accumulate((features-mu)*mul, w[1:], w[0])


def predict(actions, phi, context, info, visual, weights):
    """Use batched numeric history inputs. A single query keeps the candidate axis."""
    w = {k: weights['fold-1__'+k] for k in ('mu', 'scale', 'coef', 'centre')}
    scores = nominate(phi, response(context, visual, w))
    movement = b.basis(actions, context[:, :1, -len(b.RAY_COLS):])[0]
    blocks = [movement, ordinary(phi), *focused(phi, info, scores)]
    return scores, readout(blocks, weights)


def model(folder, pin, name='H'):
    meta = check(folder, pin)
    require(meta['stage'] == 'blind' and meta['script'] == digest(__file__)
            and meta['parents'] == b.PARENTS and name in MODES, 'sealed model')
    file = folder/(name+'.npz')
    require(digest(file) == meta['weights'][name], 'weight integrity')
    with np.load(file, allow_pickle=False) as f:
        return dict(f)


def blind(out, field, bank, margin, target):
    ids, actions, rays, records, y, groups, proof, events = b.inputs(field, bank, margin, target)
    fold, = b.select(margin/'audit.npz', check(margin, b.MARGIN)['audit'], ('fold',))
    n = len(y)
    phi, context, info = panel(field, ids, actions, rays)
    teacher, err = teachers(phi[:n], proof, y)
    regular = [b.basis(actions[:n], rays[:n, :1])[0], ordinary(phi[:n])]
    raw = dict(actions=actions[n:], ids=ids[n:])
    training = dict(fold=fold, teacher=teacher)
    audit, weights = {}, {}

    def export(name, visual, w):
        args = context[n:], info[n:], visual, w
        p, z = predict(actions[n:], phi[n:], *args)
        rev, backward = predict(actions[n:, ::-1], phi[n:, ::-1], *args)
        require(np.array_equal(rev[:, ::-1], p) and np.array_equal(backward[:, ::-1], z),
                'candidate reversal')
        raw['logit__'+name], raw['source__'+name] = z, p

    for name in MODES:
        v = None if name == 'geo' else role.column(bank, records, ids, name)
        coef, params, record = fit_sources(context[:n], None if v is None else v[:n], teacher, fold)
        scores = nominate(phi[:n], coef)
        learned = focused(phi[:n], info[:n], scores)
        risk, fit = b.fit_risk([*regular, *learned], y, groups, actions[:n])
        training['oof__'+name] = coef
        training['features__'+name] = np.concatenate(learned, -1)
        weights[name] = b.save(out, name, dict(**params, **risk))
        with np.load(out/(name+'.npz'), allow_pickle=False) as archive:
            w = dict(archive)
        export(name, None if v is None else v[n:], w)
        if name == 'H':
            perm = np.roll(np.arange(144).reshape(12, 12), 1, 1).ravel()
            export('roll', v[n:, perm], w)
        del v
        audit[name] = dict(sources=record, risk=fit)
        print('sealed', name, fit, flush=True)
    summary = dict(train=n, dev=len(ids)-n, events=events, teacher_error=err, fits=audit,
                   ridge=RIDGE, budget=K)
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
            'focus provenance')
    names = ['ids', 'actions', *(p+k for k in READS for p in ('logit__', 'source__'))]
    x = _npz(folder/'private.npz', meta['private'], names)
    for name in READS:
        z, v = x['logit__'+name], x['source__'+name]
        require(z.shape == (90, 34) and v.shape == (90, 34, 144)
                and np.isfinite(z).all() and np.isfinite(v).all(), 'forecast shape')
    return x


def locate(scores, z, ref, scope, scene):
    first = {k: outcomes.first_hit(v, z['proof']) for k, v in scores.items()}
    first.update(C15_geo=ref['proof__proof_geo'], C15_H=ref['proof__proof_H'])
    require(all(np.array_equal(v > 0, z['proof'].any(-1)) for v in first.values()), 'ceiling')
    report, raw = {}, {'first__'+k: v for k, v in first.items()}
    for k, v in scores.items():
        order = np.argsort(-v, axis=-1, kind='stable')[..., :K]
        raw['addresses__'+k] = np.take_along_axis(z['ids'][:, None], order, -1)
    for count in b.LEVELS:
        hits = {k: (v > 0) & (v <= count) for k, v in first.items()}
        if count == K:
            hits.update(dual_geo=z['query__dual_geo'], near=z['query__near'])
            raw.update({'hit__'+k: v for k, v in hits.items()})
        report[str(count)] = {}
        for k, hit in hits.items():
            row = {}
            for name, mask in scope.items():
                stats = outcomes.metrics(hit, mask, z['unit'], scene)
                stats.update(hits=int((hit & mask).sum()),
                             ceiling=int((mask & z['proof'].any(-1)).sum()))
                if k != 'H':
                    stats['H_minus_this'] = outcomes.compare(hits['H'], hit, mask, z['unit'], scene)
                row[name] = stats
            if k in scores:
                a = np.sort(scores[k], axis=-1)
                tie = a[..., -count] == a[..., -count-1]
                row['ties'] = int((scope['BLOCK'] & tie).sum())
            report[str(count)][k] = row
    return report, raw


def budget(risk, hits, z):
    """The queue consumes previously sealed scores, V3 status and motion only."""
    moving = z['actions'].any(-1)
    can = moving & (z['v3'] == 'UNKNOWN')
    labels = {k: z['label'] == k for k in c16.LABELS}
    danger = can & labels['BLOCK']
    summary, raw = {}, {}
    hero = c16.queues(decision.triage(risk['H'], can), can, K)
    for key, logit in risk.items():
        take = c16.queues(decision.triage(logit, can), can, K)
        raw['queue__'+key] = take
        row = dict(selected=int(take.sum()), eligible=int(can.sum()),
                   ties=c16.cutoff_ties(logit, can, K),
                   selected_by_label={k: int((v & take).sum()) for k, v in labels.items()},
                   alarm_by_label={k: int((v & can & (logit >= 0)).sum()) for k, v in labels.items()},
                   H_minus_this=c16.paired(hero, take, z['scene'], danger), sources={})
        for k, hit in hits.items():
            found = hit & take & danger
            row['sources'][k] = dict(requests=int(take.sum())*K, hit=int(found.sum()),
                                     without_alarm=int((found & (logit < 0)).sum()),
                                     H_H_minus_this=c16.paired(hero & hits['H'], take & hit,
                                                               z['scene'], danger))
        summary[key] = row
    return summary, raw


def score(out, folder, pin, prior, audit, old, table, clock):
    x, previous = sealed(folder, pin), b.sealed(prior, B1)
    require(all(np.array_equal(x[k], previous[k]) for k in ('actions', 'ids')), 'C17-B alignment')
    z, ref, data, masks, rows, rect = b.load_panel(x, audit, old, table, clock)
    risk = {k: x['logit__'+k] for k in READS}
    risk.update(B=previous['logit__H'], G=z['logit__G'], X=z['logit__X'], C15_H=z['logit__H'])
    ranks = {k: x['source__'+k] for k in READS}
    ranks['B'] = previous['source__H']
    report = b.risk_report(risk, z, data, masks, rows, rect)
    scope = b.panels(z, risk['H'])
    location, raw = locate(ranks, z, ref, scope, data['scene'])
    hits = {k[5:]: v for k, v in raw.items() if k.startswith('hit__')}
    queue, chosen = budget(risk, hits, z)
    require(all(item['eligible'] == 2348 and item['selected'] == 352 for item in queue.values())
            and location['4']['B']['BLOCK']['hits'] == 57
            and location['4']['dual_geo']['BLOCK']['hits'] == 69
            and report['B']['absolute']['alarms']['dynamic'] == 28, 'E2 comparison panel')
    raw.update(chosen)
    raw.update(z)
    raw.update({'scope__'+k: v for k, v in scope.items()})
    raw.update({'risk__'+k: v for k, v in risk.items()})
    raw.update({'data__'+k: v for k, v in data.items()})
    raw.update({'row__'+k: v for k, v in rows.items()})
    population = dict(sizes=b.s.SIZES, pairs={k: len(v) for k, v in rows.items()},
                      scopes={k: int(v.sum()) for k, v in scope.items()})
    summary = dict(population=population, risk=report, location=location, budget=queue)
    parents = dict(blind=pin, B1=B1, gaps=c16.PIN, rolescore=b.gaps.PINS['rolescore1'],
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
