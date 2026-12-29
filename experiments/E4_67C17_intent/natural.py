"""C17-B. Movement-conditioned probes on the SafeMoveBench counterfactual panel.

The blind step has access to training supervision only. The address slate is
geometry-selected. No depth, distance or verification result is a probe input.
"""
import io
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _canonical, _checked, _npz, KEYS, PINS
from experiments.E4_67C11_value.value_predict import MARGIN, train_only
from experiments.E4_67C13_applicability import likelihood as ll, scoring as s
from experiments.E4_67C14_relations import affinity, outcomes, overlap, transport
from experiments.E4_67C15_sources import role, tokens
from experiments.E4_67C16_value import gaps, score as c16

N = role.N
WIDTH = 32
TOKENS = 'b34a34c1327db6dd7011f69e62ce06988e571486c12aca449717fcde5183205b'
PARENTS = dict(field=tokens.FIELD, tokens=TOKENS, margin=MARGIN, target=transport.A)
VISUAL = ('H', 'rgb', 'Z', 'shift', 'shuffle')
MODES = ('ray', *VISUAL)
READS = (*MODES, 'roll', 'cut')
RAY_COLS = (0, 3, 4, 7, 8, 9)  # slot, rx, ry, and rotated camera ray. Excludes both depth columns.
LEVELS = (1, 4, 12)


def select(path, pin, names):
    with np.load(io.BytesIO(_checked(path, pin)), allow_pickle=False) as f:
        return [f[k] for k in names]


def training_events(target, ids, y):
    meta = check(target, transport.A)
    require(meta['prep'] == PINS['prep1'], 'C14 supervision provenance')
    valid, packed = select(target/'train.npz', meta['train']['data'], ('valid', 'proof'))
    require(ids.shape == (N, 144) and packed.shape == (N, 34, 2340)
            and packed.dtype == np.uint8 and np.take_along_axis(valid, ids, 1).all(),
            'training addresses')
    proof = np.empty((N, 144, 34, 1), bool)
    for i, index in enumerate(ids):
        hit = np.unpackbits(packed[i], axis=-1, bitorder='big')[:, index]
        byte = packed[i][:, index//8]
        require(np.array_equal(hit, (byte & (128 >> (index % 8))) != 0), 'proof bit order')
        proof[i, :, :, 0] = hit.T
    active = proof.transpose(0, 2, 1, 3)[y >= 0]
    require(active.any() and not active.all(), 'missing source class')
    counts = dict(valid=int((y >= 0).sum()), excluded=int((y < 0).sum()),
                  pairs=active.size, positive=int(active.sum()))
    return proof, counts


def inputs(field, bank, margin, target):
    stamp = check(field, tokens.FIELD)
    meta = check(bank, TOKENS)
    require(stamp['pins'] == meta['pins'] == PINS and stamp['order'] == affinity.ORDER.tolist()
            and meta['bank'] == tokens.FIELD and meta['dims'] == dict(zip(tokens.NAMES, tokens.DIMS))
            and tuple(stamp['records']) == tuple(meta['records']) == KEYS, 'input provenance')
    ids, actions = [], []
    for key in KEYS:
        idx, a, valid = select(field/(key+'.npz'), stamp['records'][key], ('id', 'actions', 'valid'))
        tokens.layout(idx)
        _canonical(a)
        require(valid.all(), 'missing anchor')
        ids.append(idx)
        actions.append(a)
    ids, actions = np.stack(ids), np.stack(actions)
    rays = role.column(bank, meta['records'], ids, 'address')[..., RAY_COLS]
    require(np.array_equal(rays[..., 0], (ids//affinity.CELLS)/12.), 'slot identity')
    fold, groups = select(margin/'audit.npz', check(margin, MARGIN)['audit'], ('fold', 'groups'))
    y = train_only(margin, actions)
    require(np.isin(y, [-1, 0, 1]).all() and groups.shape == (N//3, 3)
            and np.array_equal(np.sort(groups.ravel()), np.arange(N))
            and (actions[groups] == actions[groups[:, :1]]).all()
            and (fold[groups] == fold[groups[:, :1]]).all(), 'training partition')
    labels, audit = training_events(target, ids[:N], y)
    return ids, actions, rays, meta['records'], y, groups, labels, audit


def basis(actions, rays):
    """Use horizontal bearings in the query frame. A stop has no preferred bearing."""
    a = np.ascontiguousarray(actions, dtype=float)
    require(a.ndim == 3 and a.shape[2] == 3 and not a[..., 1].any()
            and rays.ndim == 3 and rays.shape[2] == len(RAY_COLS) and len(a) == len(rays)
            and np.isfinite(a).all() and np.isfinite(rays).all(), 'query shape')
    length = np.hypot(a[..., 0], a[..., 2])
    x, z = (np.divide(a[..., j], length, out=np.zeros_like(length), where=length > 0)
            for j in (0, 2))
    movement = np.stack([length, a[..., 0], a[..., 2], x, z, z*z-x*x, 2*x*z], -1)
    norm = np.hypot(rays[..., 3], rays[..., 5])
    require((norm > 0).all(), 'vertical ray lacks horizontal bearing')
    u, v = (rays[..., j, None]/norm[..., None] for j in (3, 5))
    cos = u*x[:, None]+v*z[:, None]
    sin = v*x[:, None]-u*z[:, None]
    d = np.broadcast_to(length[:, None], cos.shape)
    return movement, np.ascontiguousarray(np.stack(
        [np.ones_like(d), d, cos, sin, cos*cos-sin*sin, 2*cos*sin, d*cos, d*sin], -1))


def projection(train):
    """Equal width for each modality. Centre and fit PCA only on training addresses."""
    x = train.reshape(-1, train.shape[-1])
    mu = x.mean(0)
    cov = x.T @ x/len(x)-np.outer(mu, mu)
    values, vectors = np.linalg.eigh(cov)
    kept = values[-WIDTH:].sum()
    require(len(values) >= WIDTH and np.isfinite(values).all() and kept > 0
            and values.sum() > 0, 'invalid visual covariance')
    return dict(mean=mu, project=vectors[:, -WIDTH:]/np.sqrt(kept)), float(kept/values.sum())


def embed(raw, params):
    """Project each address independently without materializing another full bank."""
    p, mu = params['project'], params['mean']
    require(raw.shape[-1] == len(mu) and np.isfinite(raw).all(), 'visual feature')
    return raw @ p-mu @ p


def cross(phi, f):
    n, m, a, k = phi.shape
    require(f.shape[:2] == (n, m), 'address axis')
    values = phi.reshape(n, m, a*k).transpose(0, 2, 1) @ f
    return values.reshape(n, a, -1)/m


def fit_risk(blocks, y, groups, actions):
    """C13 dual likelihood. Retain normalized and original-coordinate parameters."""
    design, scales = [], []
    for block in blocks:
        active = block[y >= 0]
        mu = active.mean(0)
        varying = np.ptp(active, axis=0) > 0
        scale = np.sqrt(np.mean(np.sum((active[:, varying]-mu[varying])**2, axis=1)))
        require(np.isfinite(scale) and scale > 1.e-8, 'degenerate risk block')
        scales.append(np.stack([mu, varying/scale]))
        design.append((block-mu)*scales[-1][1])
    terms, _ = ll.conditional._strata(y, groups)
    w, stats = ll.fit(np.concatenate(design, -1), y, terms, ll.pairs(y, actions), True)
    mu, mul = np.concatenate(scales, -1)
    beta = w[1:]*mul
    return dict(weight=w, scales=np.stack([mu, mul]), intercept=np.asarray(w[0]-mu @ beta),
                move=beta[:blocks[0].shape[-1]], interaction=beta[blocks[0].shape[-1]:]), stats


def fit(actions, rays, visual, y, groups, proof):
    """All inputs here are training rows. The risk and source heads share no supervision."""
    movement, phi = basis(actions, rays)
    require(proof.shape == (*phi.shape[:3], 1) and proof.dtype == bool, 'proof target')
    context = rays.copy(order='C')
    scale = role.normalize(context.reshape(-1, context.shape[-1]), context.shape[0]*context.shape[1])
    features, params, audit = [context], dict(ray_scale=scale), {}
    if visual is not None:
        projected, audit['variance_fraction'] = projection(visual)
        params.update(projected)
        features.append(embed(visual, projected))
    blocks = [movement, *(cross(phi, f) for f in features)]
    risk, audit['risk'] = fit_risk(blocks, y, groups, actions)
    params.update(risk)
    sizes = np.cumsum([f.shape[-1]*phi.shape[-1] for f in features])
    matrices = [b.reshape(phi.shape[-1], -1).T
                for b in np.split(risk['interaction'], sizes[:-1])]
    params['risk'] = np.vstack(matrices)
    # Address-level supervision is independent of candidate alarms and risk coefficients.
    use = y >= 0
    require(use.any(1).all(), 'no eligible training movement')
    left = (phi.swapaxes(-2, -1)*use[:, None, None, :])/use.sum(1)[:, None, None, None]
    lhs = left @ phi+role.RIDGE*np.eye(phi.shape[-1])
    rhs = left @ proof
    response = np.linalg.solve(lhs, rhs)
    audit['moment_residual'] = float(np.max(abs(lhs @ response-rhs)))
    require(audit['moment_residual'] < 1.e-10, 'source moment equation')
    x = np.concatenate(features, -1)
    target = response.reshape(-1, phi.shape[-1])
    _, reg = role.ridge(x.reshape(len(target), -1), target)
    params.update(source=reg['coef'], centre=reg['centre'])
    audit['source_residual'] = float(reg['error'])
    return params, audit


def predict(actions, rays, visual, weights, *, cut=False):
    """Read-only predictions. Input axes [history, candidate/address, channel].

    Pass a single history or candidate by retaining the corresponding singleton
    dimensions. cut=True explicitly replaces the visual block by its training mean.
    """
    motion, phi = basis(actions, rays)
    mu = weights['ray_scale']
    x = (rays-mu[:-1])/mu[-1]
    n = x.shape[-1]
    require((visual is None and cut == ('project' in weights))
            or (visual is not None and not cut and visual.shape[:2] == x.shape[:2]
                and 'project' in weights), 'visual alignment')
    local = x @ weights['risk'][:n]
    source = x @ weights['source'][:n]+weights['centre']
    content = np.zeros_like(local)
    if visual is not None:
        f = embed(visual, weights)
        content = f @ weights['risk'][n:]
        source += f @ weights['source'][n:]

    def apply(coef):
        return np.einsum('hiat,hit->hai', phi, coef, optimize=False, order='C')

    offset = (weights['intercept']+(motion*weights['move']).sum(-1)
              +apply(local).mean(-1))
    part = apply(content)/x.shape[1]
    return dict(logit=offset+part.sum(-1), offset=offset, part=part, source=apply(source))


def save(out, name, values):
    path = out/(name+'.npz')
    with path.open('xb') as stream:
        np.savez(stream, **values)
    return digest(path)


def model(folder, pin, mode='H'):
    """Load one sealed model for predict(), without any development outcomes."""
    meta = check(folder, pin)
    require(mode in MODES and meta['stage'] == 'blind' and meta['parents'] == PARENTS
            and meta['script'] == digest(__file__), 'model registration')
    path = folder/(mode+'.npz')
    require(digest(path) == meta['weights'][mode], 'weight digest')
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def blind(out, field, bank, margin, target):
    ids, actions, rays, records, y, groups, proof, audit = inputs(field, bank, margin, target)
    scores = dict(ids=ids[N:], actions=actions[N:])
    weights, fits = {}, {}

    def export(name, visual, w):
        args = actions[N:], rays[N:], visual, w
        pred = predict(*args, cut=name == 'cut')
        rev = predict(args[0][:, ::-1], *args[1:], cut=name == 'cut')
        for key, v in pred.items():
            require(np.isfinite(v).all() and np.array_equal(v, rev[key][:, ::-1]),
                    'prediction or reversal '+name+' '+key)
            scores[key+'__'+name] = v

    for name in MODES:
        v = None if name == 'ray' else role.column(bank, records, ids, name)
        params, fits[name] = fit(actions[:N], rays[:N], None if v is None else v[:N],
                                 y, groups, proof)
        weights[name] = save(out, name, params)
        with np.load(out/(name+'.npz'), allow_pickle=False) as f:
            w = dict(f)
        export(name, None if v is None else v[N:], w)
        if name == 'H':
            perm = np.roll(np.arange(144).reshape(12, 12), 1, axis=1).ravel()
            export('roll', v[N:, perm], w)
            export('cut', None, w)
            require(np.array_equal(scores['offset__H'], scores['logit__cut']), 'content removal')
        del v
        print('sealed', name, fits[name], flush=True)
    summary = dict(train=N, dev=len(ids)-N, actions=actions.shape[1], addresses=ids.shape[1],
                   width=WIDTH, ridge=ll.RIDGE, train_events=audit, fits=fits)
    dump(out/'done.json', dict(stage='blind', script=digest(__file__), parents=PARENTS,
                               weights=weights, private=save(out, 'private', scores),
                               summary=dump(out/'summary.json', summary)))


def sealed(folder, pin):
    meta = check(folder, pin)
    require(meta['stage'] == 'blind' and meta['script'] == digest(__file__)
            and meta['parents'] == PARENTS and set(meta['weights']) == set(MODES)
            and digest(folder/'summary.json') == meta['summary']
            and all(digest(folder/(k+'.npz')) == v for k, v in meta['weights'].items()),
            'blind provenance')
    names = ['ids', 'actions']
    shapes = dict(logit=(90, 34), offset=(90, 34), source=(90, 34, 144), part=(90, 34, 144))
    x = _npz(folder/'private.npz', meta['private'],
             [*names, *(k+'__'+m for k in shapes for m in READS)])
    for name in READS:
        for key, shape in shapes.items():
            z = x[key+'__'+name]
            require(z.shape == shape and z.dtype == np.float64 and np.isfinite(z).all(),
                    'sealed predictions')
        require(np.array_equal(x['offset__'+name]+x['part__'+name].sum(-1), x['logit__'+name]),
                'additive identity')
    return x


def load_panel(x, audit, old, table, clock):
    fields = ('ids', 'actions', 'proof', 'label', 'group', 'scene', 'v3', 'scope__grid',
              'scope__miss_all44_absent', 'query__dual_geo', 'query__near',
              'logit__G', 'logit__X', 'logit__H')
    z = overlap.private(audit, check(audit, c16.PIN), fields)
    ref = overlap.private(old, check(old, gaps.PINS['rolescore1']),
                          ('ids', 'proof', 'label', 'proof__proof_geo', 'proof__proof_H'))
    data, masks, rows, rect = s.cohort(table, clock)
    ix = data['ix']
    unit = np.empty(90, int)
    unit[ix[:, :, 0]//34] = np.arange(90).reshape(30, 3)
    require(all(np.array_equal(x[k], z[k]) for k in ('ids', 'actions'))
            and all(np.array_equal(z[k], ref[k]) for k in ('ids', 'proof', 'label'))
            and np.array_equal(unit//3, z['group'])
            and np.array_equal(data['scene'][unit//3], z['scene'])
            and np.array_equal(z['label'] == 'STOP', ~x['actions'].any(-1))
            and all(np.array_equal(z['label'].ravel()[ix] == label, mask)
                    for label, mask in zip(c16.LABELS, masks.values(), strict=True)),
            'development order')
    z['unit'] = np.broadcast_to(unit[:, None], z['label'].shape)
    return z, ref, data, masks, rows, rect


def risk_report(scores, z, data, masks, rows, rect):
    units = s.levels(data['ix'], data['scene'], rows)
    result, paired = {}, {}
    block = z['label'] == 'BLOCK'
    unknown = block & (z['v3'] == 'UNKNOWN')
    for key, logit in scores.items():
        report, rates, flags, _, _ = s.evaluate(logit, data, masks, rows, rect, units)
        report.update(s.statistics(rates)[0])
        report['unknown_alarm'] = int(((logit >= 0) & unknown).sum())
        report['unknown_miss'] = int(((logit < 0) & unknown).sum())
        by_scene = {}
        for label, mask in [('BLOCK', block), ('unknown_BLOCK', unknown),
                            ('FREE', z['label'] == 'FREE'), ('CONTACT', z['label'] == 'CONTACT')]:
            by_scene[label] = [np.bincount(z['scene'], weights=v.sum(1), minlength=22)
                               .astype(int).tolist() for v in [mask, mask & (logit >= 0)]]
        report['by_scene'] = by_scene
        result[key], paired[key] = report, (rates, flags)
    s.verify_g(result['G'])
    result['H']['vs'] = {k: s.paired(*paired['H'], p) for k, p in paired.items() if k != 'H'}
    result['H']['vs_unknown'] = {
        k: c16.paired(scores['H'] >= 0, logit >= 0, z['scene'], unknown)
        for k, logit in scores.items() if k != 'H'}
    return result


def panels(z, h):
    block = z['label'] == 'BLOCK'
    unknown = block & (z['v3'] == 'UNKNOWN')
    silence = z['scope__miss_all44_absent']
    masks = dict(BLOCK=block, unknown=unknown, H_miss=block & (h < 0),
                 unknown_H_miss=unknown & (h < 0), silent_C15=silence,
                 grid=block & z['scope__grid'], slate=block & z['proof'].any(-1))
    require([int(masks[k].sum()) for k in ('BLOCK', 'unknown', 'silent_C15', 'grid', 'slate')]
            == [228, 86, 73, 130, 91] and not (silence & ~unknown).any(), 'panel sizes')
    return masks


def location(x, z, ref, masks, scene):
    proof, unit = z['proof'], z['unit']
    order = {'proposal_'+k: x['source__'+k] for k in READS}
    order.update({'part_'+k: x['part__'+k] for k in (*VISUAL, 'roll')})
    first = {k: outcomes.first_hit(value, proof) for k, value in order.items()}
    first.update(geo=ref['proof__proof_geo'], C15_H=ref['proof__proof_H'])
    require(all(np.array_equal(v > 0, proof.any(-1)) for v in first.values()), 'slate ceiling')
    report = {}
    for budget in LEVELS:
        hits = {k: (v > 0) & (v <= budget) for k, v in first.items()}
        if budget == 4:
            hits.update(dual_geo=z['query__dual_geo'], near=z['query__near'])
        primary = hits['proposal_H']
        rows = {}
        for name, hit in hits.items():
            row = {}
            for key, mask in masks.items():
                summary = outcomes.metrics(hit, mask, unit, scene)
                summary.update(hits=int((hit & mask).sum()),
                               ceiling=int((mask & proof.any(-1)).sum()))
                if name != 'proposal_H':
                    summary['H_minus_this'] = outcomes.compare(primary, hit, mask, unit, scene)
                row[key] = summary
            if name in order:
                a = np.sort(order[name], axis=-1)
                row['cutoff_ties'] = int((masks['BLOCK'] & (a[..., -budget] == a[..., -budget-1])).sum())
            rows[name] = row
        report[str(budget)] = rows
    return report, {'first__'+k: v for k, v in first.items()}


def score(out, folder, pin, audit, old, table, clock):
    x = sealed(folder, pin)
    z, ref, data, masks, rows, rect = load_panel(x, audit, old, table, clock)
    risk = {k: x['logit__'+k] for k in READS}
    risk.update(G=z['logit__G'], X=z['logit__X'], C15_H=z['logit__H'])
    report = risk_report(risk, z, data, masks, rows, rect)
    scope = panels(z, risk['H'])
    ranks, raw = location(x, z, ref, scope, data['scene'])
    raw.update(z)
    raw.update({'scope__'+k: v for k, v in scope.items()})
    raw.update({'risk__'+k: v for k, v in risk.items()})
    # Retain canonical scores and the mapping back to the C13 pair tables.
    raw.update({'data__'+k: v for k, v in data.items()})
    raw.update({'row__'+k: v for k, v in rows.items()})
    population = dict(sizes=s.SIZES, pairs={k: len(v) for k, v in rows.items()},
                      scopes={k: int(v.sum()) for k, v in scope.items()},
                      v3={label: gaps.counts(z['v3'], gaps.V3, z['label'] == label)
                          for label in c16.LABELS})
    parents = dict(blind=pin, gaps=c16.PIN, rolescore=gaps.PINS['rolescore1'],
                   table=s.EVAL, clock=s.CLOCK)
    summary = dict(population=population, risk=report, location=ranks)
    dump(out/'done.json', dict(stage='score', script=digest(__file__), parents=parents,
                               private=save(out, 'private', raw),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'blind':
        blind(*map(Path, args))
    elif mode == 'score':
        score(Path(args[0]), Path(args[1]), args[2], *map(Path, args[3:]))
    else:
        raise ValueError(mode)
