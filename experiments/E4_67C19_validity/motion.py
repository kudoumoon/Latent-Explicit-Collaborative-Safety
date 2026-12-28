"""C19-B. Forecast a historical point AND its arrival node before opening dev targets."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import KEYS, PINS, _canonical, _npz
from experiments.E4_67C13_applicability import oracle
from experiments.E4_67C14_relations import transport, velocity
from experiments.E4_67C18_validity import dynamic as d

D1 = 'bfe813ebf896714e6fd4eaae73aee87e190371019ea77bf1ad141e7c39aa6d1f'
PARENTS = dict(field=d.b.tokens.FIELD, dynamic=D1)
FIELDS = ('xyz', 'time', 'cv', 'quad', 'support')
MODELS = ('cv', 'quad', 'static')
TIMES = velocity.FUTURE
R = Body.radius-EPS
LEVELS = (1, 2, 3)
RANKS = ('discount', 'depth', 'history', 'agreement', 'static_same', 'age', 'random',
         *d.READS, 'source_H', 'source_geo')
LABELS = ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'stop')


def axis(xyz, offset, actions):
    """Final camera coordinates. Last dimension before xyz is the candidate clock."""
    delta = xyz[..., None, (0, 2)]+offset-actions[..., None, (0, 2)]*TIMES[:, None]
    height = np.maximum(np.abs(xyz[..., 1])-Body.half, 0.)
    return np.sqrt((delta**2).sum(-1)+height[..., None]**2)


def propose(xyz, offset, actions, available):
    """One independent choice per candidate, ties by slate position then earliest node."""
    dist = axis(xyz[None], offset[None], actions[:, None])
    margin = np.where(available[None, :, None], R-dist, -np.inf).reshape(len(actions), -1)
    first = margin.argmax(-1)
    point, tick = np.divmod(first, len(TIMES))
    return point, tick, margin[np.arange(len(actions)), first]


def quota(score, pool):
    """Expected inclusion for retaining floor(n*q/4) under uniform boundary ties."""
    require(not np.isnan(score).any(), 'NaN rank')
    values = np.sort(score[pool])[::-1]
    out = np.zeros((len(LEVELS), *pool.shape))
    for i, q in enumerate(LEVELS):
        k = len(values)*q//4
        if k:
            cut = values[k-1]
            high, tied = pool & (score > cut), pool & (score == cut)
            out[i, high] = 1.
            out[i, tied] = (k-int(high.sum()))/int(tied.sum())
        require(abs(out[i].sum()-k) < 1.e-9, 'review quota')
    return out


def forecast(x, reads):
    a, p, cv, quad, support = (x[k] for k in ('actions', 'xyz', 'cv', 'quad', 'support'))
    support = dict(zip(velocity.SUPPORT, np.moveaxis(support, -1, 0), strict=True))
    for model, offsets in zip(MODELS, (cv, quad, np.zeros_like(cv)), strict=True):
        enabled = (np.ones(p.shape[:2], bool) if model == 'static'
                   else support[model+'_ok'].astype(bool))
        rows = []
        for args in zip(p, offsets, a, enabled, strict=True):
            choice = propose(*args)
            reverse = propose(args[0], args[1], args[2][::-1], args[3])
            require(all(np.array_equal(u, v[::-1]) for u, v in zip(choice, reverse)),
                    'candidate order')
            rows.append(choice)
        for name, v in zip(('point', 'tick', 'margin'), zip(*rows), strict=True):
            x[model+'_'+name] = np.stack(v)
    idx, t, margin = (x['cv_'+k] for k in ('point', 'tick', 'margin'))
    h = np.arange(len(idx))[:, None]
    valid = np.isfinite(margin)
    dual = valid & support['quad_ok'][h, idx].astype(bool)
    disagreement = np.full(t.shape, np.inf)
    delta = cv[h, idx, t][dual]-quad[h, idx, t][dual]
    disagreement[dual] = np.linalg.norm(delta, axis=-1)
    fixed = axis(p[h, idx], 0., a)
    stationary = R-np.take_along_axis(fixed, t[..., None], -1)[..., 0]
    ranks = dict(discount=margin-disagreement, depth=margin, history=support['cv_score'][h, idx],
                 agreement=-disagreement, static_same=stationary, age=x['time'][h, idx],
                 random=np.zeros(idx.shape))
    ranks.update({k: reads['logit__'+k] for k in d.READS})
    for k in ('H', 'geo'):
        ranks['source_'+k] = np.take_along_axis(reads['source__'+k], idx[..., None], -1)[..., 0]
    x['dual'] = dual
    x['pool'] = (margin > 0.) & a.any(-1)
    for k in RANKS:
        x['rank_'+k] = ranks[k]
        x['keep_'+k] = np.stack([quota(ranks[k], pool)
                                 for pool in (x['pool'], x['pool'] & dual)])


def blind(out, field, prior):
    bank, reads = check(field, PARENTS['field']), d.sealed(prior, D1)
    require(bank['pins'] == PINS and tuple(bank['records']) == KEYS, 'field provenance')
    rows = []
    for i, key in enumerate(KEYS[231:]):
        names = ('id', 'actions', 'valid', *FIELDS)
        ids, actions, valid, *values = d.b.select(field/(key+'.npz'), bank['records'][key], names)
        _canonical(actions)
        d.b.tokens.layout(ids)
        require(np.array_equal(ids, reads['ids'][i]) and np.array_equal(actions, reads['actions'][i])
                and valid.all() and all(np.isfinite(v).all() for v in values)
                and (values[1] < 0.).all(), 'history/action registration')
        rows.append(values)
    x = dict(ids=reads['ids'], actions=reads['actions'])
    x.update({k: np.stack(v) for k, v in zip(FIELDS, zip(*rows), strict=True)})
    forecast(x, reads)
    summary = dict(histories=len(rows), nodes=TIMES.tolist(), anchors=int(x['ids'].size),
                   eligible=int(x['pool'].sum()), dual=int((x['pool'] & x['dual']).sum()),
                   no_cv=int((~x['support'][..., 0].astype(bool)).sum()),
                   no_quad=int((~x['support'][..., 1].astype(bool)).sum()))
    dump(out/'done.json', dict(stage='blind', parents=PARENTS, script=digest(__file__),
                               private=d.b.save(out, 'private', x),
                               summary=dump(out/'summary.json', summary)))


def validate(x, target, labels):
    """Audit unique rigid proxies at five nodes. Missing proxies stay unassessed."""
    ids, actions = x['ids'], x['actions']
    h = np.arange(len(ids))[:, None]
    role = target['role'][h, ids]
    dist = target['distance'].transpose(0, 2, 1)[h, ids]
    near = dist <= .01
    expected = np.where(near.sum(-1) == 1, near.argmax(-1), -1)
    off = target['targets'][h, ids]
    unique = role >= 0
    require(np.array_equal(role, expected) and target['valid'][h, ids].all()
            and np.isfinite(off[unique]).all() and np.isnan(off[~unique]).all()
            and (target['kinds'][h, role][unique] == 1).all(), 'unique rigid proxy')
    proof = np.unpackbits(target['proof'], axis=-1, bitorder='big').astype(bool)
    slate = np.take_along_axis(proof, ids[:, None], axis=-1)
    any_address = proof.any(-1)
    require(not (any_address & (labels != 'BLOCK')).any(), 'proof outside dynamic danger')
    audit = dict(labels=labels, role=role, distance=dist, truth=off, kinds=target['kinds'],
                 slate=slate, grid=any_address)
    for model in MODELS:
        idx, t, margin = (x[model+'_'+k] for k in ('point', 'tick', 'margin'))
        available = np.isfinite(margin)
        proxy = unique[h, idx] & available
        clearance = axis(x['xyz'][h, idx], off[h, idx], actions)
        bound = clearance+dist.min(-1)[h, idx, None]+oracle.TOL
        bound[~proxy] = np.nan
        hits = (bound < R) & proxy[..., None]
        at = np.take_along_axis(hits, t[..., None], -1)[..., 0]
        same = np.take_along_axis(slate, idx[..., None], -1)[..., 0] & available
        require(not (hits.any(-1) & ~same).any() and not (same & ~proxy).any(),
                'five nodes must be a subset of the 121-node proof')
        predicted = 0. if model == 'static' else x[model][h, idx, t]
        err = np.linalg.norm(off[h, idx, t]-predicted, axis=-1)
        for k, value in dict(proxy=proxy, bound=bound, at=at, other_node=hits.any(-1) & ~at,
                             fine_only=same & ~hits.any(-1), elsewhere=any_address & ~same,
                             error=np.where(proxy, err, np.nan)).items():
            audit[model+'_'+k] = value
    return audit


def summarize(x, audit):
    label, pool = audit['labels'], x['pool']
    scope = {k: label == k for k in LABELS}
    result = dict(population={k: int(v.sum()) for k, v in scope.items()}, forecasts={}, retention={})
    for model in MODELS:
        margin = x[model+'_margin']
        proxy, at, other, fine, elsewhere, err = (
            audit[model+'_'+k] for k in ('proxy', 'at', 'other_node', 'fine_only', 'elsewhere', 'error'))
        hit = margin > 0.
        flags = dict(no_estimate=~np.isfinite(margin), estimate_no_hit=np.isfinite(margin) & ~hit,
                     predicted=hit, no_proxy=hit & ~proxy, disc_present_no_proxy=hit & ~proxy &
                     (audit['kinds'] == 2).any(1)[:, None], proxy=hit & proxy, verified=hit & at,
                     other_node=hit & other, fine_only=hit & fine, elsewhere=hit & elsewhere,
                     no_grid=hit & ~audit['grid'], missed_grid=~hit & audit['grid'],
                     missed_slate=~hit & audit['slate'].any(-1))
        require(np.array_equal(at.astype(int)+other+fine+elsewhere, audit['grid']), 'proof partition')
        report = {}
        for name, mask in scope.items():
            row = {k: int(v[mask].sum()) for k, v in flags.items()}
            use = hit & mask & proxy
            row['median_error_m'] = float(np.median(err[use])) if use.any() else None
            report[name] = row
        result['forecasts'][model] = report
    good, proxy = audit['cv_at'], audit['cv_proxy']
    # How often is the model disagreement smaller than the actual displacement error?
    # This is evaluated only after sealing, never used to set a threshold.
    dual = x['dual']
    err = audit['cv_error']
    under = proxy & dual & (err > -x['rank_agreement']+oracle.TOL)
    result['arrival'] = []
    for i, tau in enumerate(TIMES):
        m = pool & (x['cv_tick'] == i)
        result['arrival'].append(dict(
            seconds=float(tau), predicted=int(m.sum()), verified=int(good[m].sum()),
            proxy=int(proxy[m].sum()), dual_proxy=int((proxy & dual)[m].sum()),
            error_exceeds_disagreement=int(under[m].sum()),
            different_node=int(audit['cv_other_node'][m].sum())))
    flags = dict(**scope, verified=good, no_proxy=~proxy, other_node=audit['cv_other_node'],
                 fine_only=audit['cv_fine_only'], elsewhere=audit['cv_elsewhere'],
                 no_grid=~audit['grid'], cv_only=~x['dual'])
    for j, eligible in enumerate((pool, pool & x['dual'])):
        table = {}
        for i, q in enumerate(LEVELS):
            ref = x['keep_depth'][j, i]
            require(abs(ref.sum()-int(eligible.sum())*q//4) < 1.e-8, 'retained count')
            rows = {}
            for k in RANKS:
                w = x['keep_'+k][j, i]
                require((w[~eligible] == 0.).all() and abs(w.sum()-ref.sum()) < 1.e-8, 'equal pool')
                row = {key: float(w[m].sum()) for key, m in flags.items()}
                delta = (w-ref)*good
                mass = w[proxy].sum()
                row.update(gain_mass=float(delta[delta > 0].sum()),
                           loss_mass=float(-delta[delta < 0].sum()),
                           proxy_error_m=float(w[proxy] @ err[proxy]/mass) if mass else None)
                rows[k] = row
            table[str(q)] = dict(kept=round(float(ref.sum())), retained=rows)
        result['retention'][('all', 'dual')[j]] = dict(
            n=int(eligible.sum()), totals={k: int(m[eligible].sum()) for k, m in flags.items()},
            quarters=table)
    return result


def score(out, folder, pin, target, clock):
    meta = check(folder, pin)
    require(meta['stage'] == 'blind' and meta['script'] == digest(__file__)
            and meta['parents'] == PARENTS and digest(folder/'summary.json') == meta['summary'],
            'blind provenance')
    keys = ['actions', 'ids', *FIELDS, 'pool', 'dual',
            *(m+'_'+k for m in MODELS for k in ('point', 'tick', 'margin')),
            *(p+k for p in ('rank_', 'keep_') for k in RANKS)]
    x = _npz(folder/'private.npz', meta['private'], keys)
    labels = _npz(clock/'pairs.npz', check(clock, oracle.CLOCK)['pairs'],
                  ('names', 'rows', 'common'))['names']
    require(labels.shape == (90, 34) and [int((labels == k).sum()) for k in LABELS]
            == list(d.b.s.SIZES.values()) and np.array_equal(labels == 'stop', ~x['actions'].any(-1)),
            'C13 action labels')
    fields = ('role', 'distance', 'kinds', 'valid', 'targets', 'proof')
    data = d.b.select(target/'dev.npz', check(target, transport.A)['dev']['data'], fields)
    audit = validate(x, dict(zip(fields, data, strict=True)), labels)
    report = summarize(x, audit)
    parents = dict(blind=pin, target=transport.A, clock=oracle.CLOCK)
    dump(out/'done.json', dict(stage='score', parents=parents, script=digest(__file__),
                               private=d.b.save(out, 'private', audit),
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'blind':
        blind(*map(Path, args))
    elif mode == 'score':
        score(Path(args[0]), Path(args[1]), args[2], *map(Path, args[3:]))
    else:
        raise ValueError(mode)
