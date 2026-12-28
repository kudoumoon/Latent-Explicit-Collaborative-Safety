"""C24-C. Train on replies from other layouts. One physical index per history."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C17_intent import intent as old, evaluate as ev
from experiments.E4_67C5_value.signals import tensor, pool
from wms.safemove import require
from . import train

d = old.d
PREV = '5b1982268330b0e88b4d972a4fff97b07d10f59821f98707faf641517c128e18'
N = d.N


def inputs(root, bounds, prior):
    m = old.check(prior, PREV)
    a = old._npz(prior/'observed.npz', m['observed'],
                 ('base', 'ids', 'wide', 'old', 'gap', 'low', 'H', 'Z', 'RGB', 'c16'))
    bank = old.check(bounds, old.BANK)
    protocol = old._npz(bounds/'schedule.npz', bank['schedule'],
                        ('ids', 'axes', 'pose', 'signature', 'top', 'position'))
    require(np.array_equal(a['ids'], protocol['ids']) and
            all(len(np.unique(t)) == 18 for t in a['ids']), 'C5 physical addresses')
    hy, panel = d.Archive(root, 'hy'), d.Archive(root, 'panel')
    manifest = json.loads(hy.read('index.json'))
    require(manifest['source'] == panel.pins['index.json'] and
            len(manifest['records']) == N, 'C5 provenance')
    # Cache the two raw, same-view observations, without using C17 similarity scores.
    h = np.empty((N, 18, 2, 2048))
    for i, rec in enumerate(manifest['records']):
        name = f'{i:03d}.pt'
        require(rec['file'] == hy.pins[name], 'C5 H')
        state = tensor(hy.folder/name, rec['file'], (4, 30, 52, 2048))
        h[i] = pool(state[1:3])[:, a['ids'][i].ravel()].transpose(1, 0, 2)
    length = np.array(old.fb.LENGTH)
    axes = protocol['axes']
    moves = (axes[:, :, None, :]*length[None, None, :, None]).reshape(N, 6, 2)
    require((moves.reshape(24, 7, 6, 2) == moves[::7, None]).all(), 'within-family actions')
    # Geometry uses only prefix measurements through this particular path length.
    def align(x):
        return x.transpose(0, 1, 3, 2).reshape(N, 6, 9)
    g, support, low = (align(a[name]) for name in ('gap', 'old', 'low'))
    gx, gy = (np.broadcast_to(v, g.shape) for v in (d.DX, d.DY))
    geo = np.stack([g, abs(g), np.log1p(support), np.log1p(low), gx, gy], -1)
    # Cumulative old-depth support at available prefixes. No shorter path sees a later read.
    sl = (a['old'] > 0).transpose(0, 1, 3, 2)
    prefix = np.stack([sl[..., j:j+1, :]*(np.arange(3)[:, None] >= j)
                       for j in range(3)], -1).reshape(N, 6, 9, 3)
    seg = np.concatenate([prefix, (low > 0)[..., None]], -1).astype(float)
    index = np.broadcast_to(np.arange(18).reshape(2, 1, 9), (N, 2, 3, 9)).reshape(N, 6, 9)
    data = dict(h=h, index=index, geo=geo, segment=seg, moves=moves,
                mask=np.ones_like(g, bool))
    train.validate(data)
    counts = old._npz(bounds/'measurements.npz', bank['measurements'], ('counts',))['counts']
    require(counts.shape == (N, 2, 9, 3) and (counts >= 0).all()
            and (np.diff(counts.astype(int), axis=-1) >= 0).all(), 'paid query bank')
    return data, a, counts, m


@torch.no_grad()
def proposals(model, data, rows, roll):
    b = train.batch(data, rows, 'cpu')
    if roll:
        b['index'] = b['index'].roll(1, -1)
    r, z, state = model(**b)
    shifted = {k: t if k == 'h' else t.flip(1) for k, t in b.items()}
    rr, zz, _ = model(**shifted)
    torch.testing.assert_close(r, rr.flip(1))
    torch.testing.assert_close(z, zz.flip(1))
    miss = torch.eye(9, dtype=torch.bool)
    after = torch.stack([model.conditional(z, state, mask.expand_as(z)) for mask in miss], -2)
    return {key: expit(value.numpy().reshape(len(rows), 2, 3, *value.shape[2:]))
            for key, value in [('risk', r), ('chance', z), ('conditional', after)]}


def fit(out, data, counts):
    params, table = {}, {}
    for fold in range(6):
        tr, te = (np.flatnonzero(v) for v in [old.FOLD != fold, old.FOLD == fold])
        groups = tr.reshape(-1, 7)
        require((groups//7 == groups[:, :1]//7).all() and len(te) == 28, 'family split')
        proof = np.zeros((N, 6, 9), bool)
        proof[tr] = (counts[tr].transpose(0, 1, 3, 2).reshape(len(tr), 6, 9) > 0)
        y = np.where((old.FOLD != fold)[:, None], proof.any(2), -1)
        for mode in ('H', 'geo', 'local'):
            key = f'{mode}{fold}'
            model, params[key] = train.fit(out/(key+'.pt'), data, y, proof, groups, mode, 'cpu', 2)
            for arm in (('H', 'roll') if mode == 'H' else (mode,)):
                pred = proposals(model, data, te, arm == 'roll')
                for name, val in pred.items():
                    dest = table.setdefault(arm+'_'+name, np.full((N, *val.shape[1:]), np.nan))
                    dest[te] = val
    require(all(np.isfinite(x).all() for x in table.values()), 'incomplete fitted table')
    return params, table


def retain(p, passed):
    """Greedy marginal predicted coverage, one set of four across both sides."""
    available = np.ones((len(p), 2, 9), bool)
    best = np.zeros_like(p[..., 0])
    for _ in range(4):
        gain = (np.maximum(p-best[..., None], 0)*passed[..., None]).sum(2)
        top = np.where(available, gain, -np.inf).reshape(len(p), -1).argmax(1)
        i, side, pos = np.arange(len(p)), top//9, top % 9
        best[i, side] = np.maximum(best[i, side], p[i, side, :, pos])
        available[i, side, pos] = False
    require((available.sum((1, 2)) == 14).all(), 'shared index')
    return ~available


def plan(risk, chance, base, keep, mode, used):
    permitted = keep & ~used
    remaining = base == 'PASS'
    require(permitted.any((1, 2)).all(), 'query outside budget')
    if mode == 'risk':
        priority = np.where(remaining & permitted.any(2)[..., None], risk, -1)
        action = priority.reshape(len(risk), 6).argmax(1)
        i = np.arange(len(risk))
        side = action//3
        require((priority[i, side, action % 3] >= 0).all(), 'risk queue has no valid action')
        score = np.where(permitted[i, side], chance[i, side, action % 3], -np.inf)
        return side*9+score.argmax(1)
    weights = remaining if mode == 'source' else remaining*(1+risk)
    gain = (chance*weights[..., None]).sum(2)
    return np.where(permitted, gain, -np.inf).reshape(len(risk), 18).argmax(1)


def replay(base, risk, chance, conditional, keep, mode, query):
    """A reply contains exactly three prefix measurements from one purchased tile."""
    current = base.copy()
    i = np.arange(len(base))
    used = np.zeros_like(keep)
    plans, states, answers = [], [], []
    p = chance.copy()
    for step in range(2):
        address = plan(risk, p, current, keep, mode, used)
        side, pos = divmod(address, 9)
        require((keep & ~used)[i, side, pos].all(), 'duplicate or unretained query')
        used[i, side, pos] = True
        reply = query(i, side, pos)
        require(reply.shape == (len(base), 3) and reply.dtype == bool, 'verified reply required')
        current[i, side] = np.where(reply, 'REJECT', current[i, side])
        plans.append(address)
        states.append(current.copy())
        answers.append(reply)
        if step == 0 and mode != 'static':
            p[i, side] = np.where(reply[..., None], p[i, side], conditional[i, side, :, pos, :])
    return dict(plan=np.stack(plans), verdict=np.stack(states), reply=np.stack(answers))


def run(out, a, counts, table, prior, meta):
    base = a['base']
    passed = base == 'PASS'
    from experiments.E4_67C17_intent.natural import select
    eprob, = select(prior/'requests.npz', meta['requests'], ('E_tile',))
    keep_geo = retain(eprob.transpose(0, 1, 3, 2), passed)
    keep_fixed = np.broadcast_to(np.isin(np.arange(9), [1, 4]), keep_geo.shape)
    methods, decisions = {}, {}
    for name in ('H', 'geo', 'local', 'roll', 'static', 'risk', 'source',
                 'retained', 'geo_index', 'fixed_index'):
        arm = name if name in ('geo', 'local', 'roll') else 'H'
        risk, p, c = (table[arm+'_'+k] for k in ('risk', 'chance', 'conditional'))
        keep = dict(retained=retain(p, passed), geo_index=keep_geo,
                    fixed_index=keep_fixed).get(name, np.ones_like(keep_geo))
        receipt = replay(base, risk, p, c, keep, name, lambda i, s, j: counts[i, s, j] > 0)
        methods[name] = receipt
        decisions.update({name+'_'+k: v for k, v in dict(receipt, keep=keep).items()})
    archive = ('H', 'E', 'C16_RGB')
    previous = select(prior/'requests.npz', meta['requests'], archive)
    replies = select(prior/'replies.npz', meta['replies'], archive)
    for tag, q, reply in zip(archive, previous, replies, strict=True):
        side, pos = q[:, :2].astype(int).T
        check = np.zeros_like(passed)
        check[np.arange(N), side] = counts[np.arange(N), side, pos] > 0
        require(np.array_equal(check, reply), 'historical query replay')
        decisions['reference_'+tag] = np.where(check, 'REJECT', base)
    return methods, decisions, d.seal(out/'decisions.npz', decisions)


def report(out, root, a, table, receipts, decisions, counts):
    y, event = old.label(root, a)
    base = a['base']
    result = dict(V3=d.counts(y, base, base), references={}, policies={}, risk={})
    for key in ('H', 'E', 'C16_RGB'):
        result['references'][key] = d.counts(y, base, decisions['reference_'+key])
    require([v['fixed'] for v in result['references'].values()] == [25, 24, 28], 'C17 replication')
    missed = (y == 'PENETRATION') & (base == 'PASS')
    for key in ('H', 'geo', 'local', 'roll'):
        risk, site = table[key+'_risk'], table[key+'_chance']
        hit = np.take_along_axis(counts, site.argmax(-1)[:, :, None], 2)[:, :, 0] > 0
        result['risk'][key] = dict(quality=ev.quality(risk, y), paired=ev.pairs(risk, y == 'PENETRATION'),
                                   one=int(hit.sum()), missed_top=int((hit & missed).sum()))
    for name, row in receipts.items():
        policy = {}
        for step, verdict in enumerate(row['verdict']):
            fixed = missed & (verdict == 'REJECT')
            c17 = missed & (decisions['reference_H'] == 'REJECT')
            policy[str(step+1)] = dict(d.counts(y, base, verdict), reads=N*(step+1),
                no_alarm=int((fixed & (table['H_risk'] < .5)).sum()) if name == 'H' else None,
                new_over_C17=int((fixed & ~c17).sum()), lost_to_C17=int((~fixed & c17).sum()),
                family=[int(fixed[old.FOLD == f].sum()) for f in range(6)],
                changed_from_H=int((row['plan'][step] != receipts['H']['plan'][step]).sum()))
        result['policies'][name] = policy
    examples = {}
    h = receipts['H']
    for name, flag in [('saved', h['verdict'][0] == 'REJECT'),
                       ('late', (h['verdict'][0] == 'PASS') & (h['verdict'][1] == 'REJECT')),
                       ('remaining', h['verdict'][1] == 'PASS')]:
        examples[name] = None
        if (flag & missed).any():
            i, side, j = np.argwhere(flag & missed)[0].tolist()
            examples[name] = dict(history=i, event=str(event[i]), side=side, length=old.fb.LENGTH[j],
                risk=float(table['H_risk'][i, side, j]), initial=str(base[i, side, j]),
                steps=[dict(side=int(q//9), tile=int(a['ids'][i, q//9, q % 9]),
                            measured=r.tolist(), after=str(v[side, j]))
                       for q, r, v in zip(h['plan'][:, i], h['reply'][:, i], h['verdict'][:, i], strict=True)])
    result['examples'] = examples
    return result, d.seal(out/'private.npz', dict(y=y, event=event, base=base, ids=a['ids']))


def main(out, root, bounds, prior):
    train.settings('cpu')
    data, a, counts, meta = inputs(root, bounds, prior)
    params, table = fit(out, data, counts)
    pred = d.seal(out/'predictions.npz', table)
    table = old._npz(out/'predictions.npz', pred, table.keys())
    receipts, decisions, pin = run(out, a, counts, table, prior, meta)
    metrics, private = report(out, root, a, table, receipts, decisions, counts)
    dump(out/'done.json', dict(script=digest(__file__), predictions=pred, decisions=pin,
        private=private, sources=[PREV, old.BANK, d.RUNS], training=dump(out/'training.json', params),
        summary=dump(out/'summary.json', metrics)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
