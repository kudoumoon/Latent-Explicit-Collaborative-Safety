"""C21-I. Frozen C17 readouts, matched-slot sibling interventions, CF development only."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from wms.safemove import require
from experiments.E4_67C9_motion import metrics as c9
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C16_value import decision, score as c16
from experiments.E4_67C17_intent import focus as e, natural as b

E1 = 'd766df75811c2426036db85a6ba7ce8387f73a47e3d484f5343e234ce5c6871d'
E2 = '588e160033578b6111ab1785f2f32beb3d037755c731fe3df0d38d531d40ae7a'
K = 4
CELLS = b.affinity.CELLS
INTERVENTIONS = ('swap', 'wrong', 'strength', 'choice')
PARENTS = dict(field=b.tokens.FIELD, tokens=b.TOKENS, focus=E1, blind=e.B1, score=E2)


def roster(ix, actions):
    """Discard branch order. Both cyclic assignments together cover all directed pairs."""
    require(ix.shape == (30, 3, 34) and np.array_equal(np.sort(ix.ravel()), np.arange(3060))
            and (ix//34 == ix[:, :, :1]//34).all() and (ix % 34 == ix[:, :1] % 34).all(),
            'anonymous history/candidate permutation')
    groups = np.sort(ix[:, :, 0]//34, axis=1)
    require((actions[groups] == actions[groups[:, :1]]).all(), 'sibling movement mismatch')
    donors = np.empty((2, 90), int)
    for k in range(2):
        donors[k, groups] = np.roll(groups, k+1, axis=1)
    return donors


def exchange(ids, other, time, lag, h, v):
    """Exchange only matched slot/pixel features. Unmatched addresses remain untouched."""
    require(len(np.unique(ids)) == len(ids) and len(np.unique(other)) == len(other)
            and h.shape == v.shape and len(ids) == len(other) == len(h), 'slate')
    keys, dst, src = np.intersect1d(ids, other, return_indices=True)
    require(np.array_equal(time[dst], lag[src]), 'different historic time')
    mapping = np.full((2, len(ids)), -1, int)
    mapping[0, dst] = src
    for slot in np.unique(keys//CELLS):
        use = keys//CELLS == slot
        mapping[1, dst[use]] = np.roll(src[use], 1)
    aligned, wrong = h.copy(), h.copy()
    aligned[dst] = v[src]
    wrong[dst] = v[mapping[1, dst]]
    return aligned, wrong, mapping


def top(scores):
    require(np.isfinite(scores).all(), 'address score')
    return np.argsort(-scores, axis=-1, kind='stable')[..., :K]


def intervention(phi, info, movement, old, new, weights):
    """Split risk response into changed score profile and changed selected geometry."""
    fixed = [movement, e.ordinary(phi)]
    before, after = (e.focused(phi, info, x) for x in (old, new))
    strength = e.readout([*fixed, after[0], *before[1:]], weights)
    choice = e.readout([*fixed, before[0], *after[1:]], weights)
    return strength, choice


def blind(field, bank, focus, prior, donors, x):
    fm, tm = (check(p, pin)['records'] for p, pin in ((field, b.tokens.FIELD), (bank, b.TOKENS)))
    w = e.model(focus, E1)
    prev, wb = b.sealed(prior, e.B1), b.model(prior, e.B1)
    ids, actions = x['ids'], x['actions']
    require(all(np.array_equal(x[k], prev[k]) for k in ('ids', 'actions')), 'B/E registration')
    risk = {k: x['logit__'+k] for k in e.READS}
    idx = {k: top(x['source__'+k]) for k in e.READS}
    for k in ('H', 'ray', 'rgb', 'Z'):
        risk['B_'+k], idx['B_'+k] = prev['logit__'+k], top(prev['source__'+k])
    del prev
    rows, visual = [], np.empty((*ids.shape, 2048))
    for i, key in enumerate(b.KEYS[b.N:]):
        name = key+'.npz'
        r = dict(zip(e.FIELDS, b.select(field/name, fm[key], e.FIELDS), strict=True))
        a, rays, h = b.select(bank/name, tm[key], ('ids', 'address', 'H'))
        b.tokens.layout(a)
        b._canonical(r['actions'])
        require(np.array_equal(a, ids[i]) and np.array_equal(a, r['id'])
                and np.array_equal(actions[i], r['actions']) and h.shape == visual[i].shape
                and np.isfinite(h).all(), 'history input')
        rows.append((r, rays[:, b.RAY_COLS]))
        visual[i] = h
    # The C17-B STOP probe contains exactly the history-independent intercept plus
    # its history-only terms. Restore the motion terms without any direction binding.
    motion = b.basis(actions, np.stack([rays[:1] for _, rays in rows]))[0]
    stop = ~actions.any(-1)
    require((stop.sum(1) == 1).all(), 'STOP')
    risk['action'] = wb['intercept']+(motion*wb['move']).sum(-1)
    risk['add'] = (risk['action']-wb['intercept'])+risk['B_H'][stop][:, None]
    times = np.stack([r['time'] for r, _ in rows])
    require((times[donors] == times[None]).all(), 'sibling slot clock')
    for j in (1, 2):
        for name in INTERVENTIONS:
            k = name+str(j)
            risk[k], idx[k] = np.empty_like(risk['H']), np.empty_like(idx['H'])
    mapping = np.empty((2, 90, 2, 144), int)
    changed = np.empty((2, 90, 144), bool)
    errors = np.zeros((90, 3))
    for i, (r, rays) in enumerate(rows):
        act, h = actions[i:i+1], visual[i]
        phi, ctx, aux = e.geometry(r, act[0])
        phi, info, context = phi[None], aux[None], np.column_stack([ctx, rays])[None]
        own = exchange(ids[i], ids[i], r['time'], r['time'], h, h)[0]
        base, z = e.predict(act, phi, context, info, own[None], w)
        errors[i, :2] = [np.max(abs(base[0]-x['source__H'][i])), np.max(abs(z[0]-risk['H'][i]))]
        require(np.array_equal(own, h) and np.array_equal(top(base)[0], idx['H'][i])
                and np.array_equal(z[0] >= 0, risk['H'][i] >= 0), 'frozen C17 E')
        for j, peer in enumerate(donors[:, i]):
            aligned, wrong, mapping[j, i] = exchange(ids[i], ids[peer], r['time'],
                                                     rows[peer][0]['time'], h, visual[peer])
            changed[j, i] = (h != aligned).any(-1)
            suffix = str(j+1)
            for name, v in [('wrong', wrong), ('swap', aligned)]:
                source, score = e.predict(act, phi, context, info, v[None], w)
                idx[name+suffix][i], risk[name+suffix][i] = top(source)[0], score[0]
            strength, choice = intervention(phi, info, motion[i:i+1], base, source, w)
            risk['strength'+suffix][i], risk['choice'+suffix][i] = strength[0], choice[0]
            idx['strength'+suffix][i], idx['choice'+suffix][i] = idx['H'][i], top(source)[0]
            errors[i, 2] = max(errors[i, 2], np.max(abs(strength+choice-z-score)))
    require(errors.max() < 1e-10 and all(np.isfinite(z).all() for z in risk.values()),
            'source, logit or additive decomposition regression')
    return dict(ids=ids, actions=actions, donors=donors, mapping=mapping, changed=changed,
                errors=errors, **{'risk__'+k: v for k, v in risk.items()},
                **{'idx__'+k: v for k, v in idx.items()})


def stable_rectangles(y, gate):
    """All non-A0 equal-length pairs with stable binary labels on both actions."""
    use = np.where(gate, y, -1)
    l, r = c9.PAIRS.T
    a, b0 = use[:, l], use[:, r]
    stable = (a == b0) & np.isin(a, [0, 1])
    same = c9.LENGTH[:, None] == c9.LENGTH
    choose = np.triu(same, 1) & (np.arange(len(c9.LENGTH))[:, None] >= 2)
    g, p, x, z = np.nonzero(stable[..., :, None] & stable[..., None, :] & choose)
    u, v = a[g, p, x], a[g, p, z]
    for name, keep in [('stable_free', (u+v) == 0), ('stable_mixed', u != v),
                       ('stable_block', (u+v) == 2)]:
        yield name, tuple(k[keep] for k in (g, p, l[p], r[p], np.where(u < v, z, x),
                                          np.where(u < v, x, z)))


def paired_values(values, key, rows, donors):
    """Use the actual other history of each rectangle, in both directions."""
    if key not in INTERVENTIONS:
        return values[key].ravel()[rows]
    a, b0 = (values[key+str(j)].ravel()[rows] for j in (1, 2))
    h = rows//34
    want = h[:, [1, 0, 3, 2]]
    use = donors[0, h] == want
    require(np.array_equal(~use, donors[1, h] == want), 'pair alignment')
    return np.where(use, a, b0)


def flags(s, target):
    ai, aj, bi, bj = s.T
    strict = c9.TOL
    first, second = ai-bi, aj-bj
    out = dict(four_correct=((s >= 0) == target).all(1),
               reversal=((first > strict) & (second < -strict)) |
                        ((first < -strict) & (second > strict)),
               history_contrast=(ai-aj > abs(bi-bj)+strict),
               both_rank=(first > strict) & (second < -strict),
               stable_rank=(first > strict) & (second > strict),
               all_rank=np.minimum.reduce([ai-aj, bj-bi, first, -second]) > strict,
               rank_tie=(abs(first) <= strict) | (abs(second) <= strict))
    return out


def cluster(g, p, scene, success):
    if len(g) == 0:
        return dict(n=0)
    pair, a, _ = c9._reduce(g*3+p, success[:, None])
    group, h, _ = c9._reduce(pair//3, a)
    scenes, avg, _ = c9._reduce(scene[group], h)
    leave = (avg.sum()-avg)/(len(avg)-1) if len(avg) > 1 else None
    return dict(n=len(g), pairs=len(pair), groups=len(group), scenes=len(scenes),
                pair_all=int((a == 1).sum()), pair_any=int((a > 0).sum()),
                macro=float(avg.mean()), by_scene=dict(zip(map(str, scenes), avg.ravel().tolist())),
                leave=None if leave is None else [float(leave.min()), float(leave.max())])


def relations(x, z, risk, hits, raw):
    y, gate, ix, scene = (z['data__'+k] for k in ('y', 'gate', 'ix', 'scene'))
    panels = {name: rect for name, rect, _ in c9._rectangles(y, gate)}
    panels.update(stable_rectangles(y, gate))
    result = {}
    for name, rect in panels.items():
        g, p, i, j, a, d = rect
        rows = np.column_stack([ix[g, i, a], ix[g, j, a], ix[g, i, d], ix[g, j, d]])
        raw['rows__'+name] = rows
        target = z['label'].ravel()[rows] == 'BLOCK'
        require(np.isin(z['label'].ravel()[rows], ['FREE', 'BLOCK']).all(), 'rectangle gate')
        if name.startswith('stable_'):
            primary = 'stable_rank' if name == 'stable_mixed' else 'four_correct'
        elif 'reverse' in name:
            primary = 'both_rank'
        else:
            primary = 'history_contrast'
        keys = [k for k in risk if not k.endswith(('1', '2'))]+list(INTERVENTIONS)
        base = flags(risk['H'].ravel()[rows], target)[primary]
        table = {}
        for key in keys:
            s = paired_values(risk, key, rows, x['donors'])
            outcome = flags(s, target)
            ok = outcome[primary]
            rec = {k: int(v.sum()) for k, v in outcome.items()}
            rec.update(H_gain=int((base & ~ok).sum()), H_loss=int((~base & ok).sum()),
                       cluster=cluster(g, p, scene, ok))
            if target.any() and (key in hits or key in INTERVENTIONS):
                h = paired_values(hits, key, rows, x['donors'])
                rec.update(ordered_with_proof=int((ok & (h | ~target).all(1)).sum()),
                           proof_all_danger=int((h | ~target).all(1).sum()))
            table[key] = rec
        distinct = np.unique(rows[target])
        arm = rows//34
        peer = arm[:, [1, 0, 3, 2]]
        direction = (x['donors'][1, arm] == peer).astype(int)
        corner_idx = x['idx__H'].reshape(-1, K)[rows]
        match = x['mapping'][direction, arm, 0] >= 0
        shared = np.take_along_axis(match, corner_idx, -1)
        result[name] = dict(primary=primary, n=len(rows), danger=len(distinct),
                            danger_top4_matched=int(shared[target].sum()),
                            danger_top4_total=shared[target].size,
                            on_slate=int(z['proof'].any(-1).ravel()[distinct].sum()),
                            unique_hits={k: int(v.ravel()[distinct].sum()) for k, v in hits.items()},
                            methods=table)
    require(result['reverse']['methods']['H']['cluster']['pairs'] == 8
            and result['main']['methods']['H']['cluster']['pairs'] == 59
            and result['reverse_a0_free']['methods']['H']['cluster']['pairs'] == 3
            and result['a0_reverse']['methods']['H']['cluster']['pairs'] == 7
            and result['main']['n'] == 415, 'C9 panel counts')
    return result


def coverage(x, idx, z):
    match = x['mapping'][:, :, 0] >= 0
    n = match.sum(-1)
    slots = match.reshape(2, 90, 12, 12).sum(-1)
    incident = np.take_along_axis(match[:, :, None, :], idx['H'][None], -1)
    changed = np.take_along_axis(x['changed'][:, :, None, :], idx['H'][None], -1)
    queries = {}
    for name, mask in [('moving', x['actions'].any(-1)), ('danger', z['label'] == 'BLOCK'),
                       ('undecided_danger', (z['label'] == 'BLOCK') & (z['v3'] == 'UNKNOWN'))]:
        q, c = incident[:, mask], changed[:, mask]
        queries[name] = dict(addresses=q.size, matched=int(q.sum()), changed=int(c.sum()),
                             no_match=int((~q.any(-1)).sum()), all_matched=int(q.all(-1).sum()))
    return dict(directed=n.size, addresses=match.size, matched=int(n.sum()),
                unmatched=int((~match).sum()), changed=int(x['changed'].sum()),
                min=int(n.min()), max=int(n.max()), no_match=int((n == 0).sum()),
                empty_slots=int((slots == 0).sum()), singleton_slots=int((slots == 1).sum()),
                top4=queries, errors=x['errors'].max(0).tolist())


def score(out, x, z):
    ix = z['data__ix']
    require(np.array_equal(x['donors'], roster(ix, x['actions']))
            and all(np.array_equal(x[k], z[k]) for k in ('ids', 'actions'))
            and np.array_equal(z['scene'][ix[:, :, 0]//34],
                               np.broadcast_to(z['data__scene'][:, None], (30, 3)))
            and z['proof'].dtype == bool and z['proof'].shape == (90, 34, 144), 'CF alignment')
    risk = {k[6:]: v for k, v in x.items() if k.startswith('risk__')}
    risk.update(G=z['risk__G'], X=z['risk__X'])
    idx = {k[5:]: v for k, v in x.items() if k.startswith('idx__')}
    hits = {k: np.take_along_axis(z['proof'], v, axis=-1).any(-1) for k, v in idx.items()}
    hits['dual_geo'] = z['query__dual_geo']
    require(np.array_equal(hits['H'], z['hit__H']) and np.array_equal(hits['geo'], z['hit__geo'])
            and np.array_equal(risk['H'], z['risk__H']), 'C17 replay')
    labels = {k: z['label'] == k for k in c16.LABELS}
    danger, free, scene = labels['BLOCK'], labels['FREE'], z['scene']
    can = x['actions'].any(-1) & (z['v3'] == 'UNKNOWN')
    require([int(v.sum()) for v in labels.values()] == [228, 2719, 11, 12, 90]
            and can.sum() == 2348 and (danger & can).sum() == 86, 'C17 denominators')
    queues = {k: c16.queues(decision.triage(v, can), can, K) for k, v in risk.items()}
    require(all(q.sum() == 352 for q in queues.values())
            and np.array_equal(queues['H'], z['queue__H']), 'C17 queue')
    raw = {'hit__'+k: v for k, v in hits.items()}
    raw.update({'queue__'+k: v for k, v in queues.items()})
    absolute, location, costs = {}, {}, {}
    scopes = dict(danger=danger, free=free, contact=labels['CONTACT'], pending=danger & can)
    for k, logit in risk.items():
        changed = (logit >= 0) != (risk['H'] >= 0)
        err = (expit(logit)-danger)**2
        absolute[k] = dict(brier=float(err[danger | free].mean()),
                           logit_changes=int(((abs(logit-risk['H']) > c9.TOL)
                                              & x['actions'].any(-1)).sum()),
                           alarms={l: int(((logit >= 0) & m).sum()) for l, m in labels.items()},
                           H_right={l: int((changed & (danger == (risk['H'] >= 0)) & m).sum())
                                    for l, m in scopes.items()},
                           H_wrong={l: int((changed & (danger != (risk['H'] >= 0)) & m).sum())
                                    for l, m in scopes.items()})
        q = queues[k]
        row = dict(selected=int(q.sum()), requests=int(q.sum())*K,
                   ties=c16.cutoff_ties(logit, can, K),
                   labels={l: int((m & q).sum()) for l, m in labels.items()},
                   matched=c16.paired(queues['H'], q, scene, danger & can), hit={})
        for arm, v in hits.items():
            row['hit'][arm] = int((v & q & danger).sum())
        key = k if k in hits else 'dual_geo'
        row['paired_own'] = c16.paired(queues['H'] & hits['H'], q & hits[key], scene, danger & can)
        costs[k] = row
    for k, v in hits.items():
        row = dict(hits=int((v & danger).sum()), pending=int((v & danger & can).sum()),
                   H_minus=c16.paired(hits['H'], v, scene, danger))
        if k in idx:
            change = (np.sort(idx[k], -1) != np.sort(idx['H'], -1)).any(-1)
            row['different_sets'] = int((change & x['actions'].any(-1)).sum())
        location[k] = row
    pairs = relations(x, z, risk, hits, raw)
    return dict(coverage=coverage(x, idx, z), sizes={k: int(v.sum()) for k, v in labels.items()},
                absolute=absolute, location=location, budget=costs, pairs=pairs), b.save(out, 'private', raw)


def main(out, field, bank, focus, prior, scored):
    stamp = check(scored, E2)
    require(stamp['stage'] == 'score' and stamp['parents']['blind'] == E1
            and stamp['parents']['B1'] == e.B1, 'C17 parentage')
    # This allowlist reads only the anonymous permutation before prediction.
    # The checksum covers the whole zip file, without extracting other members.
    ix, = b.select(scored/'private.npz', stamp['private'], ('data__ix',))
    base = e.sealed(focus, E1)
    x = blind(field, bank, focus, prior, roster(ix, base['actions']), base)
    sealed = b.save(out, 'predictions', x)
    print('sealed predictions', sealed, flush=True)
    x = b._npz(out/'predictions.npz', sealed, x.keys())
    names = ('ids', 'actions', 'scene', 'label', 'v3', 'proof', 'query__dual_geo',
             'data__ix', 'data__y', 'data__gate', 'data__scene', 'hit__H', 'hit__geo',
             'risk__H', 'risk__G', 'risk__X', 'queue__H')
    z = dict(zip(names, b.select(scored/'private.npz', stamp['private'], names), strict=True))
    report, private = score(out, x, z)
    dump(out/'done.json', dict(parents=PARENTS, script=digest(__file__), predictions=sealed,
                               private=private, summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
