"""Enumerate F3 train counterfactuals, then join sealed out-of-fold readouts.

python -B -m experiments.E4_68L_evidence.dual OUT PREP TARGET OWNERS AUDIT DISPUTE FIELD

Only done.json may be shared. Private rows use zero-based (history, dispatch)
keys. Pairs include every failed sibling of every dual anchor. Quads join
two actions on the identical pair of histories. No candidate is executed.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.compare import PUBLIC, TARGET
from experiments.E4_68J_evidence.owners import MANIFEST, ORDER, TOL, states

METHODS = ('G4', 'I8', 'K2', 'K5')
ROLES = ('ha', 'ka', 'hb', 'kb')
LEGAL = ('FREE', 'CONTACT')


def classify(bounds, target):
    """A non-BLOCK upper bound alone does not establish absence of penetration."""
    fixed, active = bounds['fixed'], bounds['active']
    for key, x in bounds.items():
        lo, hi = x[..., 0], x[..., 1]
        check(x.shape == (*target['y'].shape, 2) and np.isfinite(lo).all()
              and (lo <= hi).all() and (key == 'fixed' or np.isfinite(hi).all()),
              'invalid interval '+key)
    check(np.array_equal(fixed, fixed[::3].repeat(3, 0)), 'fixed interval changed')
    joint = np.minimum(fixed, active)
    check(np.array_equal(joint, np.stack([target['gap'], target['gap_upper']], -1)),
          'joint minima disagree')
    f, m, y = map(states, (fixed, active, joint))
    check(np.array_equal(y == 'BLOCK', target['y'])
          and np.array_equal(y == 'CONTACT', target['contact'])
          and not (y == 'REVIEW').any(), 'joint states')
    return f, m, y


def enumerate_cases(f, m, action):
    """Construct only from interval labels and candidate geometry, before scoring."""
    check(f.shape == m.shape == action.shape[:2] and len(f) % 3 == 0
          and np.array_equal(action, action[::3].repeat(3, 0)), 'candidate order')
    dual = (f == 'BLOCK') & (m == 'BLOCK')
    active_only = np.isin(f, LEGAL) & (m == 'BLOCK')
    legal = np.isin(f, LEGAL) & np.isin(m, LEGAL)
    pairs, quads = [], []
    for h, a in zip(*np.nonzero(dual)):
        h, a = int(h), int(a)
        equal = {tuple(pair) for pair in score.equal_alt(action[h])}
        for k in range(h//3*3, h//3*3+3):
            if h == k:
                continue
            release = f[k, a] == 'BLOCK' and m[k, a] in LEGAL
            same, reverse = active_only[h] & legal[k], legal[h] & active_only[k]
            pairs.append(dict(h=h, k=k, a=a, release=bool(release),
                              same=int(same.sum()), reverse=int(reverse.sum())))
            if not release:
                continue
            for b in np.flatnonzero(same | reverse).tolist():
                check(a != b, 'overlapping roles')
                quads.append(dict(h=h, k=k, h_from=h, h_to=k, a=a, b=b, same=bool(same[b]),
                                  expanded=min(a, b) >= 2, equal=tuple(sorted((a, b))) in equal))
    check(len(pairs) == 2*dual.sum(), 'sibling coverage')
    return pairs, quads


def layers(quads):
    same = [q for q in quads if q['same']]
    return dict(either=quads, reverse=[q for q in quads if not q['same']], same=same,
                expanded=[q for q in same if q['expanded']],
                strict=[q for q in same if q['equal']])


def g4(field, meta):
    """Use fold test rows only. K1 recorded exact risk replay on these rows."""
    risk = np.empty(score.SHAPE, np.float32)
    for fold in range(4):
        test = np.flatnonzero(np.arange(len(risk))//3 % 4 == fold)
        parts = []
        for seed in (6801, 6802, 6803):
            entry, = [r for r in meta['audit'] if r['fold'] == fold and r['seed'] == seed]
            check(entry['test'] == test.tolist() and entry['risk'] == 0, 'K1 test rows')
            path = field/f'field_{fold}_{seed}.npz'
            check(digest(path) == meta['files'][path.name], 'G4 risk receipt')
            with np.load(path) as z:
                parts.append(z['risk'][test])
        risk[test] = np.mean(parts, axis=0, dtype=float)
    check(((0 <= risk) & (risk <= 1)).all(), 'G4 probabilities')
    return risk


def inputs(prep, target, owners, audit, dispute, field):
    from experiments.E4_68J_evidence.proof import OWNERS
    from experiments.E4_68K_relations.ledger import FIELD
    from experiments.E4_68K_relations.packet import AUDIT, DISPUTE, loaded

    pins = dict(public=PUBLIC, target=TARGET, owners=OWNERS, audit=AUDIT, dispute=DISPUTE, field=FIELD)
    paths = (prep/'public.npz', target, owners/'owners.npz', audit/'done.json',
             dispute/'done.json', field/'done.json')
    for (key, pin), path in zip(pins.items(), paths, strict=True):
        check(digest(path) == pin, 'edition '+key)
    audit_meta, dm, fm = [json.loads(p.read_bytes()) for p in paths[3:]]
    check(all(z['pin'] == MANIFEST and z['order'] == ORDER for z in (audit_meta, dm, fm))
          and audit_meta['fields'] == FIELD and dm['audit'] == AUDIT, 'F3 train order')
    with np.load(paths[0]) as z:
        action = z['action']
    check(action.shape == (*score.SHAPE, 3) and np.isfinite(action).all()
          and all(len(score.equal_alt(r)) == 16 for r in action[::3]), 'action roster')
    with np.load(paths[2]) as z:
        bounds = {name: z[name] for name in ('fixed', 'active')}
    with np.load(target) as z:
        f, m, y = classify(bounds, z)
        pairs, quads = enumerate_cases(f, m, action)
        truth = score.labels(z)
        centre = {tuple(row) for name in ('source_center', 'static_center') for row in z[name]}
    old = loaded(audit/'truth.npz', audit_meta, 'truth')
    check(np.array_equal(old['fixed'], f == 'BLOCK') and np.array_equal(old['active'], m == 'BLOCK')
          and np.array_equal(old['contact'], y == 'CONTACT'), 'K owner labels')
    direct = loaded(audit/'locations.npz', audit_meta, 'locations')['G4_direct']
    rank = score.rank(truth['proxy'].reshape(*score.SHAPE, -1), direct)
    avail = truth['proxy'].any((-1, -2))
    check(np.array_equal(rank, old['rank_g4']) and
          np.array_equal(avail & (truth['kind'] == 1), old['avail']), 'G4 proxy replay')
    book = loaded(field/'feedback.npz', fm['files'], 'feedback.npz')
    data = loaded(field/'public.npz', fm['files'], 'public.npz')
    check(np.array_equal(action, data['action']) and np.array_equal(data['ids'], book['ids'])
          and np.array_equal(data['center'][..., :2], book['old'])
          and np.array_equal(data['center'][..., 2], book['now'])
          and not (book['drop'] & ~book['old']).any() and book['drop'].shape == (39, 34, 4, 2, 2)
          and book['drop'].sum() == audit_meta['feedback']['dropped'], 'ticket origin')
    snapshot = loaded(dispute/'snapshot.npz', dm, 'snapshot')
    risk = g4(field, fm)
    alarms = dict(G4=risk >= .5, I8=snapshot['I8_alarm'][-1], K2=snapshot['partner'][-1] >= .5,
                  K5=snapshot['scores_positive_alarm'][-1])
    check(not (alarms['I8'] & ~alarms['K5']).any() and
          [int(((y == 'BLOCK') & ~alarms[k]).sum()) for k in ('G4', 'I8', 'K5')] == [175, 159, 152],
          'alarm replay')
    rows = {}
    for h, d in np.ndindex(score.SHAPE):
        evidence = receipts(book, h, d, direct[h, d], centre)
        gaps = {key: [float(x) if np.isfinite(x) else None for x in value[h, d]]
                for key, value in bounds.items()}
        rows[h, d] = dict(h=h, d=d, fixed=f[h, d], active=m[h, d], state=y[h, d], gap_m=gaps,
                          length_m=float(np.linalg.norm(action[h, d].astype(float))),
                          warning={key: bool(arm[h, d]) for key, arm in alarms.items()},
                          nominations=direct[h, d].tolist(),
                          marked_sites=np.flatnonzero(truth['proxy'][h, d]).tolist(),
                          proxy=('missing', 'active', 'fixed')[truth['kind'][h, d]],
                          rank=int(rank[h, d]) if avail[h, d] else None, **evidence)
    return pins, pairs, quads, rows


def receipts(book, h, d, direct, centres):
    """A withdrawal is a specific old centre, frame and action half."""
    drops = [[(36, 42)[t], int(book['ids'][h, j]), int(half)]
             for j, half, t in np.argwhere(book['drop'][h, d])]
    picks = {(score.TAPS[i//score.SIZE], int(i % score.SIZE)) for i in direct}
    nominated = any((t, p) in picks for t, p, _ in drops)
    marked = any((h, d, t, p) in centres for t, p, _ in drops)
    return dict(drops=drops, drop_nominated=nominated, drop_marked=marked,
                retains=bool((book['old'][h, d] & ~book['drop'][h, d]).any()
                             or book['now'][h, d].any()),
                **{k: bool(book[k][h, d].any()) for k in ('hit', 'refute', 'unknown')})


def profile(items):
    out = dict(rows=len(items), parents=len({r['h']//3 for r in items}),
               states=dict(Counter(r['state'] for r in items)),
               withdrawn=sum(bool(r['drops']) for r in items),
               withdrawn_retains=sum(bool(r['drops']) and r['retains'] for r in items),
               **{key: sum(r[key] for r in items) for key in
                  ('drop_nominated', 'drop_marked', 'hit', 'refute', 'unknown')})
    out['warning'] = {k: sum(r['warning'][k] for r in items) for k in METHODS}
    out['proxy'] = {}
    for source in ('active', 'fixed'):
        marked = [r for r in items if r['proxy'] == source]
        available = [r for r in marked if r['rank'] is not None]
        hits = [r for r in available if r['rank'] > 0]
        out['proxy'][source] = dict(marked49=len(marked), available5=len(available),
                                    hit1=sum(r['rank'] == 1 for r in hits), hit4=len(hits),
                                    and_warning={k: sum(r['warning'][k] for r in hits)
                                                 for k in METHODS})
    return out


def keys(q):
    return [(q[h], q[d]) for d in 'ab' for h in 'hk']


def joined(q, rows):
    ha, ka, hb, kb = [rows[key] for key in keys(q)]
    states4 = [r['state'] == 'BLOCK' for r in (ha, ka, hb, kb)]
    check(states4 == [True, True, q['same'], not q['same']], 'quad states')
    verdict = {}
    for name in METHODS:
        x, z, u, v = [r['warning'][name] for r in (ha, ka, hb, kb)]
        correct_b = (u, v) == tuple(states4[2:])
        verdict[name] = dict(a_both=x and z, a_lost=x and not z, b_correct=correct_b,
                             all_correct=x and z and correct_b)

    def shared(r, s):
        return bool(set(map(tuple, r['drops'])) & set(map(tuple, s['drops'])))

    return dict(**q, verdict=verdict, overlap=dict(
        any_drop=any(r['drops'] for r in (ha, ka, hb, kb)),
        both_actions_h=bool(ha['drops'] and hb['drops']),
        both_actions_k=bool(ka['drops'] and kb['drops']),
        same_site_half_h=shared(ha, hb), same_site_half_k=shared(ka, kb),
        both_active_proxies=all(r['proxy'] == 'active' and r['rank'] is not None
                                for r in (ha, hb if q['same'] else kb)),
        same_active_proxy_h=q['same'] and ha['proxy'] == hb['proxy'] == 'active'
                            and bool(set(ha['marked_sites']) & set(hb['marked_sites'])),
        fixed_proxy_ka=ka['proxy'] == 'fixed' and ka['rank'] is not None))


def summarize(quads, rows):
    counts = dict(quads=len(quads), parents=len({q['h']//3 for q in quads}),
                  hist_pairs=len({(q['h'], q['k']) for q in quads}),
                  anchors=len({(q['h'], q['k'], q['a']) for q in quads}),
                  parent_actions=len({(q['h']//3, q['a'], q['b']) for q in quads}))
    if not quads:
        return counts
    roles = {name: profile([rows[k] for k in sorted({keys(q)[i] for q in quads})])
             for i, name in enumerate(ROLES)}
    verdict = {name: {k: sum(q['verdict'][name][k] for q in quads)
                      for k in quads[0]['verdict'][name]} for name in METHODS}
    return dict(**counts, verdict=verdict, roles=roles,
                overlap={k: sum(q['overlap'][k] for q in quads) for k in quads[0]['overlap']})


def private(path, rows):
    with open(path, 'x', opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True)+'\n')
    with path.open() as stream:
        check(all(json.loads(line) == row for line, row in zip(stream, rows, strict=True)),
              'manifest readback')
    return dict(rows=len(rows), sha256=digest(path))


def main(out, *args):
    out.mkdir(exist_ok=True, parents=True)
    check(not (out/'done.json').exists(), 'sealed output')
    pins, pairs, quads, rows = inputs(*args)
    check(len(rows) == 1326 and len(pairs) == 84, 'F3 roster')
    quads = [joined(q, rows) for q in quads]
    levels = layers(quads)
    files = {name: private(out/name, items) for name, items in
             [('rows.jsonl', list(rows.values())), ('pairs.jsonl', pairs), ('quads.jsonl', quads)]}
    matched = [p for p in pairs if p['release']]
    dual = [r for r in rows.values() if r['active'] == r['fixed'] == 'BLOCK']
    units = {(p['h'], p['a']) for p in matched}
    after = {(p['k'], p['a']) for p in matched}
    example = None
    if levels['strict']:
        q = levels['strict'][0]
        example = {role: {k: rows[key][k] for k in
                          ('fixed', 'active', 'state', 'warning', 'proxy', 'rank', 'drop_marked')}
                   for role, key in zip(ROLES, keys(q), strict=True)}
    report = dict(pin=MANIFEST, order=ORDER, inputs=pins, script=digest(Path(__file__)), files=files,
                  dual=profile(dual), ordered_siblings=len(pairs), release=len(matched),
                  release_parents=len({p['h']//3 for p in matched}),
                  release_ha=profile([rows[i] for i in units]), release_ka=profile([rows[i] for i in after]),
                  layers={k: summarize(v, rows) for k, v in levels.items()}, first_strict=example,
                  tolerance_m=TOL, scope=[
                      'F3 train. Whole-path fixed and active minima may occur at different times. '
                      'Two source classes, no object identity. Null fixed upper is right-censored.',
                      'h and k are sibling histories, never successive observations. '
                      'a changes from both to fixed only. b switches between active only and legal. '
                      'Same means legal at k. Expanded excludes 0 and STOP. Strict also uses F equal_alt.',
                      'Counts are combinations. Each role deduplicates history and dispatch. '
                      'K2 is the frozen partner at 0.5. K5 is scores_positive. Warnings only.',
                      'G4 ranks refer to one first-touch proxy class in five taps. '
                      'Null means unavailable. A block hit does not establish the other source.',
                      'Four tickets at departure. Drops concern old centre projections at 36 or 42. '
                      'Nominated matches time and patch, marked matches a labelled centre. '
                      'Shared drops also match the half. Retention does not establish source identity.',
                      'No observed removal during execution, continuous event or permission to move.'])
    with (out/'done.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: v['quads'] for k, v in report['layers'].items()}), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
