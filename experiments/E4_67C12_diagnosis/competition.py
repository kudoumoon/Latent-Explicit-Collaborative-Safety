"""C12-E. Which locations can change the address term? No new predictions."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.foreground_score import read_blind
from experiments.E4_67C11_value.intake import load, dump, digest
from experiments.E4_67C11_value.loc_metrics import _select
from experiments.E4_67C11_value.v3_adapter import reduced
from experiments.E4_67C11_value.panels import registration
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.ray_extract import _npz
from .contrast import (D3, B4, VOTES, EVAL, HEADS, COUNT, TOL, check, panels, signs,
                       response, archive)
from .exchange import history_ids, macro, split, flip

C12D = '38e4d0fb9f046872aa3045c64853fd4da28e3827eaceab4b8c15519bc11bac39'


def normalize(x, order, up):
    k, sub = reduced(x['K_rgb'], x['depth_m'])
    inputs = (x['K_rgb'], k, x['t_s'], x['camera_cv'], np.asarray(up),
              x['request_cv'][order], x['actions_m'][order], x['depth_m'][-1])
    return inputs, sub


def geometry(base, views, groups, across, decision):
    records = receipt(base)
    votes = {}
    for g in groups:
        for pos, h in enumerate(g):
            r, order, v = views[h]
            entry = records[r['index']]
            inputs, depth = normalize(load(base, entry), order, entry['calibration']['up'])
            if pos == 0:
                ref = inputs
            require(all(np.array_equal(x, y) for x, y in zip(ref, inputs)), 'registered paths')
            row, col = np.divmod(v['pixel'], 80)
            z = depth[v['tick'], row, col]
            require((z > .05).all() and (z < 100).all(), 'measured source')
            for a, mask in enumerate(v['hit']):
                sources = {(int(t), int(p), float(d)) for t, p, d in
                           zip(v['tick'][mask], v['pixel'][mask], z[mask])}
                current = bool(v['current'][a])
                require(bool(sources or current) == decision[h, a], 'V3 support')
                votes[34*h+a] = (sources, current)
    double = decision.ravel()[across].all(1)
    require(double.sum() == 94, 'V3 both reject')
    ledger = []
    for u, v in across:
        x, now_x = votes[u]
        y, now_y = votes[v]
        same = x & y
        shared = {p[:2] for p in x} & {p[:2] for p in y}
        ledger.append([len(x), len(y), now_x, now_y, len(shared), len(same),
                       bool(x and x == y), bool(x-y or now_x), bool(y-x or now_y)])
    return double, np.array(ledger, dtype=int)


def old_support(table):
    x, y, a, b, where, same, identical, rem_i, rem_j = table.T
    return dict(n=len(x), current_i=int(a.sum()), current_j=int(b.sum()),
                both_have_old=int(((x > 0) & (y > 0)).sum()),
                common_address=int((where > 0).sum()), common_exact=int((same > 0).sum()),
                identical_nonempty=int(identical.sum()),
                remaining={k: int(n) for k, n in Counter(
                    f'{i}{j}' for i, j, m in zip(rem_i, rem_j, same) if m).items()})


def four_plans(logits, support):
    i, j = logits
    ab = np.where(support, i, j)
    ba = np.where(support, j, i)
    plans = _select(np.stack([i, ab, ba, j]))[1].reshape(4, 12, 12)
    slots = support[plans].sum(-1)
    for u, v in [(0, 1), (2, 3)]:
        for a, b in zip(plans[u], plans[v]):
            x, y = a[support[a]], b[support[b]]
            n = min(len(x), len(y))
            require(np.array_equal(x[:n], y[:n]), 'active prefix')
    return plans, slots


def tallies(votes, plans):
    # [physical arm, 4 mixtures, time third, 4 slots x 12 addresses, 18 bits]
    return votes[:, plans].reshape(2, 4, 3, 48, 18).sum(3).reshape(2, 4, 54)


def paired(rows, scores, bank, beta, seen, ref):
    import math
    home = _select(scores)[1]
    ledger = []
    for t, r in enumerate(rows):
        arms = r[:2]//34
        votes = np.unpackbits(bank[r], axis=-1).reshape(-1, COUNT, 18).astype(np.int8)
        vote = votes[:2] if len(r) == 2 else votes[:2]-votes[2:]
        require(np.array_equal(vote[0], vote[1]) == seen[t], 'original equality')
        support = vote.any((0, 2))
        plans, slots = four_plans(scores[arms], support)
        require(np.array_equal(plans[[0, 3]].reshape(2, -1), home[arms]), 'endpoint plans')
        counts = tallies(vote, plans)
        ds = np.array([[math.fsum(row) for row in a] for a in counts*beta])
        address = ds[:, 0]-ds[:, 3]
        require(np.allclose(address, ref[t], atol=1e-10, rtol=0), 'D address')
        # Hold S inside scores fixed at each value, change only the complement.
        seat = (slots[[0, 2]] != slots[[1, 3]]).any(-1)
        change = (counts[:, [0, 2]] != counts[:, [1, 3]]).any(-1)
        output = abs(ds[:, [0, 2]]-ds[:, [1, 3]]) > TOL
        require((~change | seat).all() and (~output | change).all(), 'seat containment')
        ledger.append((slots, counts, ds, seat, change, output, int(support.sum())))
    return {k: np.stack(column) for k, column in zip(
        ('slots', 'counts', 'scores', 'seat', 'change', 'output', 'n_support'), zip(*ledger))}


def summarize(q, subset, ids):
    h = {k: a[subset] for k, a in q.items()}
    stages = dict(n=len(h['seat']), seats=int(h['seat'].any(1).sum()),
                  counts=int(h['change'].any((1, 2)).sum()),
                  score=int(h['output'].any((1, 2)).sum()))
    for j, name in enumerate(['i', 'j', 'mean']):
        s = h['scores'][:, j] if j < 2 else h['scores'].mean(1)
        effects = split(*s.T)
        outside, inner = effects['depth'], effects['address']
        u, v = effects['depth_i'], effects['depth_j']
        row = dict(outer=signs(outside), inner=signs(inner), interaction=signs(effects['interaction']),
                   outer_at_i=signs(u), outer_at_j=signs(v), reversals=int(flip(u, v).sum()),
                   only_outer=int(((abs(outside) > TOL) & (abs(inner) <= TOL)).sum()),
                   both_nonzero=int(((abs(outside) > TOL) & (abs(inner) > TOL)).sum()),
                   net_cancel=int(((abs(outside) > TOL) & (abs(effects['total']) <= TOL)).sum()))
        if subset.all():
            row.update(macro_outer_sensitive=macro((abs(u) > TOL) | (abs(v) > TOL), ids),
                       macro_outer_plus=macro(outside > TOL, ids))
        stages[name] = row
    return stages


def main(out, bridge, table, votes, writer, screen, prep, base, source, exchange):
    d = check(exchange, C12D)
    require(digest(exchange/'private.npz') == d['private'], 'C12-D seal')
    with np.load(exchange/'private.npz', allow_pickle=False) as f:
        prior = dict(f)
    meta = check(bridge, D3)
    designs = meta['designs']
    x = _npz(bridge/'design.npz', meta['design'], designs)
    w = _npz(bridge/'weights.npz', meta['weights'],
             [s+'_'+k for s in ('joint', 'binary') for k in designs])
    r = _npz(table/'evaluation.npz', check(table, EVAL)['private'], ('ix', 'y', 'gate', 'scene'))
    rows, _ = panels(r['ix'], r['y'], r['gate'])
    del rows['within']
    views, groups, _ = registration(prep, base, source)
    both, g = geometry(base, views, groups, rows['across'], prior['v3'])
    scores = read_blind(writer, B4, screen)
    bank = response(votes, archive(votes, VOTES), np.stack([v['actions'] for _, _, v in views]),
                    None, x['full'])
    result = dict(geometry=old_support(g[both]))
    data = dict(both=both, sources=g)
    for name, panel in rows.items():
        require(np.array_equal(panel, prior[name]), 'C12-D panel')
        ids = history_ids(r['ix'], r['scene'], panel)
        same = prior[name+'_same']
        for k in HEADS:
            key = 'joint_'+k+'_'+name
            ref = np.stack([prior[key+'_address_'+a] for a in ('i', 'j')], -1)
            q = paired(panel, scores[k], bank, w['joint_'+k], same, ref)
            changed = same & (abs(prior[key+'_total']) > TOL)
            require(changed.sum() == (13 if name == 'across' else 8), 'D active')
            result[key] = {tag: summarize(q, scope, ids) for tag, scope in
                           [('all', np.ones_like(same)), ('equal', same), ('active', changed)]}
            data.update({key+'_'+n: a for n, a in q.items()})
            print(key, flush=True)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    parents = [digest(p/'done.json') for p in (bridge, table, votes, writer, screen, prep,
                                               base, source, exchange)]
    dump(out/'done.json', dict(parents=parents, summary=dump(out/'summary.json', result),
                               private=digest(out/'private.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
