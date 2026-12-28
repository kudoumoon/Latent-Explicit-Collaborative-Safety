"""C22-E3. Preserve the forward reachable set at the next observation, without that response."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from . import essential as a
from . import retain as e
from . import renew as d
from . import segment as b

E2 = '27aa31f982ae2845f5319471bb53dc6125a7ffd9096fc10455b227529028f5c2'


def obligations(p, q, free, connect):
    """free marks exclusions. The edge radius is symmetric in source and destination."""
    image = connect(p & ~free, q)
    need = connect(q & ~image, p)
    require(not (need & ~free).any(), 'non-symmetric reachability')
    return need, image


def connect(sources, candidates):
    return d.c.reachable(d.grid(), sources, candidates, .25*b.b.V, b.expiry.HALF)


def retention(start, plan, replies, old):
    result = {k: old[k].copy() for k in ('first', 'index', 'mandatory', *e.TAGS)}
    costs = old['costs'][:, :2]
    prices = np.full(len(costs), -1, int)
    witnesses = np.zeros((len(costs), 64), bool)
    for n, (f, r) in enumerate(old['index']):
        stop, full = costs[n]
        if stop < 0:
            continue
        bits, halt, path, p, cells = a.problem(start, plan, replies, f, r)
        i, side, j = plan['rows'][r]
        q = b.necessary(j, .75, .625)
        excluded = np.zeros_like(p)
        excluded[cells] = bits.any(0)
        required, image = obligations(p, q, excluded, connect)
        chosen = a.minimum(bits[:, (required | halt)[cells]])
        prices[n] = len(chosen)
        witnesses[n, chosen] = True
        require(stop <= prices[n] <= full, 'minimum price order')
        available = np.ones_like(path)
        if len(chosen):
            available = b.possible(tuple(start['axes'][i, side]), plan['columns'][r, chosen],
                                   replies[e.SCENES[f]+'_near_two__xyz'][r, chosen])
        require(not (available & halt).any()
                and np.array_equal(image, d.carry(j, .75, .625, path & available, .375)),
                'independent forward reconstruction')
        if prices[n] <= 16 < full:
            for tag in e.TAGS:
                result[tag][n] = a.extend(chosen, old[tag][n])
        for tag in e.TAGS:
            retained = result[tag][n, :16]
            reachable = np.ones_like(p)
            reachable[cells] = ~bits[retained].any(0)
            same = np.array_equal(image, d.carry(j, .75, .625, path & reachable, .375))
            protected = not (reachable & halt).any()
            require(same == (not (required & reachable).any())
                    and protected == (stop <= 16)
                    and (same and protected) == (prices[n] <= 16), 'retained image')
    result.update(prices=prices, costs=costs, witnesses=witnesses)
    return result


def check_pairs(archive, stats, learned, grant, states):
    baseline = b.replay.load(archive, E2, 'decisions')
    old_grant = b.replay.load(archive, E2, 'grants')
    offline = b.replay.load(archive, E2, 'offline')['rows']
    outward = e.SCENES.index('outward')
    for name, tag, k in a.ARMS:
        require(np.array_equal(grant[name], old_grant[name]), 'unexpected change of admission')
        for f, scene in enumerate(e.SCENES):
            where = learned['index'][:, 0] == f
            ids = learned['index'][where, 1]
            price = learned['prices'][where]
            exact = (price >= 0) & (price <= k)
            changed = exact & (learned['costs'][where, 1] > k)
            old, new = baseline[name][f], states[name][f]
            if k == 16:
                require(np.array_equal(states['greedy_64'][f, ids[exact]], new[ids[exact]])
                        and np.array_equal(old[ids[~changed]], new[ids[~changed]]), 'isolated contrast')
            else:
                require(np.array_equal(old, new), 'anchor contrast')
            gain = (new == 'PASS') & (old != 'PASS')
            loss = (new != 'PASS') & (old == 'PASS')
            require(not loss.any(), 'lost pass despite identical projection')
            stats[name][scene].update(same_image_possible=int(exact.sum()),
                                      additional_exact=int(changed.sum()), gain=int(gain.sum()),
                                      loss=int(loss.sum()))
    row_map = {idx: n for n, (f, idx) in enumerate(learned['index']) if f == outward}
    price = np.array([learned['prices'][row_map[r]] for r in offline[:, 0]])
    require(np.all(price >= offline[:, 4]), 'future-assisted lower bound')
    return dict(histogram=np.bincount(price, minlength=65).tolist(),
                full=int((price <= 16).sum()), n=len(price),
                by_family=np.bincount(offline[price <= 16, 1]//36, minlength=3).tolist())


def main(out, source, archive):
    start = e.read(source, 'start', ('axes', 'initial', 'grant'))
    plan = e.subset(e.read(source, 'requests'), 'near_two__')
    replies = e.read(source, 'initial', [s+'_near_two__xyz' for s in e.SCENES])
    old = b.replay.load(archive, E2, 'selection')
    require(np.all(plan['t'] == .375) and np.all(plan['q'] == .5)
            and np.array_equal(plan['rows'], np.argwhere(start['initial'] == 'UNKNOWN')), 'clock')
    result = retention(start, plan, replies, old)
    seal = dict(parent=e.PIN, prior=E2, selection=b.d.seal(out/'selection.npz', result))
    grant = e.permitted(start, plan, replies, result, arms=a.ARMS)
    seal['grants'] = b.d.seal(out/'grants.npz', grant)
    states = e.replay(source, start, plan, replies, result, grant, arms=a.ARMS)
    seal['decisions'] = b.d.seal(out/'decisions.npz', states)
    stats = e.score(source, start, plan, result, grant, states, arms=a.ARMS)
    costs = check_pairs(archive, stats, result, grant, states)
    seal['summary'] = dump(out/'summary.json', dict(policies=stats, support=costs))
    dump(out/'done.json', seal)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
