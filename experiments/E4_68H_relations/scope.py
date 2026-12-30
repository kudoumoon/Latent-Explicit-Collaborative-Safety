"""Independently verify clipped provenance before interpreting model predictions."""
from pathlib import Path
import sys

import numpy as np

from .replay import (digest, seal, labels, addresses, read, take, physical, coverage, r,
                     purchases, TICKETS, PUBLIC, budgets, masks, private_csv)


def audit_points(path, book):
    with np.load(path) as p:
        def unpack(key):
            return np.unpackbits(p['pixels_'+key], axis=-1).astype(bool)
        hit, clear, blocked = map(unpack, ('conflict', 'cleared', 'unknown'))
    keep = np.arange(144) != 78
    r.check(not (clear & (~hit | blocked)).any()
            and np.array_equal(hit[..., :2, 78], book['old'])
            and np.array_equal(clear[..., :2, 78], book['drop'])
            and np.array_equal(hit[..., 2, 78], book['now'])
            and np.array_equal(hit[..., 2, keep].any(-1), book['hit'])
            and np.array_equal((hit & ~clear)[..., :2, keep].any((-2, -1)), book['fresh_old']),
            'receipt provenance')
    active = masks(book)
    # Replaying the same four receipts in reverse order must preserve all active causes.
    r.check(np.array_equal(masks({k: v[:, :, ::-1].copy() for k, v in book.items() if k != 'ids'})
                           ['local'][:, :, ::-1], active['local']), 'order')
    return dict(old_centers=int(np.count_nonzero(hit[..., :2, 78].any(3))),
                withdrawn=int(np.count_nonzero(clear[..., :2, 78].any(3))),
                new_old_excluded=int(np.count_nonzero(clear[..., :2, keep].any(3))),
                half_duplicates=int(np.count_nonzero(hit.all(3))))


def main(out, public, target, tiles, replies, mapped, tickets):
    r.check(digest(public) == PUBLIC and digest(tickets) == TICKETS, 'frozen inputs')
    with np.load(public) as data:
        free = coverage(data)
    with np.load(mapped/'learned.npz') as g4:
        prior = g4['risk']
    with np.load(target) as truth:
        tables = r.annotations(truth)
    fixed, records = addresses(tickets), read(tickets)
    results, examples = {}, []
    for policy in ('geometry', 'point'):
        book = purchases(tiles, policy)
        ids = book['ids']
        r.check(np.array_equal(fixed[policy], ids), 'tickets')
        trigger = np.array([int(row['trigger']) for row in records if row['method'] == policy])
        trigger = trigger.reshape(39, 4, 34)
        r.check((trigger[..., :1] == trigger).all(), 'one trigger')
        held = labels(target, replies, ids, mapped)
        y, contact = held['y'], held['contact']
        sync, source = (take(tables[k]['noncenter'], ids) for k in ('sync', 'source'))
        counts = audit_points(tiles/(policy+'.npz'), book)
        budget = budgets.audit(book, free, trigger[..., 0], sync, source, y, contact, prior, {})
        results[policy] = dict(pixels=counts, physical=physical(book, free, prior, held), budget=budget)
        for h, d in np.ndindex(39, 34):
            x = {k: int(book[k][h, d].any()) for k in
                 ('old', 'drop', 'now', 'hit', 'surviving', 'unknown', 'refute')}
            examples.append(dict(policy=policy, h=h, d=d, danger=int(y[h, d]), contact=int(contact[h, d]),
                                 center=int(held['center'][h, d]), prior=float(prior[h, d]),
                                 sync=int(sync[h, d].any()), **x))
    private_csv(out/'events.csv', examples)
    seal(out, tickets=TICKETS, replies=digest(replies), target=digest(target), public=PUBLIC,
         tiles=digest(tiles/'done.json'), results=results, cases=digest(out/'events.csv'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
