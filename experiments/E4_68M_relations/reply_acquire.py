"""M29b. OUT PLAN DATA P0 ROOT. Acquire exactly the locked archive queries."""
import json
from pathlib import Path
import sys

import numpy as np

from . import reply_plan as rp
from .reply_plan import check, digest, seal


def split(query):
    flat = query.reshape(-1, 4)
    live = flat[:, 0] >= 0
    cached = (flat[:, 2] % 12 == 6) & (flat[:, 3] % 12 == 6)
    check((flat[~live] == -1).all(), 'inactive address')
    return flat, live & cached, live & ~cached


def main(out, plan, data, p0, root):
    pin = rp.lev.pinned(out, plan)
    meta = json.loads((plan/'done.json').read_bytes())
    check(meta['script'] == digest(Path(rp.__file__)) and meta['frozen'] == rp.L, 'planner')
    with rp.lev.load(out, plan, pin) as frozen:
        q, ids, rows, xyz = (frozen[k] for k in ('query', 'ids', 'rows', 'xyz'))
    public = rp.reader._public(data, ids)
    check(np.array_equal(q, rp.addresses(rows, xyz, public)), 'query reconstruction')
    flat, cached, buy = split(q)
    values = np.zeros(len(flat))
    h, t, y, x = flat[cached].T
    values[cached] = public['z'][h, t, y//12, x//12]
    replies = rp.reader.fetch(data, p0, root, ids, flat[buy])
    values[buy] = replies
    files = {'cases.npz': rp.lev.pl.ch.tr.signature_targets.save(
        out, 'cases.npz', depth=values.reshape(q.shape[:-1]))}
    seal(out, script=digest(Path(__file__)), reader=digest(Path(rp.reader.__file__)),
         plan=pin, files=files, decoded_histories=len(np.unique(flat[buy, 0])),
         slots=len(flat), unique_new=len(np.unique(flat[buy], axis=0)),
         inactive=int((flat[:, 0] < 0).sum()), cached=int(cached.sum()), requests=int(buy.sum()),
         invalid=int((replies == 0).sum()), scope='Union of all offline counterfactual reads. '
         'The compressed archive requires one whole-history decode per queried history.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
