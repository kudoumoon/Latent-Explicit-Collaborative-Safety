"""Audit precommitted G6 tickets without using outcome labels to select an address."""
import csv

import numpy as np

from .feedback import digest
from .posterior import METHODS, expected, validate
from experiments.E4_68F_relations import relook as f


# External receipts, captured before this downstream analysis. These bind the physical
# tickets and single-reply choices to a specific arm; not used for fresh training.
POST = {
    'hy': 'dbcf185cab0cf9c2b54f337f2f05bff7b51fee167e4d0514b62105ff9c612b03',
    'depth': '3a58c45375f1f7863a09a397efad93fa8815566a87797f8715be2b697ccfc131',
    'table': '4ac53a72a41c4a507b33c3ae2c3e8c1d355bed382b6a5476cf67bffaa1ef3b49',
}


def unpack(rows, method, shape):
    n, a = shape
    seq = [r for r in rows if r['method'] == method]
    f.check([(int(r['h']), int(r['rank']), int(r['d'])) for r in seq] ==
            [(i, j+1, k) for i, j, k in np.ndindex(n, f.FEE, a)], 'ticket order')

    def field(name, dtype=int):
        return np.asarray([r[name] for r in seq], dtype).reshape(n, f.FEE, a)

    address = field('patch')
    trigger = field('trigger')
    for x, limit in ((address, f.PATCHES), (trigger, a)):
        f.check((x == x[:, :, :1]).all() and ((x >= 0) & (x < limit)).all(), 'shared ticket')
    f.check((np.diff(np.sort(address[:, :, 0]), axis=1) > 0).all(), 'duplicate purchase')
    gain = field('expected', float)
    use = field('use')
    rank = np.arange(f.FEE)[None, :, None]
    f.check(np.isfinite(gain).all() and (gain >= 0).all() and
            (use == (rank == gain.argmax(1, keepdims=True))).all(), 'precommitment')
    code = field('response')
    f.check(np.array_equal(code, field('hit')+2*field('refute')) and
            ((code >= 0) & (code < 4)).all(), 'invalid physical response')
    return dict(address=address[:, :, 0], trigger=trigger[:, :, 0], gain=gain, code=code,
                use=use.astype(bool), gap=field('gap').astype(bool), center=field('center48') > 0)


def read(path):
    with path.open(newline='') as fp:
        return list(csv.DictReader(fp))


def confirm(run, receipt, arm, p, like, code, gap):
    """Verify purchased addresses, reported codes, trigger, selection and ticket joins."""
    validate(p, like)
    f.check(digest(run/'done.json') == POST[arm], 'unknown G6 receipt')
    for path in (run/'tickets.csv', run/'updates.csv'):
        f.check(receipt['files'][path.name] == digest(path), 'purchase digest')
    rows, records = read(run/'tickets.csv'), read(run/'updates.csv')
    f.check(len(rows) == len(METHODS)*f.FEE*p.size and
            len(records) == len(METHODS)*2*p.size, 'ticket row count')
    books = {}
    for method in METHODS:
        book = unpack(rows, method, p.shape)
        for h, ids in enumerate(book['address']):
            f.check(np.allclose(book['gain'][h], expected(p[h], like[h])[:, ids].T,
                                rtol=0., atol=1.e-12), 'inconsistent expected value')
            for source, key in ((code, 'code'), (gap, 'gap')):
                f.check(np.array_equal(source[h][:, ids].T, book[key][h]), 'physical ticket')
        for stage in ('first', 'one_of_four'):
            sub = [r for r in records if r['method'] == method and r['stage'] == stage]
            f.check([(int(r['h']), int(r['d'])) for r in sub] == list(np.ndindex(p.shape)),
                    'selected ticket ordering')
            for r in sub:
                h, d = int(r['h']), int(r['d'])
                j = 0 if stage == 'first' else book['use'][h, :, d].argmax()
                f.check(int(r['rank']) == j+1 and int(r['patch']) == book['address'][h, j]
                        and int(r['trigger']) == book['trigger'][h, j]
                        and int(r['use']) == book['use'][h, j, d]
                        and int(r['response']) == book['code'][h, j, d], 'ticket join')
        books[method] = book
    return records, books
