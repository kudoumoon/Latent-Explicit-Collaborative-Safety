"""Offline threshold feasibility on fixed A and C0. Never emit fitted gates."""
from fractions import Fraction
import json
from math import gcd
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from .fit import ledger
from .metrics import _rectangles, _reduce
from .physical import verify_input
from .prepare import save, sha
from .score import dispatch, read_scores
from .support import valid_sources


def row(nums, strict):
    # Each IEEE value is an integer divided by a power of two.
    ratios = [float(x).as_integer_ratio() for x in nums]
    scale = max(v for _, v in ratios)
    sign = -1 if strict else 1
    return tuple(sign*u*(scale//v) for u, v in ratios), strict


def possible(rows, dimension):
    """Each row is (integer coefficients followed by intercept, strict).

    All linear forms must be >= 0 (strict: > 0). Real variables unrestricted.
    """
    while dimension > 1:
        pos, neg, rest = [], [], set()
        for (a, *tail), strict in rows:
            if not a:
                rest.add((tuple(tail), strict))
            elif a > 0:
                pos.append((a, tail, strict))
            else:
                neg.append((-a, tail, strict))
        for a, left, left_open in pos:
            for b, right, right_open in neg:
                t = tuple(b*u+a*v for u, v in zip(left, right, strict=True))
                denom = gcd(*t)
                if denom:
                    t = tuple(x//denom for x in t)
                rest.add((t, left_open or right_open))
        rows = rest
        dimension -= 1
    lower = upper = None
    for eq, strict in rows:
        a, c = (eq if dimension else (0, eq[0]))
        if not a:
            if c < 0 or (c == 0 and strict):
                return False
            continue
        # Lower: prefer a larger endpoint and an open endpoint at equality.
        # Upper: prefer a smaller endpoint and an open endpoint at equality.
        bound = Fraction(-c, a)
        if a > 0:
            r = bound, strict
            lower = r if lower is None else max(lower, r)
        else:
            r = bound, not strict
            upper = r if upper is None else min(upper, r)
    if lower is None or upper is None:
        return True
    return lower[0] < upper[0] or (lower[0] == upper[0] and not lower[1] and upper[1])


class Ceiling:
    def __init__(self, b, d, labels, gate):
        self.n = len(d)
        require(d.shape == (self.n, 34) and self.n <= 3 and np.isfinite(d).all()
                and np.isfinite(b).all(), 'fixed inputs')
        self.all = frozenset(i for i in range(34) if i != 1 and labels[i] != 2 and gate[i])
        self.rows = {i: row([*d[:, i], b[i]], bool(labels[i] == 0)) for i in self.all}
        self.good = frozenset(i for i in self.all if (b[i] >= 0) == (labels[i] == 1))
        self.hazards = frozenset(i for i in self.all if labels[i] == 1)
        self.cache = {}

    def check(self, indices):
        keys = frozenset(indices)
        if keys not in self.cache:
            ok = possible([self.rows[i] for i in sorted(keys)], self.n)
            require(ok or not keys <= self.good, 'zero must witness')
            self.cache[keys] = ok
        return self.cache[keys]

    def summary(self):
        fix = {i: self.check(self.good | {i}) for i in sorted(self.all-self.good)}
        can = self.check(self.all)
        require(not can or all(fix.values()), 'inconsistent subsets')
        return dict(tracks=self.n, actions=len(self.all), dynamic=len(self.hazards),
                    initially_correct=not fix, feasible=can,
                    missed=sum(i in self.hazards for i in fix),
                    false=sum(i not in self.hazards for i in fix),
                    repairable_missed=sum(fix[i] for i in fix if i in self.hazards),
                    repairable_false=sum(fix[i] for i in fix if i not in self.hazards))


def summarize(cases):
    keys = ('actions', 'dynamic', 'initially_correct', 'feasible', 'missed', 'false',
            'repairable_missed', 'repairable_false')
    return dict(histories=len(cases), **{k: sum(d[k] for d in cases) for k in keys})


def run(data, prep, fit_a, support, out, *tracks):
    info = verify_input(prep)
    a = read_scores(fit_a, info, 'A')['local']
    proof = json.loads((support/'done.json').read_bytes())
    require((support/'exit').read_text().strip() == '0' and proof['source'] == info
            and proof['base'] == sha(fit_a/'done.json')
            and proof['tracks'] == [sha(t/'done.json') for t in tracks], 'source identity')
    files = ledger(tracks, info['geo'])
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    require(np.all(ix//34 == ix[:, :, :1]//34), 'order')
    panel = {}
    for g in range(30):
        for i in range(3):
            j = ix[g, i, 0]//34
            with np.load(files[f'{j+231:03d}'], allow_pickle=False) as tr:
                d = (tr['accel']-tr['velocity'])[valid_sources(tr)]
            panel[g, i] = Ceiling(a.ravel()[ix[g, i]], d[:, ix[g, i] % 34], y[g, i], gate[g, i])
    cases = [x.summary() for x in panel.values()]
    result = {k: summarize([r for r in cases if select(r)]) for k, select in (
        ('all', lambda r: True), ('none', lambda r: r['tracks'] == 0),
        ('single', lambda r: r['tracks'] == 1), ('multi', lambda r: r['tracks'] > 1),
        ('has_hazard', lambda r: r['dynamic'] > 0), ('has_error', lambda r: not r['initially_correct']))}
    all_rows = result['all']
    require([all_rows[k] for k in ('actions', 'dynamic', 'missed', 'false')] == [2947, 228, 181, 17],
            'A alignment')
    _, rect, _ = next(_rectangles(y, gate))
    used, wins = {}, []
    for g, _, i, j, x, z in zip(*rect, strict=True):
        cells = [(g, i), (g, j)]
        for k in cells:
            used.setdefault(k, set()).update((x, z))
        wins.append([all({x, z} <= panel[k].good for k in cells),
                     all(panel[k].check({x, z}) for k in cells)])
    g, p = rect[:2]
    pairs, m, _ = _reduce(3*g+p, np.asarray(wins, dtype=float))
    groups, m, _ = _reduce(pairs//3, m)
    _, m, _ = _reduce(np.array(scenes)[groups], m)
    require((len(wins), len(pairs), len(groups), len(m)) == (415, 59, 25, 20)
            and sum(w[0] for w in wins) == 10, 'rectangle support')
    simultaneous = [all(panel[k].check(v) for k, v in used.items() if k[0] == g) for g in groups]
    result['rectangles'] = dict(n=len(wins), initially_correct=sum(w[0] for w in wins),
                                feasible=sum(w[1] for w in wins),
                                equal_weight_initial=float(m[:, 0].mean()),
                                equal_weight_feasible=float(m[:, 1].mean()),
                                groups=len(groups), feasible_groups=sum(simultaneous))
    save(out/'cases.json', dict(histories=cases, rectangles=wins, simultaneous=simultaneous))
    save(out/'ceiling.json', result)
    save(out/'done.json', dict(source=info, cases=sha(out/'cases.json'), ceiling=sha(out/'ceiling.json'),
                               base=sha(fit_a/'done.json'), support=sha(support/'done.json')))
    print(result, flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
