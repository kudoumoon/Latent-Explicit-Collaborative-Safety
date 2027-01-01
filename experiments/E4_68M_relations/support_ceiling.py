"""M56. OUT M55 FIT REVIEW SITE. Saturate the M51 supplement, no new observations."""
import json
from pathlib import Path
import sys

import numpy as np

from . import stationary_reference as sr
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save

PIN = 'a49d78738d2801ece76ecc96f5084fb7a451f79b12623e1c9857acd91982febc'
ge, gf = sr.ge, sr.gf


def bounds(pre, post, fixed, face, support):
    check(np.isfinite(fixed).all() and ((fixed >= 0) & (fixed <= 1)).all()
          and support.dtype == bool and support.shape == pre.shape, 'domain')
    lo, hi = [ge.supplement(pre, post, (fixed+(1.-fixed)*q >= .5) | face)
              for q in [np.zeros_like(fixed), support.astype(float)]]
    check(np.array_equal(lo, post) and np.array_equal(hi, post | (support & ~pre)),
          'fixed and face cannot trigger outside admission')
    return lo, hi


def stages(pre, post, possible, actual):
    check((post <= pre).all() and (post <= actual).all() and (actual <= possible).all()
          and ((possible & pre) <= post).all(), 'bounds')
    parts = np.stack([pre & ~post, ~possible & ~pre, possible & ~actual, actual & ~post])
    check(np.array_equal(parts.sum(0), ~post), 'exhaustive split')
    return parts


def status(t):
    if not len(t):
        return 'empty'
    return next(k for c, k in [(0, 'confirmed'), (2, 'unresolved'), (1, 'separated'),
                               (3, 'background')] if (t == c).any())


def counts(mask, y, touch):
    return [int((mask & role).sum()) for role in (y, ~(y | touch), touch)]


def main(out, parent, fit, review, site):
    with (load(out, parent, PIN) as m, load(out, fit, ge.FIT) as z, load(out, review, ge.PIN) as r):
        check(all(np.array_equal(m[key], other[key]) for key in ('ids', 'action', 'fold', 'valid')
                  for other in [z, r]), 'shared panel')
        pre, post = r['hy_mirror_pre'], r['hy_mirror_post']
        check(np.array_equal(post, m['hy_post']) and np.array_equal(pre, z['hy_native']), 'M46')
        support = {}
        for arm in gf.ARMS:
            h, _, a, _, n = z[arm+'_groups'][z[arm+'_held']].T
            available = np.zeros_like(pre)
            available[h, a] = True
            check(np.array_equal(available, ~z[arm+'_no_group']) and (n > 0).all(), 'held support')
            support[arm] = available
        support['union'] = np.logical_or.reduce(list(support.values()))
        fields = dict(pre=pre, post=post, ids=m['ids'])
        for key, mask in support.items():
            _, fields[key] = bounds(pre, post, z['fixed'], z['hy_face'], mask)
        for mode in sr.MODES:
            name = 'hy_'+mode
            check(np.array_equal(ge.supplement(pre, post, m[name]), m[name+'_scope']),
                  'M51 replay')
            stages(pre, post, fields['hy'], m[name+'_scope'])
        actual = m['hy_anchor_scope']
        table, sites, pick = m['table'], m['sites'], m['hy_anchor_pick']
        fields['actual'] = actual
        parts = stages(pre, post, fields['hy'], actual)
        files = {'predictions.npz': save(out, 'predictions.npz', **fields)}
        y, contact, linked = m['danger'], m['contact'], m['linked']
    ids = fields['ids']
    check(not (y & contact).any() and y.shape == (162, 34), 'labels')
    panels = {}
    for pop, keep in [('all', ids >= 0), ('remote', ~linked), ('f3', ids < 39)]:
        panels[pop] = {}
        for sub, use in [('all', np.ones(34, bool)), ('original', np.arange(34) == 0),
                         ('extra', np.arange(34) != 0)]:
            valid = keep[:, None] & use
            panels[pop][sub] = dict(total=counts(valid, y, contact),
                                    post=counts(valid & post, y, contact),
                                    stages=[counts(valid & part, y, contact) for part in parts],
                                    added={k: counts(valid & ~post & fields[k], y, contact)
                                           for k in [*support, 'actual']})
    check(pinned(out, site) == gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
    with np.load(site/'sites.npz') as loc:
        check(np.array_equal(y[:39], loc['code'] > 0) and np.array_equal(ids[:39], np.arange(39)),
              'F3 alignment')
        truth = gf.sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])
    h, _, a, _, n = table.T
    members = np.zeros((39, 34, 1560), bool)
    g, _ = sr.ps.group_indices(n)
    use = g[h[g] < 39]
    members[h[use], a[use], sites[h[g] < 39]] = True
    check(np.array_equal(members.any(2), support['hy'][:39]), 'F3 groups')
    gaps = {}
    for i, j in zip(*np.where(y[:39] & ~post[:39])):
        key = status(truth[i, j, members[i, j]])
        gaps.setdefault(key, []).append([int(i), int(j), int((truth[i, j] == 0).sum()),
                                          int(actual[i, j])])
    rows = []
    for i, j in zip(*np.where((fields['union'] | actual) & ~post)):
        p = int(pick[i, j])
        rows.append([int(ids[i]), int(j), int(y[i, j]), int(contact[i, j]),
                     *(int(support[k][i, j]) for k in ('hy', 'geometry', 'shifted')),
                     int(actual[i, j]), p, int(truth[i, j, p]) if i < 39 and p >= 0 else -1])
    fields.update(stages=parts, y=y, contact=contact, linked=linked)
    files['cases.npz'] = save(out, 'cases.npz', **fields)
    seal(out, files=files, script=digest(Path(__file__)), parent=PIN, fit=ge.FIT,
         review=ge.PIN, site=gf.sc.al.c.SITE, panels=panels, rows=rows, gaps=gaps,
         scope='Offline saturation. Counts dangerous, free, contact. Stages barred, empty, '
               'reachable but not added, added. Rows id,a,y,contact,hy,geo,shift,added,site,'
               'status (-1 missing). Gaps h,a,n_true_full,added. Not a deployment policy.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
