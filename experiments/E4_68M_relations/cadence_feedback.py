"""M36b. Cached depth, no added observation. OUT PRIOR PLAN UPDATE BOUND MODEL FIT DENSITY DATA OWNER."""
from pathlib import Path
import sys

import numpy as np

from . import scoped_feedback as sc
from .leverage import load, check, digest, pinned, seal, OWNER, ARMS
from .signature_targets import save

PRIOR = '1ee4e37a1625ca7ea2987cf9a07e383a06374511bc145b68979b0ca8a53e8dee'
FRAMES = np.arange(36, 23, -1)
PROBES = [3, 6, 9]


def interpolate(q):
    u = ((33.-FRAMES)/6.)[None, :, None]
    pos = q[:, :1]+u*(q[:, 2:]-q[:, :1])
    check(np.allclose(pos[:, PROBES], q, rtol=0., atol=1.e-10), 'nonlinear path')
    # Reuse exact archived coordinates for floor-sensitive corner selection.
    pos[:, PROBES] = q
    return pos


def windows(gap):
    check(gap.ndim == 2 and gap.shape[1] == 13 and np.isfinite(gap).all(), 'frames')
    available = gap < -.001
    outside = ((FRAMES != 36) & (FRAMES != 24))[None]
    inner = outside & (FRAMES != 30)
    first = (np.where(inner, gap, np.inf).argmin(1)[:, None] == np.arange(13))
    eligible = (inner & available).any(1, keepdims=True)
    return dict(three=available & np.isin(FRAMES, [33, 30, 27])[None],
                all=available, inside=available & outside, unused=available & inner,
                deepest=eligible & first, fixed25=eligible & (FRAMES == 25)[None])


def cached(rows, pos, x):
    _, h, a, site, _, tick, _ = rows.T
    check((tick == 2).all(), 'last segment')
    y, u = np.divmod(site, 52)
    uv = np.column_stack([u*12+6, y*12+6, np.ones(len(y))])
    here = (np.linalg.inv(x['k'][h].astype(float)) @ uv[..., None]).squeeze(-1)
    here *= x['z'][h, 48, y, u, None]
    basis = np.stack([sc.sh.motion_basis(row) for row in x['action'][h]])
    normal = np.cross(basis[:, :, 0], basis[:, :, 1])
    motion = x['action'][h, a].astype(float)
    gap = sc.at_clock(here, pos, motion, normal, (48.-FRAMES[None])/24.)
    residual = 2.*here[:, None]-pos
    replies = np.zeros((*gap.shape, 4))
    for i, history in enumerate(h):
        frame = np.column_stack([basis[i], normal[i]])
        edge = residual[i, [0, -1]] @ frame
        dist, _ = sc.sh.sweep._piece(edge[:1], edge[1:], motion[i:i+1] @ basis[i],
                                      .5, 1., True, False, False)
        check(float(np.sqrt(dist[0, 0]))-sc.sh.RADIUS < -.001, 'prior sweep')
        for j, t in enumerate(FRAMES):
            addr = sc.rp.corners(pos[i, j], x['k'][history].astype(float), 12)
            if addr is not None:
                yy, xx = (addr//12).T
                replies[i, j] = x['z'][history, t, yy, xx]
    return gap, sc.ru.responses(replies, pos[..., 2])


def main(out, prior, plan, old, bound, model, fit, density, data, owner):
    check(pinned(out, density) == sc.ru.lev.pl.ch.tr.PINS['density'], 'laws')
    with load(out, prior, PRIOR) as ref, load(out, plan, sc.ru.PLAN) as path, \
            load(out, old, sc.guard.UPDATE) as u, load(out, bound, sc.rp.L) as b, \
            load(out, model, sc.ru.lev.fs.PINS['model']) as ver, \
            load(out, fit, sc.ru.lev.fs.PINS['fit']) as z:
        rows, ids = ref['rows'], ref['ids']
        check(np.array_equal(rows, path['rows']) and np.array_equal(rows, u['rows'])
              and np.array_equal(ids, path['ids']) and np.array_equal(ids, ver['ids']),
              'proposal order')
        pos = interpolate(path['xyz'])
        gap, response = cached(rows, pos, sc.rp.reader._public(data, ids))
        check(np.array_equal(response[:, PROBES], u['states'][2]) and
              np.allclose(gap[:, PROBES], ref['gap'], atol=1.e-12, rtol=0.), 'probe replay')
        fields = windows(gap)
        veto = {name: keep.any(1) & ((response == 4) | ~keep).all(1)
                for name, keep in fields.items()}
        arrays = dict(ids=ids, rows=rows, gap=gap, response=response)
        reports, arms = {}, {}
        for i, arm in enumerate(ARMS):
            mask = rows[:, 0] == i
            edits = {k: d[mask] for k, d in veto.items()}
            edits['any'] = (u['states'][0, mask] == 4).any(1)
            # Arbitrary clock effects lie between no edit and deleting all proposed points.
            risks, predictions = sc.reaggregate(arm, rows[mask], z, ver, b, u, density,
                                                 edits, other_clocks=set(fields))
            check(np.array_equal(predictions['three'], ref[arm+'_alarm_coarse']) and
                  np.allclose(risks['three'], ref[arm+'_risk_coarse'], atol=1.e-12, rtol=0.),
                  'M36 coarse replay')
            views = {k: v for k, v in predictions.items() if k in fields}
            arms[arm] = views
            for k, v in views.items():
                arrays[arm+'_'+k] = v
                arrays[arm+'_'+k+'_risk'] = risks[k]
            report = {}
            for key, take in [('all', mask), ('original', mask & (rows[:, 2] == 0))]:
                report[key] = {k: [int(use[take].any(1).sum()), int(use[take].sum()),
                                    int(veto[k][take].sum())] for k, use in fields.items()}
            reports[arm] = report
        pin = save(out, 'cases.npz', **arrays)
        with load(out, owner, OWNER) as target:
            y, contact = target['y'], target['contact']
            check(np.array_equal(target['ids'], ids), 'label order')
            labels = dict(danger=y, contact=contact, free=~(y | contact))
            original = np.broadcast_to(np.arange(34) == 0, y.shape)
            results = {arm: {name: sc.guard.panel(ids, target['component'], labels, use,
                       u[arm+'_base'], u[arm+'_eligible'], arms[arm])
                       for name, use in [('original', original), ('extended', ~original)]}
                       for arm in ARMS}
        original_rows = []
        for r in np.flatnonzero(rows[:, 2] == 0):
            original_rows.append(dict(key=rows[r].tolist(), frames=FRAMES[gap[r] < -.001].tolist(),
                                 response=response[r].tolist(), gap_mm=(gap[r]*1000.).tolist()))
    seal(out, files={'cases.npz': pin}, script=digest(Path(__file__)), prior=PRIOR, owner=OWNER,
         plan=sc.ru.PLAN, summary=reports, results=results, original_rows=original_rows,
         frames=FRAMES.tolist(), columns=['rows covered', 'stamps', 'rows challenged'],
         scope='Post hoc coverage of predicted intersections. Cached centres, not new observations.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
