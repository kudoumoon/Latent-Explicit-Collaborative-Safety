"""M29b. OUT PLAN READ LEVERAGE MODEL FIT DENSITY. No outcome inputs."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from . import reply_acquire as ra
from .reply_plan import lev, check, digest, seal

PLAN = '748fbfee8c981acf092f92fc154c7cfce55a55d035847de3828ececf2dc422a5'
MODES = ('fine', 'reverse', 'coarse')


def responses(depth, predicted, tol=.02):
    check(depth.shape == (*predicted.shape, 4) and (depth >= 0).all()
          and np.isfinite(depth).all() and np.isfinite(predicted).all(), 'sensor format')
    valid = (depth > 0).all(-1)
    gap = depth-predicted[..., None]
    near = valid & (np.abs(gap) <= tol).all(-1)
    clear = valid & (gap > tol).all(-1)
    front = valid & (gap < -tol).all(-1)
    state = np.where(valid, 1, 0)
    # 0 missing, 1 mixed, 2 closer, 3 consistent, 4 farther.
    return np.select([front, near, clear], [2, 3, 4], state).astype(np.uint8)


def reduce_segments(rows, states, outside=False):
    check(len(rows) and states.shape == (len(rows), 3), 'group')
    hit = states[:, (0, 2)] if outside else states
    bad = (hit == 4).any(-1)
    agrees = (hit == 3).any(-1)
    sites = np.unique(rows[:, 3])
    remove = np.array([s for s in sites if bad[rows[:, 3] == s].all()], dtype=int)
    return remove, bool((agrees & ~bad).any()), bool((agrees & bad).any())


def cost(address, values):
    q, cached, fresh = ra.split(address)
    live = cached | fresh
    return [len(q), int(live.sum()), int(cached.sum()), int(fresh.sum()),
            len(np.unique(q[fresh], axis=0)), int((values.ravel()[live] > 0).sum()),
            int((values.ravel()[fresh] > 0).sum())]


def replay(frozen, model, z, density, rows, states, aid):
    """Only edit surviving point weights, with shared deletion indices."""
    arm = lev.ARMS[aid]
    ids = frozen['ids']
    pop = rows[:, 0] == aid
    chosen = rows[pop]
    base, lo, hi, face, top, selected = [frozen[arm+'_'+k] for k in
        ('base', 'lo4', 'hi', 'face', 'rank', 'selected')]
    usable = ra.rp.select(base, lo, hi, face)
    check(np.array_equal(np.unique(chosen[:, 1:3], axis=0), np.stack(
        [ids[np.nonzero(usable)[0]], np.nonzero(usable)[1]], axis=1)), 'query pool')
    hit = z[arm+'_6801_hit'][ids]
    keys = tuple(model[arm+'_rows'][:, :3].astype(int).T)
    hit[np.searchsorted(ids, keys[0]), keys[1], keys[2]] = model[arm+'_support'].astype(bool)
    prior = np.stack([z[f'source_{s}'][ids] for s in lev.SEEDS], 1)
    meta = json.loads((density/'done.json').read_bytes())
    law = np.array([ra.rp.sh.read_law(density, meta, f'{arm}_{s}', z['fold'])
                    for s in lev.SEEDS])
    w, b = law.transpose(1, 2, 0)[:, ids]
    fixed = frozen[arm+'_fixed']
    scores = np.broadcast_to(base, (len(MODES), 2, *base.shape)).copy()
    summaries = np.zeros((*scores.shape, 3), np.int32)
    for i, a in zip(*np.nonzero(usable), strict=True):
        ix = pop & (rows[:, 1] == ids[i]) & (rows[:, 2] == a)
        loc = np.unique(rows[ix, 3])
        expected = selected[i, a] if base[i, a] >= .5 else top[i, a]
        check(np.array_equal(np.sort(expected[expected >= 0]), loc)
              and hit[i, a, loc].all(), 'site identity')
        for m, replies in enumerate(states):
            for outer in (0, 1):
                erase, support, mixed = reduce_segments(rows[ix], replies[ix], bool(outer))
                summaries[m, outer, i, a] = [len(erase), support, mixed]
                if not len(erase):
                    continue
                survive = hit[i, a].copy()
                survive[erase] = False
                best = (prior[i]*survive).max(-1)
                mean = expit(best.astype(float)*w[i]+b[i]).mean()
                scores[m, outer, i, a] = fixed[i, a]+(1.-fixed[i, a])*mean
    check((scores >= lo-1.e-12).all() and (scores <= base+1.e-12).all()
          and (scores[:, 0] <= scores[:, 1]+1.e-12).all(), 'source protection')
    check((np.abs(scores[scores != base]-.5) > 1.e-6).all(), 'rounding')
    return {arm+'_risk': scores, arm+'_support': summaries, arm+'_eligible': usable,
            arm+'_alarm': (scores >= .5) | face, arm+'_base': (base >= .5) | face}


def main(out, plan, read, frozen, model, fit, density):
    raw = lev.pinned(out, read)
    meta = json.loads((read/'done.json').read_bytes())
    check(meta['script'] == digest(Path(ra.__file__)) and meta['plan'] == PLAN
          and meta['reader'] == digest(Path(ra.rp.reader.__file__))
          and lev.pinned(out, density) == lev.pl.ch.tr.PINS['density'], 'reply source')
    with lev.load(out, plan, PLAN) as inquiry, lev.load(out, read, raw) as archive:
        ids, rows, points, q = [inquiry[k] for k in ('ids', 'rows', 'xyz', 'query')]
        depth = archive['depth']
    check(depth.shape == q.shape[:-1] and (depth[q[..., 0] < 0] == 0).all(), 'address binding')
    states = np.stack([responses(readings, points[..., 2]) for readings in depth])
    check(np.array_equal(states[0, :, 1], states[1, :, 1]), 'unchanged middle frame')
    arrays = dict(ids=ids, rows=rows, states=states)
    costs = {}
    with lev.load(out, frozen, ra.rp.L) as fz, lev.load(out, model, lev.fs.PINS['model']) as old, \
            lev.load(out, fit, lev.fs.PINS['fit']) as z:
        for i, arm in enumerate(lev.ARMS):
            arrays.update(replay(fz, old, z, density, rows, states, i))
            for role, mask in [('original', rows[:, 2] == 0), ('expanded', rows[:, 2] != 0)]:
                sel = (rows[:, 0] == i) & mask
                costs[arm+'_'+role] = {key: cost(q[m, sel], depth[m, sel])
                                      for m, key in enumerate(MODES)}
                check(costs[arm+'_'+role]['coarse'][3] == 0, 'coarse only')
    files = {'cases.npz': lev.pl.ch.tr.signature_targets.save(out, 'cases.npz', **arrays)}
    seal(out, script=digest(Path(__file__)), plan=PLAN, replies=raw, files=files,
         costs=costs, cost_fields=['slots', 'in_frame', 'cached', 'new', 'distinct_new',
                                  'valid', 'valid_new'], modes=MODES, arms=lev.ARMS,
         changed_clocks=int((q[0, ..., 1] != q[1, ..., 1]).sum()),
         scope='Local diagnostic intervention. Fixed branch and shared surface protected.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
