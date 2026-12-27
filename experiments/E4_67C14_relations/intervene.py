"""C14-B evaluator. Replace read H cells in the BLOCK history with its FREE peer."""
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from wms.safemove import require
from experiments.E4_67C9_motion.metrics import TOL, _reduce
from experiments.E4_67C11_value.intake import digest, dump
from . import contribution as c

G2 = '314e69923cd6134a5872324f8c9f267ef300b909690ada0c274928b4ff6b6b86'
STAGES = ('grid', 'read', 'valid_read', 'matched', 'unmatched', 'reads', 'exposure_l1')
SIZE = 12*c.CELLS


def exposure(probe, address, count):
    """Number of reads by arrival half and velocity, before any logit weights."""
    t, v, s = np.nonzero(probe >= 0)
    ids = probe[t, v, s]
    unique, inverse, times = np.unique(ids, return_inverse=True, return_counts=True)
    require((ids//c.CELLS == s).all() and np.array_equal(unique, address)
            and np.array_equal(times, count), 'probe counts')
    out = np.zeros((len(unique), 18), np.int16)
    np.add.at(out, (inverse, (t//2)*9+v), 1)
    return out


def match(probe, address, count, target, raw, valid):
    """No scores or outcomes enter the choice among eligible control cells."""
    require(not (target & ~raw).any() and np.array_equal(address == -1, count == 0),
            'target nesting and padding')
    live = count > 0
    ids, n = address[live], count[live]
    w = exposure(probe, ids, n)
    positive = np.flatnonzero(valid[ids] & target[ids])
    other = np.flatnonzero(valid[ids] & ~raw[ids])
    slot = ids//c.CELLS
    a, b = np.nonzero((slot[positive, None] == slot[other])
                      & (n[positive, None] == n[other]))
    left, right = positive[a], other[b]
    cost = np.abs(w[left]-w[right]).sum(1)
    taken = np.zeros(len(ids), bool)
    chosen = []
    for k in np.lexsort((ids[right], ids[left], cost)):
        i, j = left[k], right[k]
        if not taken[i] and not taken[j]:
            taken[i] = taken[j] = True
            chosen.append(k)
    selected = np.array(chosen, dtype=int)
    pairs = np.column_stack((ids[left[selected]], ids[right[selected]]))
    audit = [target.sum(), target[ids].sum(), len(positive), len(chosen),
             len(positive)-len(chosen), n[left[selected]].sum(), cost[selected].sum()]
    return pairs, audit


def replace(x, source, donor, pairs):
    """Return target and control shifts at an action, using the same address sets."""
    h, action = divmod(int(source), 34)
    d = np.flatnonzero(x['donors'][:, h] == donor)
    require(h != donor and len(d) == 1, 'unique free donor')
    ids = x['address'][h, action]
    require(np.array_equal(ids, x['address'][donor, action]), 'same-address exchange')
    used = np.stack([np.isin(ids, col) for col in pairs.T])
    delta = x['delta'][:, d[0], h, action]
    return np.stack([delta[:, mask].sum(1) for mask in used], axis=1), used.sum(1)


def treatments(x, across, main, target, raw, valid):
    """Each rectangle inherits its dangerous action's exact matching, even if empty."""
    links = {tuple(r): i for i, r in enumerate(across)}
    require(len(links) == len(across) and (main[:, :2]//34 == main[:, 2:]//34).all()
            and (main[:, 2] % 34 == main[:, 3] % 34).all(), 'rectangle alignment')
    pairs, audit, shifts, packed = [], [], [], []
    for i, (source, peer) in enumerate(across):
        h, action = divmod(int(source), 34)
        donor = int(peer)//34
        require(peer % 34 == action and not raw[donor, action].any(), 'free reference')
        p, log = match(x['probe'][h, action], x['address'][h, action], x['count'][h, action],
                       target[h, action], raw[h, action], valid[h] & valid[donor])
        effect, read = replace(x, source, donor, p)
        require((read == len(p)).all(), 'matched reads')
        pairs.append(p)
        packed.append(np.column_stack((np.full(len(p), i, np.int32), p)))
        shifts.append(effect)
        audit.append(log)
    parent = np.array([links[tuple(row[:2])] for row in main], int)
    stable, overlap = [], []
    for i, row in zip(parent, main):
        effect, read = replace(x, row[2], row[3]//34, pairs[i])
        stable.append(effect)
        overlap.append(read)
    return dict(matches=np.concatenate(packed), stages=np.asarray(audit), parent=parent,
                shift=np.stack(shifts), stable=np.stack(stable), overlap=np.stack(overlap))


def margin(z):
    value = z[:, 0]-z[:, 1]
    if z.shape[1] == 4:
        value -= abs(z[:, 2]-z[:, 3])
    return value


def outcomes(z, shift, stable=None):
    """Every drop is original minus intervened. Only recipient scores change."""
    result = {}
    require(z.shape[1] == (2 if stable is None else 4), 'corner count')
    original = margin(z)
    correct = (z[:, 0] >= 0) & (z[:, 1:] < 0).all(1)
    result.update(ordered=original > TOL, correct=correct)
    for j, key in enumerate(('target', 'control')):
        new = z.copy()
        new[:, 0] += shift[:, j]
        if stable is not None:
            new[:, 2] += stable[:, j]
            result[key+'_stable_abs'] = abs(stable[:, j])
            result[key+'_stable_drop'] = -stable[:, j]
            result[key+'_stable_off'] = (z[:, 2] >= 0) & (new[:, 2] < 0)
            result[key+'_stable_on'] = (z[:, 2] < 0) & (new[:, 2] >= 0)
        now = margin(new)
        good = (new[:, 0] >= 0) & (new[:, 1:] < 0).all(1)
        result.update({key+'_drop': original-now, key+'_risk_drop': -shift[:, j],
                       key+'_off': (z[:, 0] >= 0) & (new[:, 0] < 0),
                       key+'_on': (z[:, 0] < 0) & (new[:, 0] >= 0),
                       key+'_gain': ~correct & good, key+'_loss': correct & ~good,
                       key+'_order_gain': (original <= TOL) & (now > TOL),
                       key+'_order_loss': (original > TOL) & (now <= TOL)})
    result['excess'] = result['target_drop']-result['control_drop']
    return result


def stats(values, units, scene):
    """Sign counts and continuous values are distinct. Keep empty interventions."""
    out = dict(n=len(units))
    if not len(units):
        return out
    signs = {}
    columns = dict(values)
    for k in ('target_drop', 'control_drop', 'excess'):
        v = values[k]
        plus, minus = v > TOL, v < -TOL
        signs[k] = dict(plus=int(plus.sum()), minus=int(minus.sum()),
                        tie=int((~(plus | minus)).sum()))
        columns[k+'_net'] = plus.astype(int)-minus.astype(int)
    mat = np.column_stack(list(columns.values()))
    u, by_unit, _ = _reduce(units, mat)
    g, by_group, _ = _reduce(u//3, by_unit)
    ids, by_scene, _ = _reduce(scene[g], by_group)
    out.update(signs=signs, groups=len(g), scenes=len(ids),
               counts={k: int(v.sum()) for k, v in values.items() if v.dtype == bool},
               mean={k: float(v.mean()) for k, v in values.items() if v.dtype != bool},
               macro=dict(zip(columns, by_scene.mean(0).tolist())),
               scene_excess=dict(zip(map(str, ids), by_scene[:, list(columns).index('excess')].tolist())))
    if len(ids) > 1:
        leave = (by_scene.sum(0)-by_scene)/(len(ids)-1)
        out['leave'] = dict(zip(columns, np.stack((leave.min(0), leave.max(0)), 1).tolist()))
    return out


def summary(z, effect, rows, units, history, scene, m):
    report = {}
    for panel in ('across', 'main'):
        r = rows[panel]
        corner = panel == 'main'
        parent = effect['parent'] if corner else np.arange(len(r))
        stable = effect['stable'][:, m] if corner else None
        v = outcomes(z.ravel()[r], effect['shift'][parent, m], stable)
        use = effect['stages'][parent, 3] > 0
        report[panel] = dict(all=stats(v, units[panel], scene),
                             matched=stats({k: x[use] for k, x in v.items()}, units[panel][use], scene))
        if not corner:
            names = ('target_drop', 'control_drop', 'excess')
            ids, unique, _ = _reduce(r[:, 0], np.column_stack([v[k] for k in names]))
            report['unique'] = stats(dict(zip(names, unique.T)), history[ids//34], scene)
    return report


def population(effect, rows):
    stage = effect['stages']
    ids = rows['across'][:, 0]
    result = dict(pairs=len(ids), unique=len(np.unique(ids)), rectangles=len(effect['parent']))
    for k, v in zip(STAGES, stage.T):
        result[k] = dict(total=int(v.sum()), pairs=int((v > 0).sum()),
                         unique=len(np.unique(ids[v > 0])))
    result['rectangle_matched'] = int((stage[effect['parent'], 3] > 0).sum())
    for k, v in zip(('target', 'control'), effect['overlap'].T):
        result[k+'_stable_reads'] = dict(cells=int(v.sum()), rectangles=int((v > 0).sum()))
    return result


def main(out, attribution, pin, archive, clock, table):
    from experiments.E4_67C13_applicability import scoring as s
    meta = c.check(attribution, pin)
    require(tuple(meta['models']) == c.MODELS and meta['fit'] == c.B2 and meta['bridge'] == s.D3,
            'C14 attribution provenance')
    x = c._npz(attribution/'contribution.npz', meta['data'], c.FIELDS)
    data, _, rows, _ = s.cohort(table, clock)
    scene = data['scene']
    history = np.empty(90, int)
    groups = data['ix'][:, :, 0]//34
    history[groups] = np.arange(90).reshape(30, 3)
    units = s.levels(data['ix'], scene, rows)
    require(np.array_equal(x['donors'], c.donor_order(groups))
            and x['delta'].shape == (4, 2, 90, 34, 432) and x['logits'].shape == (4, 90, 34)
            and np.isfinite(x['delta']).all() and np.isfinite(x['logits']).all(),
            'donors and attribution schema')
    g = c._npz(archive/'registered.npz', c.check(archive, G2)['data'], ('mask', 'distance', 'valid'))
    proof = np.unpackbits(g['mask'], axis=-1).astype(bool)
    raw = proof.any(1)
    unique = np.unique(rows['across'][:, 0])
    require(raw.shape == (90, 34, SIZE) and len(unique) == 111
            and not proof[:, 1].reshape(3060, SIZE)[unique].any()
            and not (raw & ~g['valid'][:, None]).any(), 'G2 role and support')
    result, private = {}, dict(across=rows['across'], main=rows['main'], history=history,
                               scene=scene, logits=x['logits'], **{k+'_unit': units[k]
                                                                 for k in ('across', 'main')})
    nearby = (proof & (g['distance'][:, :, None] <= .01)).any(1)
    for mode, target, expected in [('nearby', nearby, 83), ('certificate', raw, 84)]:
        effect = treatments(x, rows['across'], rows['main'], target, raw, g['valid'])
        scope = population(effect, rows)
        require(scope['grid']['unique'] == expected, 'C13-I grid replay')
        models = {key: summary(z, effect, rows, units, history, scene, m)
                  for m, (key, z) in enumerate(zip(c.MODELS, x['logits']))}
        result[mode] = dict(population=scope, models=models)
        private.update({mode+'_'+k: v for k, v in effect.items()})
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **private)
    dump(out/'done.json', dict(attribution=pin, archive=G2, clock=s.CLOCK, table=s.EVAL,
                               models=c.MODELS, stages=STAGES, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    out, attribution, pin, archive, clock, table = sys.argv[1:]
    main(Path(out), Path(attribution), pin, Path(archive), Path(clock), Path(table))
