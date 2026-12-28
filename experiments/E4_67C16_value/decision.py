"""C16-C1. Blind paired action triage, source selection and physical reread."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C13_applicability import scoring
from experiments.E4_67C15_sources import readout, role_score
from . import observations as o, motion as m

FIT = '4180af98e0bc7d12acb683bce10e37893f4a12d7011e2d5ccbdac388a4958f94'
MODEL = '4851ea95722f3b8f388658e076ecc42ced984965e7c9695cf74020060dfc4cb7'
CONTROL = '246a2306dd92cd7916ef4d4268c89d14df1b054aadea036dd05734a4343ccf92'
K = 4
NAMES = ('X', 'H', 'rgb', 'Z', 'shift', 'shuffle')
STRONG = ('G', 'dual_motion', 'across_motion')
LOC = ('geo', 'H', 'rgb', 'Z', 'shift', 'shuffle')
# The arrays are scores *before* accessing any newly requested tile.
FIELDS = ('actions', 'reject', 'ticket', 'id', 'tiles', 'vote', 'now', 'rank',
          'all_current', 'order', 'logit')


def top(x, k=K):
    return np.argsort(-x, axis=-1, kind='stable')[..., :k]


def triage(scores, can):
    """One shared review queue per history. No ties broken by served or true ID."""
    require(np.isfinite(scores).all() and can.dtype == bool, 'priority inputs')
    return np.argsort(np.argsort(-np.where(can, scores, -np.inf), axis=-1,
                                 kind='stable'), axis=-1).astype(np.uint8)


def braided(proof, motion):
    """Alternate between learned proof rank and motion, skipping repeats."""
    a, b = top(proof), top(motion)
    y = np.zeros_like(a)
    for j, source in enumerate((a, b, a, b)):
        free = ~(source[..., None] == y[..., None, :j]).any(-1)
        require(free.any(-1).all(), 'four unique addresses')
        y[..., j] = np.take_along_axis(source, free.argmax(-1)[..., None], -1)[..., 0]
    return y


def propose(x, scores, archive):
    """Index test, then fixed-slate interventions. Always query exactly K addresses."""
    cases = {}
    for i, name in enumerate(m.METHODS):
        cases[name] = i, top(x['dynamic'][i])
    cases['static'] = 0, top(x['static'][0])
    cases['cv'] = 0, top(x['cv'][0])
    # Direction uses the highest scoring shared velocity, dynamic breaks equal values.
    order = np.lexsort((-x['dynamic'][0], -x['direction'][0]), axis=-1)
    cases['enter'] = 0, order[..., :K]
    i = m.METHODS.index('near_reveal')
    for name in LOC:
        p = scores['proof_'+name]
        cases['proof_'+name] = i, top(p)
        cases['joint_'+name] = i, braided(p, x['dynamic'][i])
        # Source association counterfactual. Keep addresses and action constant.
    swapped = np.roll(scores['proof_H'].reshape(90, 34, 12, 12), 1, -1)
    cases['joint_rotate'] = i, braided(swapped.reshape(90, 34, 144), x['dynamic'][i])
    for name, ids in archive.items():
        eq = ids[..., None] == x['ids'][i, :, None, None, :]
        require((eq.sum(-1) == 1).all(), 'C15 address identity')
        cases[name] = i, eq.argmax(-1)
    positions = np.stack([v[1] for v in cases.values()])
    base = np.array([v[0] for v in cases.values()])
    require((np.diff(np.sort(positions, axis=-1), axis=-1) > 0).all(), 'repeated address')
    return list(cases), base, positions


def pick(array, base, positions):
    return np.take_along_axis(array[base], positions, axis=-1)


def dedup(tiles):
    """No padding with unrequested evidence. Duplicate or unavailable tiles cost no read."""
    earlier = np.arange(tiles.shape[-1])[:, None] > np.arange(tiles.shape[-1])
    duplicate = ((tiles[..., None] == tiles[..., None, :]) & earlier).any(-1)
    return np.where(duplicate, -1, tiles)


def grant(tiles, bank):
    require(bank.ndim == 2 and bank.shape[0] == tiles.shape[-2]
            and (tiles >= -1).all() and (tiles < bank.shape[-1]).all(), 'tile boundary')
    v = np.zeros_like(tiles, bool)
    available = tiles >= 0
    j = np.broadcast_to(np.arange(len(bank))[:, None], tiles.shape)
    v[available] = bank[j[available], tiles[available]]
    return v


def decide(reject, checked, observed):
    """Static-world research replay. 0=defer, 1=reject. No path to permission."""
    require(reject.dtype == checked.dtype == observed.dtype == bool, 'decision types')
    return reject | (checked & observed)


def save(path, data):
    with path.open('xb') as f:
        np.savez_compressed(f, **data)
    return digest(path)


def main(out, motion, pin, fit, model, old, bridge, control, query, prep, base, geometry, bounds):
    from experiments.E4_67C11_value.ray_extract import _npz
    x = m.load_seal(motion, pin)
    align, z, _ = readout.predictions(fit, FIT)
    ids, evidence, roster = role_score.read(model, MODEL, old, bridge)
    other, _ = scoring.sealed(control, CONTROL)
    fixed = m.METHODS.index('near_reveal')
    require(np.array_equal(ids, align['ids']) and np.array_equal(ids, x['ids'][fixed])
            and np.array_equal(align['actions'], roster['actions'])
            and np.array_equal(align['actions'], x['actions']), 'blind registration')
    query_pin = '44a74db6bc6c1c44135f1ade10ae248623694eab2084a9f49108634c7b800cbc'
    meta = check(query, query_pin)
    data = _npz(query/'addresses.npz', meta['addresses'], ['ids', 'alarm', *meta['methods']])
    require(np.array_equal(ids, data['ids']) and np.array_equal(z['H'] >= 0, data['alarm']),
            'C15 baseline')
    plans, idx, pos = propose(x, evidence, {k: data[k] for k in ('dual_geo', 'add_part_H')})
    chosen = pick(x['ids'][:, :, None], idx, pos)
    actions = x['actions']
    move = actions.any(-1)
    risk = {**{k: z[k] for k in NAMES}, **{k: other[k] for k in STRONG}}
    # Geometry-only control, fixed [0,1] evidence support regardless of modality.
    risk['closest'] = 2*np.maximum(0., x['dynamic'][0].max(-1))-1
    logit = np.stack(list(risk.values()))
    votes = pick(x['cv'] > m.TOL, idx, pos)
    measured = list(o.load_inputs(prep, base, geometry, bounds, actions))
    reject, ticket = [np.stack([r[j] for r in measured]) for j in (0, 1)]
    can = move & ~reject
    order = triage(logit, can)
    xyz = x['cv_xyz']
    tile = np.stack([o.project(k, xyz[:, i], x['cv_ok'][:, i])
                     for i, (_, _, k, _) in enumerate(measured)], axis=1)
    tiles = dedup(pick(tile[:, :, None], idx, pos))
    tiles = np.where(move[None, :, :, None], tiles, -1)
    # Primary risk and independent-source queues. No offline supervision.
    rank = pick(x['direction'], idx, pos)
    private = dict(actions=actions, reject=reject, ticket=ticket, id=chosen,
                   tiles=tiles, vote=votes, order=order, logit=logit, rank=rank)
    first = save(out/'requests.npz', private)
    print('sealed requests', first, flush=True)
    current = np.stack([o.sweep(k, d, a) for (_, _, k, d), a in zip(measured, actions, strict=True)])
    hits = np.stack([grant(tiles[:, i], b) for i, b in enumerate(current)], axis=1)
    all_current = current.any(-1)
    require(not (hits.any(-1) & ~all_current).any(), 'full-scan upper bound')
    # Keep only the per-lookup replies and the explicit exhaustive control.
    measured_pin = save(out/'replies.npz', dict(now=hits, all_current=all_current))
    methods = {}
    for i, name in enumerate(plans):
        methods[name] = dict(requested=int(can.sum()*K), read=int((tiles[i][can] >= 0).sum()),
                             hit=int(hits[i][can].any(-1).sum()), forecast=int(votes[i][can].any(-1).sum()))
    summary = dict(plans=methods, risk=list(risk), moving=int(move.sum()), unknown=int(can.sum()),
                   current=int((can & all_current).sum()), potential=int((move & ticket).sum()),
                   queued=int(((order[0] < K) & can).sum()))
    dump(out/'done.json', dict(stage='blind', motion=pin, fit=FIT, model=MODEL,
                               control=CONTROL, query=query_pin, parents=[digest(p/'done.json') for p in
                               (old, bridge, prep, base, geometry, bounds)],
                               script=digest(__file__), observations=digest(o.__file__),
                               requests=first, replies=measured_pin, plans=plans, risks=list(risk),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if i == 2 else Path(v) for i, v in enumerate(sys.argv[1:])))
