"""C18-C. A change in an old sightline nominates a block. No decision uses RGB directly."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C16_value import controlled as d


def intersects(origin, points, axis, length):
    """Minimize squared distance of a finite ray to the swept central rectangle.

    The distance to a closed convex set is convex. Bisect the monotone derivative
    of the squared distance. A strict intersection at an endpoint also holds
    on a nonempty adjacent open subsegment.
    """
    require(axis.shape == (2,) and abs(axis @ axis-1) < 1.e-10 and length >= 0.
            and origin.shape == (3,) and points.shape == (len(points), 3)
            and np.isfinite(points).all() and np.isfinite(origin).all(), 'ray dimensions')
    u, v = axis
    rot = np.array([[u, -v, 0.], [v, u, 0.], [0., 0., 1.]])
    start = origin @ rot
    step = (points-origin) @ rot
    lo = np.zeros(len(points))
    hi = np.ones(len(points))
    bottom = np.array([0., 0., 1.-Body.half])
    top = np.array([length, 0., 1.+Body.half])
    for _ in range(48):
        mid = (lo+hi)*.5
        q = start + mid[:, None]*step
        residual = q-np.clip(q, bottom, top)
        positive = np.einsum('ij,ij->i', residual, step) >= 0.
        hi, lo = np.where(positive, mid, hi), np.where(positive, lo, mid)
    return np.einsum('ij,ij->i', residual, residual) < (Body.radius-EPS)**2


def cues(cam, obs):
    require(np.array_equal(cam['camera_cv'][4], cam['camera_cv'][8])
            and np.array_equal(cam['K_rgb'], d.K) and obs['old'].shape == (480, 832),
            'paired views required')
    pose = cam['camera_cv'][4]
    results = []
    for loc, axis in zip(obs['loc'], obs['axes'], strict=True):
        ids = d.slate(loc)
        y, x = divmod(int(ids[0]), 26)
        v, u = np.indices((96, 96)).reshape(2, -1)
        v, u = v+32*y, u+32*x
        tiles = np.searchsorted(ids, (v//32)*26+u//32)
        old = d.unproject(u, v, obs['old'][v, u], pose)
        prior = d.support(old, axis, .8)
        change = np.any(cam['rgb'][4, v, u] != cam['rgb'][8, v, u], -1)
        select = change & ~prior
        p = old[select]
        tile = tiles[select]
        start = intersects(pose[:3, 3], p, axis, 0.)
        rows = []
        for length in d.LENGTHS:
            visible = intersects(pose[:3, 3], p, axis, length)
            require(not (start & ~visible).any(), 'prefix order')
            rows.append(np.stack([np.bincount(b, minlength=9) for b in
                                  (tiles[change], tile, tile[visible], tile[visible & ~start])]))
        results.append(rows)
    return np.array(results)


def ranking(mass, affinity, order):
    require(mass.shape == affinity.shape and mass.shape[-1] == 9
            and np.isfinite(affinity).all() and (mass >= 0).all(), 'tile score')
    if order == 'count':
        return mass.argmax(-1)
    if order == 'tie':
        return np.where(mass == mass.max(-1, keepdims=True), affinity, -np.inf).argmax(-1)
    require(order == 'visual', 'unknown ordering')
    top = np.where(mass > 0, affinity, -np.inf).max(-1, keepdims=True)
    return np.where(affinity == top, mass, -1).argmax(-1)


def policies(a, source, counts):
    # No off-sweep address can displace an original request.
    prior, rank = source['request'], source['rank']
    available = (a['base'] == 'PASS') & ~prior
    out = dict(original_request=prior, original_rank=rank)
    require(counts.shape == (*rank.shape, 4, 9), 'ray layout')
    h = np.broadcast_to(a['H'][:, :, None, :], (*rank.shape, 9))

    def add(name, pick, mask):
        take = mask & available
        out[name+'_request'] = prior | take
        out[name+'_rank'] = np.where(take, pick, rank)

    for i, name in enumerate(('change', 'outside', 'ray', 'new_only')):
        count = counts[..., i, :]
        mask = count.max(-1) > 0
        add(name, ranking(count, h, 'count'), mask)
        if name == 'ray':
            add('tie', ranking(count, h, 'tie'), mask)
            add('H', ranking(count, h, 'visual'), mask)
            add('wrong', ranking(count, h[:, ::-1], 'visual'), mask)
    for name in ('RGB', 'H'):
        pick = source['policy_'+name+'_rank']
        add('F_'+name, pick, pick != 4)
    return out


def score(a, plan, counts, replies, y, family, events):
    from experiments.E4_67C17_intent import replay
    require(replies.shape == a['old'].shape and np.isin(y, d.Y).all()
            and y.shape == a['base'].shape and (np.diff(replies, axis=-1) >= 0).all(),
            'measurement and truth axes')
    res, verdicts = replay.assessment(a, plan, replies > 0, y, family)
    extra = plan['ray_request'] & ~plan['original_request']
    mass = counts[..., 2, :]
    tied = (mass == mass.max(-1, keepdims=True)).sum(-1) > 1
    audit = dict(ray_ties=int((extra & tied).sum()), histories=len(y),
                 pixels_per_direction=9216, original=int(plan['original_request'].sum()))
    passed = a['base'] == 'PASS'
    missed = passed & (y == 'PENETRATION')
    for name, row in res.items():
        request = plan[name+'_request']
        take = request & ~plan['original_request']
        picked = plan[name+'_rank']
        require(not (request & ~passed).any() and
                np.array_equal(picked[plan['original_request']],
                               plan['original_rank'][plan['original_request']]), 'base mutation')
        row['request_xor_ray'] = int((request != plan['ray_request']).sum())
        row['address_diff_on_common_extra'] = int((extra & take & (picked != plan['ray_rank'])).sum())
        row['extra_by_length'] = take.sum((0, 1)).tolist()
        row['oracle_random_extra'] = replay.expectation(
            passed, plan['original_request'], request, missed & (replies > 0).any(2), family)
        row['random_tile_extra'] = float(((replies > 0).mean(2)*take*missed).sum())
        row['extra_truth'] = {v: int((take & (y == v)).sum()) for v in d.Y}
        row['extra_by_event'] = {k: int(take[events == k].sum()) for k in np.unique(events)}
    return dict(audit=audit, policy=res), verdicts


def existing(root, tag, a):
    from experiments.E4_67C17_intent import transfer as c
    arc = d.Archive(root, 'panel') if tag == 'A' else c.Archive(root, 's67c4scene1')
    values = []
    for n, i in enumerate(range(d.N) if tag == 'A' else a['i']):
        with np.load(io.BytesIO(arc.read(f'numeric/{i:03d}.npz')), allow_pickle=False) as f:
            cam = dict(f)
        obs = arc.read(f'{i:03d}.npz')
        if tag == 'C':
            data = c.old_observation(obs)
        else:
            with np.load(io.BytesIO(obs), allow_pickle=False) as f:
                data = dict(f)
        require(np.array_equal(a['ids'][n, :, 4], data['loc']), 'old source')
        values.append(cues(cam, data))
    return np.stack(values)


def main(out, root, parent, a1, c1):
    from experiments.E4_67C17_intent import replay, support, mechanism
    from experiments.E4_67C5_value.panel import EVENTS
    from experiments.E4_67C4_safety.fixtures import STATES
    stored = replay.load(parent, support.PARENT, 'requests')
    saved, schedules, summary, private = {}, {}, {}, {}
    for tag, folder in [('A', a1), ('C', c1)]:
        a = replay.load(folder, mechanism.RECEIPTS[tag], 'observed')
        source = {k[2:]: v for k, v in stored.items() if k.startswith(tag+'_')}
        counts = existing(root, tag, a)
        plan = policies(a, source, counts)
        schedules[tag] = a, plan, counts, folder
        saved[tag+'_counts'] = counts
        saved.update({tag+'_'+k: v for k, v in plan.items()})
    first = d.seal(out/'requests.npz', saved)
    replies = replay.load(parent, support.PARENT, 'replies')
    for tag, (a, plan, counts, folder) in schedules.items():
        y = replay.load(folder, mechanism.RECEIPTS[tag], 'private', ('truth',))['truth']
        events = np.tile(EVENTS if tag == 'A' else STATES, 24 if tag == 'A' else 18)
        report, verdicts = score(a, plan, counts, replies[tag], y,
                                 np.arange(len(y))//(28 if tag == 'A' else 30), events)
        require(report['policy']['original']['fixed'] == (26 if tag == 'A' else 32), 'prior')
        summary[tag] = report
        private.update({tag+'_'+k: v for k, v in verdicts.items()})
    dump(out/'done.json', dict(parent=support.PARENT, registered=mechanism.RECEIPTS,
                               requests=first, private=d.seal(out/'private.npz', private),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
