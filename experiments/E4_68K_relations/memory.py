"""F3 development only. At departure, compress public observed centres.

Each (history, excluded dispatch) is an isolated simulation. Only nominations
of the other dispatches enter storage. This is a restriction on selection,
not on the upstream public plane estimate. No movement or new frame occurs.
The returned arrays include offline audit snapshots, never an online archive.
"""
from itertools import combinations

import numpy as np

from experiments.E4_68F_relations import relook, score


POLICIES = ('cover', 'sum', 'geometry')
TAPS = score.TAPS
SLOTS = len(TAPS) * score.SIZE
PAIRS = np.array(list(combinations(range(4), 2)))


def _centres(public):
    """Transform measured centres into the query coordinate system, never filling holes."""
    z = public['z'][:, TAPS]
    valid = public['valid'][:, TAPS]
    poses, k = public['pose'][:, TAPS], public['k']
    n = score.SHAPE[0]
    score.check(z.shape == valid.shape == (n, len(TAPS), *score.GRID)
                and valid.dtype == bool and np.isfinite(z).all() and (z >= 0).all()
                and np.array_equal(valid, z > 0) and (valid.sum((1, 2, 3)) >= 4).all(),
                'public centre depths')
    score.check(poses.shape == (n, len(TAPS), 4, 4) and k.shape == (n, 3, 3)
                and np.isfinite(poses).all() and np.isfinite(k).all()
                and np.allclose(poses[:, -1], np.eye(4), atol=1.e-5, rtol=0.),
                'query registration')
    v, u = np.divmod(np.arange(score.SIZE), score.GRID[1])
    rays = np.stack([relook.rays(12*u+6, 12*v+6, intr, np.eye(3)) for intr in k])
    depth = z.reshape(n, len(TAPS), -1, 1)
    xyz = (depth * rays[:, None]) @ poses[:, :, :3, :3].swapaxes(-1, -2)
    xyz += poses[:, :, None, :3, 3]
    data = np.concatenate((depth, xyz), -1).reshape(n, SLOTS, 4).astype(np.float32)
    score.check(np.isfinite(data).all() and np.array_equal(valid.reshape(n, -1), data[..., 0] > 0),
                'centre representation')
    return data


def _select(ids, cover):
    """Select from the participating actions only. Integer utilities make ties reproducible."""
    pool, col = np.unique(ids, return_inverse=True)
    # Exact (time, patch) union. Two times along the same ray are distinct observations.
    votes = np.zeros((len(ids), len(pool)), dtype=np.int16)
    votes[np.arange(len(ids))[:, None], col.reshape(ids.shape)] = (4, 3, 2, 1)
    total = votes.sum(0)
    order = np.argsort(-total, kind='stable')
    if not cover:
        return pool[order[:4]], np.array([0, 1])

    # At equal marginal gain, prefer larger independent support, then earlier address.
    best = np.zeros((len(ids), 1), dtype=votes.dtype)
    chosen = []
    for _ in range(4):
        gain = np.maximum(votes - best, 0).sum(0)
        gain[chosen] = -1
        index = order[gain[order].argmax()]
        chosen.append(index)
        best = np.maximum(best, votes[:, index, None])
    # Exhaust all two-record subsets. Final ties use the chronological address pair.
    options = np.asarray(chosen)[PAIRS]
    coverage = votes[:, options].max(-1).sum(0)
    first, second = np.sort(pool[options], axis=1).T
    winner = np.lexsort((second, first, -total[options].sum(1), -coverage))[0]
    return pool[chosen], PAIRS[winner]


def _store(nominations, centres, cover):
    """A snapshot is depth plus xyz in float32 and a uint16 (tap, patch) address."""
    shape = nominations.shape[:2]
    written = np.empty((*shape, 4), dtype=np.uint16)
    kept = np.empty((*shape, 2), dtype=np.intp)
    actions = np.arange(shape[1])
    for h, row in enumerate(nominations):
        for d in actions:
            written[h, d], kept[h, d] = _select(row[actions != d], cover)
    records = centres[np.arange(shape[0])[:, None, None], written]
    retain = np.zeros_like(written, bool)
    np.put_along_axis(retain, kept, True, -1)
    # No second access to the full observation bank after the write.
    return dict(write=written, write_data=records,
                keep=written[retain].reshape(*shape, 2),
                keep_data=records[retain].reshape(*shape, 2, 4),
                evict=written[~retain].reshape(*shape, 2))


def plan(site, public):
    """Seal this result before joining labels. Each call evaluates one nomination model."""
    score.check(site.shape == (*score.SHAPE, len(TAPS), *score.GRID)
                and site.dtype.kind == 'f' and np.isfinite(site).all(), 'public site scores')
    actions = public['action']
    score.check(actions.shape == (*score.SHAPE, 3) and np.isfinite(actions).all(), 'candidate bank')
    centres = _centres(public)
    mask = centres[..., 0] > 0
    # Point-to-segment distance in three dimensions. No fitted motion plane or body labels.
    physical = []
    for points, bank, ok in zip(centres, actions, mask, strict=True):
        dist = relook.swept_distance(points[:, 1:].astype(float), bank.astype(float))
        physical.append(score.top_four(np.where(ok, -dist, -np.inf)[None])[0])
    valid = np.where(mask[:, None], site.reshape(*score.SHAPE, -1), -np.inf)
    saved = dict(direct=score.top_four(site), valid=score.top_four(valid),
                 nearest=np.stack(physical))
    for policy in POLICIES:
        ids = saved['nearest' if policy == 'geometry' else 'valid']
        records = _store(ids, centres, policy != 'sum')
        saved.update({policy+'_'+key: value for key, value in records.items()})
    return saved


def _counts(mask):
    return dict(n=int(mask.sum()), original=int(mask[:, 0].sum()),
                parents=mask.reshape(-1, 3, mask.shape[1]).sum((1, 2)).tolist())


def _audit(saved, policy):
    write, keep, evict, before, after = (saved[policy+'_'+k] for k in
                                        ('write', 'keep', 'evict', 'write_data', 'keep_data'))
    score.check(write.shape == (*score.SHAPE, 4) and keep.shape == evict.shape == (*score.SHAPE, 2)
                and write.dtype == keep.dtype == evict.dtype == np.uint16
                and (write < SLOTS).all() and (np.diff(np.sort(write), axis=-1) > 0).all()
                and np.array_equal(np.sort(write), np.sort(np.concatenate((keep, evict), -1))),
                'write/keep/evict partition')
    retained = (write[..., None] == keep[..., None, :]).any(-1)
    score.check(before.shape == (*write.shape, 4) and after.shape == (*keep.shape, 4)
                and before.dtype == after.dtype == np.float32 and np.isfinite(before).all()
                and (before[..., 0] > 0).all()
                and np.array_equal(write[retained], keep.ravel())
                and np.array_equal(before[retained], after.reshape(-1, 4)), 'retained observation')
    return write, keep


def evaluate(plan, truth, alarm):
    """Use F.score.labels, optionally extended with the centre-only proxy mask.

    A patch match need not match its measured centre. Neither is a clearance test.
    Joint counts intersect the external alarm, without changing any decision.
    """
    y, kind = truth['y'], truth['kind']
    proxy = truth['proxy'].reshape(*score.SHAPE, SLOTS)
    score.check(y.shape == kind.shape == alarm.shape == score.SHAPE
                and y.dtype == alarm.dtype == proxy.dtype == bool
                and not (proxy.any(-1) & (~y | (kind == 0))).any(), 'proxy roster')
    masks = dict(patch=proxy)
    if 'center' in truth:
        centres = truth['center'].reshape(proxy.shape)
        score.check(centres.dtype == bool and not (centres & ~proxy).any(), 'centre proxy')
        masks['center'] = centres
    rows = {}
    for policy in POLICIES:
        rows[policy] = _audit(plan, policy)
    for key in ('direct', 'valid', 'nearest'):
        ids = plan[key]
        score.check(ids.shape == (*score.SHAPE, 4) and ids.dtype.kind in 'iu'
                    and (ids >= 0).all() and (ids < SLOTS).all()
                    and (np.diff(np.sort(ids), axis=-1) > 0).all(), 'address nominations')

    def assess(mask):
        def match(ids):
            return np.take_along_axis(mask, ids, -1).any(-1)

        def report(hits):
            return dict(hit=_counts(hits), joint=_counts(hits & alarm),
                        active=_counts(hits & (kind == 1)), static=_counts(hits & (kind == 2)),
                        active_joint=_counts(hits & alarm & (kind == 1)),
                        static_joint=_counts(hits & alarm & (kind == 2)))

        def compare(candidate, ref):
            return dict(gained=_counts(candidate & ~ref), lost=_counts(ref & ~candidate))

        location, storage = {}, {}
        for key in ('direct', 'valid', 'nearest'):
            ids = plan[key]
            location[key] = dict(first=report(match(ids[..., :1])), four=report(match(ids)))
        for policy, (write, keep) in rows.items():
            written, retained = match(write), match(keep)
            storage[policy] = dict(write=report(written), keep=report(retained),
                                   evicted_last=_counts(written & ~retained),
                                   vs_first_two=compare(retained, match(write[..., :2])))
        comparisons = {name: {stage: compare(match(rows['cover'][j]), match(rows[name][j]))
                              for j, stage in enumerate(('write', 'keep'))}
                       for name in ('sum', 'geometry')}
        return dict(available=report(mask.any(-1)), location=location, storage=storage,
                    cover_vs=comparisons)

    return dict(taps=TAPS, excluded_dispatches=int(y.size), dangerous=_counts(y),
                missing_patch=_counts(y & ~proxy.any(-1)),
                payload_bytes_per_replay=dict(write=72, keep=36),
                **{name: assess(mask) for name, mask in masks.items()})
