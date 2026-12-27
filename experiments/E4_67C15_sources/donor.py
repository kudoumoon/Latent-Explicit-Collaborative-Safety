"""C15-E. Exchange historical address lists, keeping recipient evidence fixed."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C13_applicability.scoring import by_scene, leave
from . import memory as m

B1 = '1bfad50678eb5ad10abe9c71ab67fe66a3bfe76ca2c1ee7e9accf423a2bef3ef'
POPULATION = dict(BLOCK=228, available=130, matched=111, matched_missing=50, missing=86,
                  no_patch=25, no_positive=36, primary=103, secondary=27, unalerted_H=156,
                  unalerted_H_available=103, unalerted_H_no_patch=21, unalerted_H_no_positive=31,
                  unalerted_base=160, unalerted_geo=157)
BLOCK = dict(H_1051=104, H_2027=113, both_spread=98, index_H_1051=125, index_H_2027=123,
             index_geo=118, mix_H_1051=123, mix_H_2027=119, mix_geo=107)
MODES = ('', 'mix_', 'index_')


def exchange(left, right, valid, patch):
    """Axes are recipient, donor and ordered address. No actions or truth."""
    n = len(left)
    single = np.broadcast_to(right, (n, n, m.WIDTH))
    mixed, index = np.empty_like(single), np.empty_like(single)
    for i in range(n):
        own = np.broadcast_to(left[i], left.shape)
        mixed[i] = m.mix(own, right)[0]
        index[i] = m.retain(own, right, np.broadcast_to(valid[i], valid.shape),
                            np.broadcast_to(patch[i], patch.shape))
    return single, mixed, index


def schedules(plans, valid, patch_valid, donors):
    rows = np.arange(len(valid))
    result = {}
    for source in ('both_spread', *('H_'+s for s in m.SEEDS)):
        choices = exchange(plans[m.GEO], plans[source], valid, patch_valid)
        for mode, ids in zip(MODES, choices, strict=True):
            name = mode+'geo' if mode and source == 'both_spread' else mode+source
            require(np.array_equal(ids[rows, rows], plans[name]), 'B1 self '+name)
            if source != 'both_spread':
                for j, peer in enumerate(donors, 1):
                    ref = mode+f'peer{j}_'+source
                    require(np.array_equal(ids[rows, peer], plans[ref]), 'B1 peer '+ref)
            result[name] = ids
    return result


def count(proof, ids):
    """Number of proof addresses per recipient, donor and recipient candidate."""
    picked = np.take_along_axis(proof[:, None], ids[:, :, None], axis=3)
    return picked.sum(axis=3, dtype=np.uint8)


def rates(hit, groups, scenes):
    """Last axis contains the full estimate then each donor-scene deletion."""
    n = len(scenes)
    row = np.arange(n)
    parent = np.argsort(groups.ravel())//3
    same = scenes[:, None] == scenes[None, :]
    peer = (parent[:, None] == parent[None, :]) & ~np.eye(n, dtype=bool)
    other = same & (parent[:, None] != parent[None, :])
    require((peer.sum(1) == 2).all() and not (peer & ~same).any(), 'peer assignment')
    own = hit[row, row, :, None].astype(float)
    paired = hit[peer].reshape(n, 2, -1).mean(1)[..., None]
    local = np.full_like(own, np.nan)
    for i in np.flatnonzero(other.any(1)):
        local[i, :, 0] = hit[i, other[i]].mean(0)
    keys = np.unique(scenes)
    require(len(keys) >= 3, 'donor scene deletion')
    means = np.stack([hit[:, scenes == s].mean(1) for s in keys], axis=-1)
    foreign = scenes[:, None, None] != keys
    means = means*foreign
    total = means.sum(-1, keepdims=True)
    deleted = (total-means)/(len(keys)-1-foreign)
    cross = np.concatenate((total/(len(keys)-1), deleted), axis=-1)
    return dict(own=own, peer=paired, other=local, cross=cross)


def metric(values, mask, unit, scene):
    """Recipient hierarchy as in B2, with a second range deleting donors too."""
    y = values[mask]
    require(np.isfinite(y).all(), 'missing donor')
    keys, means = by_scene([y], unit[mask], scene)
    row = dict(total=float(y[:, 0].sum()), macro=float(means[:, 0].mean()))
    if len(keys) > 1:
        v = leave(means[:, 0])
        row['leave'] = [float(v.min()), float(v.max())]
        if means.shape[1] > 1:
            keep = keys[:, None] != np.unique(scene)
            v = np.mean(means[:, 1:], axis=0, where=keep)
        row['leave_both'] = [float(v.min()), float(v.max())]
    return row


def panel(methods, mask, unit, scene, local=False):
    out = dict(n=int(mask.sum()), histories=int(mask.any(1).sum()),
               groups=len(np.unique(unit[mask]//3)), scenes=len(np.unique(scene[unit[mask]//3])),
               methods={})
    if not mask.any():
        return out
    for name, rates_by_source in methods.items():
        values = {k: v for k, v in rates_by_source.items() if local or k != 'other'}
        for a, b in [('own', 'peer'), ('own', 'cross'), ('peer', 'cross'),
                     ('own', 'other'), ('peer', 'other'), ('other', 'cross')]:
            if b in values and a in values:
                values[a+'_minus_'+b] = values[a]-values[b]
        out['methods'][name] = {k: metric(y, mask, unit, scene) for k, y in values.items()}
    return out


def report(counts, use, groups, scenes):
    unit = np.broadcast_to(np.argsort(groups.ravel())[:, None], use['BLOCK'].shape)
    scene = scenes[groups[:, 0]]
    methods = {k: rates(v > 0, groups, scenes) for k, v in counts.items()}
    for mode in MODES:
        geo = methods[mode+'geo' if mode else 'both_spread']
        for seed in m.SEEDS:
            name = mode+'H_'+seed
            methods[name+'_minus_geo'] = {k: v-geo[k] for k, v in methods[name].items()}
    eligible = (scenes[:, None] == scenes[None, :]).sum(1) > 3
    return dict(all={k: panel(methods, mask, unit, scene) for k, mask in use.items()},
                repeated_scene={k: panel(methods, mask & eligible[:, None], unit, scene, True)
                                for k, mask in use.items()})


def main(out, prediction, pin, target, outcomes):
    require(pin == B1, 'B1 pin')
    b, plans, _ = m.load_seal(prediction, pin)
    slates = schedules(plans, b['valid'], b['patch_valid'], b['donors'])
    with (out/'slates.npz').open('xb') as f:
        np.savez_compressed(f, **slates)
    seal = digest(out/'slates.npz')
    x, proof = m.truth(target, outcomes, b, plans)
    use = m.strata(x, proof, b)
    population = {k: int(v.sum()) for k, v in use.items()}
    require(population == POPULATION, 'B2 population')
    counts = {k: count(proof, v) for k, v in slates.items()}
    rows = np.arange(len(proof))
    hits = {k: int(((v[rows, rows] > 0) & use['BLOCK']).sum()) for k, v in counts.items()}
    require(hits == BLOCK, 'B2 self coverage')
    summary = report(counts, use, b['groups'], b['scenes'])
    summary.update(population=population, self_BLOCK=hits, budget=dict(histories=90, donors=90,
                   candidates=34, slots=m.SLOTS, each=m.K, total=m.WIDTH))
    raw = {k: b[k] for k in ('groups', 'scenes', 'donors', 'actions')}
    raw.update({'scope__'+k: v for k, v in use.items()})
    raw.update({'count__'+k: v for k, v in counts.items()})
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **raw)
    dump(out/'done.json', dict(script=digest(__file__), prediction=pin, target=m.transport.A,
                               outcomes=m.D2, slates=seal, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    dest, prediction, pin, target, outcomes = sys.argv[1:]
    main(Path(dest), Path(prediction), pin, Path(target), Path(outcomes))
