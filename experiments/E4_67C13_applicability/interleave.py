"""C13-H. One equal-budget interleave. No fitting, no changes to memory or decisions."""
import sys
from pathlib import Path
import numpy as np

from .history_score import check, dump, digest, _npz, require, B4, D3, RUN, metrics, shifted
from .nominate import mv

RESULT = 'c568d6ac5aef31e50592dae57a20cdef50144efda6e4309bd6517d49bfc3c100'


def mix(x, y):
    """Interleave two ordered slates, skipping duplicate addresses only."""
    require(x.shape == y.shape and x.shape[1:] == (144,), 'slots')
    candidates = np.stack((x, y), -1).reshape(-1, 12, 24)
    require((candidates//mv.CELLS == np.arange(12)[:, None]).all(), 'slot ordering')
    flat = candidates.reshape(-1, 24)
    seen = (flat[:, None] == flat[:, :, None]) & np.tril(np.ones((24, 24), bool), -1)
    new = ~seen.any(2)
    keep = new & (new.cumsum(1) <= 12)
    require((keep.sum(1) == 12).all(), 'slot capacity')
    chosen = flat[keep].reshape(-1, 144)
    return chosen, np.nonzero(keep)[1].reshape(-1, 144) % 2


def variants(plans):
    anchors = ('near_reveal', 'reveal', 'near')
    pairs = [('H_1051', 'H_2027'), ('near_reveal', 'reveal'),
             ('near_reveal', 'near'), ('reveal', 'near')]
    for s in ('1051', '2027'):
        h = 'H_'+s
        pairs.extend((h, k) for k in anchors)
        pairs.extend((k+s, 'near_reveal') for k in
                     ('peer1_H_', 'peer2_H_', 'rgb_', 'Z_', 'shift_H_', 'global_H_', 'ray_'))
        pairs.extend((h, k) for k in ('peer1_'+h, 'peer2_'+h, 'prior', 'fixed'))
    for a, b in pairs:
        for x, y in [(a, b), (b, a)]:
            z, tag = mix(plans[x], plans[y])
            yield x, y, z, tag


def compare(new, old, mask, unit, scene):
    result = metrics(new.astype(float)-old, mask, unit, scene)
    result.update(gained=int((mask & new & ~old).sum()), lost=int((mask & old & ~new).sum()),
                  both=int((mask & old & new).sum()))
    return result


def table(hit, plans, mixed, strata, unit, scene, known, actors):
    def pick(p):
        return np.take_along_axis(hit, p[:, None], axis=2)
    single = {k: pick(x).any(2) for k, x in plans.items()}
    require(all(np.array_equal(v, known[k]) for k, v in single.items()), 'G nominations')
    hits, report = {}, {}
    b = strata['BLOCK']
    for x, y, z, tag in mixed:
        k = x+'__'+y
        values = pick(z)
        v = values.any(2)
        hits[k] = v
        require(not (v & ~(single[x] | single[y])).any(), 'union bound')
        row = {name: metrics(v, mask, unit, scene) for name, mask in strata.items()}
        row['source'] = dict(mean_first=float((tag == 0).sum(1).mean()),
                             only_first=int((b & single[x] & ~single[y] & v).sum()),
                             only_second=int((b & ~single[x] & single[y] & v).sum()),
                             overlap=int((b & single[x] & single[y] & v).sum()),
                             union=int((b & (single[x] | single[y])).sum()))
        row['role'] = [int((b & np.take_along_axis(a, z[:, None], axis=2).any(2)).sum())
                       for a in actors]
        row['vs'] = {key: compare(v, single[key], b, unit, scene)
                     for key in sorted({x, y, 'H_1051', 'H_2027', 'near_reveal'})}
        report[k] = row
    for seed in ('1051', '2027'):
        name = 'H_'+seed
        for k, v in hits.items():
            if k in (name+'__near_reveal', 'near_reveal__'+name):
                report[k]['vs_mixed'] = {j: compare(v, z, b, unit, scene)
                                         for j, z in hits.items()}
    return report, hits


def main(out, source, archive, parent, bridge):
    p = check(parent, RESULT)
    m = check(source, p['source'])
    roster = _npz(bridge/'roster.npz', check(bridge, D3)['roster'],
                  ('actions', 'scenes', 'groups', 'donors'))
    g = roster['groups']
    plans = _npz(source/'selected.npz', m['selected'], m['methods'])
    for i in (1, 2):
        for h in ('H_1051', 'H_2027'):
            plans[f'peer{i}_'+h] = shifted(plans[h], g, i)
    mixed = list(variants(plans))
    with (out/'slates.npz').open('xb') as f:
        np.savez(f, **{x+'__'+y: z for x, y, z, _ in mixed})
    seal = digest(out/'slates.npz')
    require(digest(parent/'coverage.npz') == p['coverage'], 'G3')
    store = check(archive, p['archive'])
    require(store['actor'] == RUN and m['writer'] == B4 and p['bridge'] == D3, 'G bindings')
    data = _npz(archive/'registered.npz', store['data'], ('mask', 'valid', 'distance'))
    ids = np.zeros(90, int)
    ids[g] = np.arange(90).reshape(30, 3)
    scene = roster['scenes'][g[:, 0]]
    unit = np.broadcast_to(ids[:, None], (90, 34))
    proof = np.unpackbits(data['mask'], axis=-1).astype(bool)
    results = {}
    scores = {}
    with np.load(parent/'coverage.npz', allow_pickle=False) as f:
        strata = {k: f[k] for k in ('BLOCK', 'rigid', 'absent', 'other', 'terminal', 'FREE',
                                    'navigation', 'CONTACT', 'stop')}
        for mode in ('certificate', 'nearby'):
            active = proof if mode == 'certificate' else proof & (data['distance'][:, :, None] <= .01)
            ref = {k: f[mode+'_'+k] for k in plans}
            results[mode], hits = table(active.any(1), plans, mixed, strata, unit, scene, ref,
                                        [active[:, 0], active[:, 1]])
            scores.update({mode+'_'+k: v for k, v in hits.items()})
    with (out/'private.npz').open('xb') as f:
        np.savez(f, **scores)
    dump(out/'done.json', dict(parent=RESULT, slates=seal, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', results)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
