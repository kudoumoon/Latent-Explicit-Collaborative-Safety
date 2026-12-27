"""C13-G3. Counterfactual evaluation only. No actor or outcome enters nomination."""
import sys
from pathlib import Path
import numpy as np

from experiments.E4_67C11_value.screen import shifted
from experiments.E4_67C11_value.pair_run import B4
from .historic import RUN, check, _npz, digest, dump, mv, require
from .oracle import CLOCK
from .scoring import by_scene, leave, D3

VERIFY = '058846fefd68c63a65b90392bea49b57d44c63a7da4fdd35fbf52ab4bed70478'


def random_hits(count):
    """Per-slot uniform sample without replacement, including all missing cells."""
    available = mv.CELLS-np.arange(12)
    miss = np.maximum(0., 1.-count[..., None]/available)
    return 1.-miss.prod((-2, -1))


def metrics(y, pick, unit, scene):
    yy = y[pick].astype(float)
    result = dict(n=len(yy), hits=float(yy.sum()))
    if len(yy):
        keys, r = by_scene([yy], unit[pick], scene)
        result.update(groups=len(np.unique(unit[pick]//3)), scenes=len(keys), macro=float(r.mean()))
        if len(r) > 1:
            z = leave(r[:, 0])
            result.update(leave=[float(z.min()), float(z.max())])
    return result


def evaluate(a, plans, strata, u, scene):
    n = a.shape[0]
    hits = dict(grid=a.any(2))
    for k, idx in plans.items():
        require(idx.shape == (n, 144), 'budget')
        hits[k] = np.take_along_axis(a, idx[:, None, :], axis=2).any(2)
    slots = a.reshape(n, 34, 12, mv.CELLS).sum(-1)
    hits['uniform'] = random_hits(slots)
    require(all((x <= hits['grid']).all() for x in hits.values()), 'grid bound')
    scope = dict(**strata, available=hits['grid'] & strata['BLOCK'])
    reports = {}
    for name, values in hits.items():
        r = {k: metrics(values, mask, u, scene) for k, mask in scope.items()}
        if name.startswith('H_'):
            other = {}
            x = values & strata['BLOCK']
            for key, v in hits.items():
                delta = metrics(values.astype(float)-v, strata['BLOCK'], u, scene)
                if key != 'uniform':
                    delta.update(gain=int((x & ~v).sum()), loss=int((~x & v & strata['BLOCK']).sum()))
                other[key] = delta
            r['delta'] = other
        reports[name] = r
    return reports, hits


def main(out, source, sp, archive, ap, bridge, clock, verified, actor):
    meta, store = check(source, sp), check(archive, ap)
    require(store['actor'] == RUN and meta['writer'] == B4, 'G registration')
    plans = _npz(source/'selected.npz', meta['selected'], meta['methods'])
    roster = _npz(bridge/'roster.npz', check(bridge, D3)['roster'],
                  ('actions', 'scenes', 'groups', 'donors'))
    a = check(clock, CLOCK)
    names = _npz(clock/'pairs.npz', a['pairs'], ('rows', 'names', 'common'))['names']
    e = _npz(clock/'intervals.npz', a['edges'], ('edges', 'contacts'))['edges']
    has = np.zeros((90, 34), bool)
    has[e[:, 0].astype(int), e[:, 1].astype(int)] = True
    ref = check(verified, VERIFY)
    require(ref['motion'] == RUN and digest(verified/'private.npz') == ref['private']
            and digest(actor/'gaps.npz') == check(actor, RUN)['data'], 'actor references')
    with np.load(actor/'gaps.npz', allow_pickle=False) as f:
        kinds, terms = f['kinds'], f['edges']
    with np.load(verified/'private.npz', allow_pickle=False) as f:
        terminal = np.zeros_like(has)
        k = terms[f['guarantee'][:, :, 2].any(1)]
        terminal[k[:, 0].astype(int), k[:, 1].astype(int)] = True
        allowed = f['actors'][:, :, 2] == 0
    g = roster['groups']
    ids = np.zeros(90, int)
    ids[g] = np.arange(90).reshape(30, 3)
    unit = np.broadcast_to(ids[:, None], has.shape)
    scene = roster['scenes'][g[:, 0]]
    require((roster['scenes'][g] == scene[:, None]).all(), 'scene map')
    for i in (1, 2):
        for k in ('H_1051', 'H_2027'):
            plans[f'peer{i}_'+k] = shifted(plans[k], g, i)
    data = _npz(archive/'registered.npz', store['data'], ('mask', 'valid', 'distance'))
    proof = np.unpackbits(data['mask'], axis=-1).astype(bool)
    require(not (proof.any(-1) & (~allowed | (kinds != 1)[:, :, None])).any(), 'actor consistency')
    strata = {k: names == k for k in np.unique(names)}
    block = strata['BLOCK']
    possible = (allowed & (kinds == 1)[:, :, None]).any(1)
    require((block & ~has).sum() == 86 and (block & terminal).sum() == 42, 'A and D scope')
    strata.update(absent=block & ~has, other=block & ~terminal,
                  terminal=block & terminal, rigid=block & possible)
    record = {}
    results = {}
    for mode in ('certificate', 'nearby'):
        active = proof if mode == 'certificate' else proof & (data['distance'][:, :, None] <= .01)
        record[mode], hits = evaluate(active.any(1), plans, strata, unit, scene)
        for k, v in hits.items():
            results[mode+'_'+k] = v
        record[mode]['actor_totals'] = dict(primary=int((active[:, 0].any(-1) & block).sum()),
                                           secondary=int((active[:, 1].any(-1) & block).sum()))
    with (out/'coverage.npz').open('xb') as f:
        np.savez(f, **results, **strata)
    record['invalid'] = int((~data['valid']).sum())
    dump(out/'done.json', dict(source=sp, archive=ap, D=VERIFY, A=CLOCK, bridge=D3,
                               coverage=digest(out/'coverage.npz'),
                               summary=dump(out/'summary.json', record)))


if __name__ == '__main__':
    main(*(a if i in (2, 4) else Path(a) for i, a in enumerate(sys.argv[1:])))
