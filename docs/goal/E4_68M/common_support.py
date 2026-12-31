"""Read-only post hoc screen audit. Supply m68pipeline1 m68transfer1 m68portscore1."""
import json
from pathlib import Path
import sys
import numpy as np

from endpoint_audit import checked


def audit(model, fit, panel):
    ids = model['ids']
    if not np.array_equal(ids, np.flatnonzero(panel['eligible'])):
        raise ValueError('order')
    truth = panel['y'][ids]
    contact = panel['contact'][ids]
    hy, geo = model['hy'] == 1, model['geometry'] == 1
    both = ~hy & ~geo
    paths = {}
    for arm in ('hy', 'geometry'):
        hits = [fit[f'{arm}_{s}_hit'][ids].any(-1) for s in (6801, 6802, 6803)]
        if any(not np.array_equal(x, hits[0]) for x in hits[1:]):
            raise ValueError('seed paths')
        paths[arm] = hits[0]
        if (truth & both & (fit[arm+'__hit'][ids].any(-1) | (fit[arm+'_pair'][ids] == 1))).any():
            raise ValueError('check withdrawal or surface')
    any_point = paths['hy'] | paths['geometry']
    active = truth & both
    masks = dict(all=np.ones_like(ids, bool), remote=~panel['linked'][ids],
                 core=panel['family'][ids] == 3,
                 related=(panel['family'][ids] != 3) & panel['linked'][ids])
    ref = np.arange(34) == 0
    group = panel['group'][ids]
    persistent = np.stack([truth[group == g].all(0) for g in group])
    pieces = dict(miss=active, persistent=active & persistent, flip=active & ~persistent,
                  persistent_no_point=active & persistent & ~any_point,
                  flip_no_point=active & ~persistent & ~any_point,
                  opportunities=truth & ~persistent, constant=truth & persistent,
                  reported_without_point_or_face=truth & ~both & ~any_point
                  & ~fit['hy__hit'][ids].any(-1) & ~fit['geometry__hit'][ids].any(-1), no_point=active & ~any_point, any_point=active & any_point,
                  hy_point=active & paths['hy'], geometry_point=active & paths['geometry'],
                  any_point_free=both & ~truth & ~contact & any_point,
                  any_point_contact=both & contact & any_point,
                  original_miss=active & ref, original_free=(hy | geo) & ~truth & ~contact & ref,
                  original_contact=(hy | geo) & contact & ref,
                  union_false_free=(hy | geo) & ~truth & ~contact,
                  union_false_contact=(hy | geo) & contact)
    return {k: {name: int(x[mask].sum()) for name, x in pieces.items()} for k, mask in masks.items()}


if __name__ == '__main__':
    pins = ['dd01e5d75bc233ec4560b8bb926d195b9e98fc0a4c2985d73cb702e27056c234',
            '8226ef753a8de75a442bdc932466c67faa510b2ba6f788d87140085489ce7037',
            '658e5a8f764fe755801b4f7d6d9fb16154054acb090fe7a378714a71ac0056ec']
    print(json.dumps(audit(*(checked(Path(p), code, 'cases.npz')
                            for p, code in zip(sys.argv[1:], pins, strict=True))), indent=2))
