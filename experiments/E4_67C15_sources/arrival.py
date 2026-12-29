"""C15-I. Three frozen sources at arrival."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C14_relations import overlap
from . import extent

JOIN = '8d515abd8b472f1e47d67589c4eecfc7f27f05699d1e54f3d9d263c82e8e6a4c'
MODELS = ('H', 'H_U', 'H_cut', 'X', 'base', 'old_H', 'G', 'shift', 'shuffle', 'Z', 'rgb')
QUERIES = ('add_part_H', 'proof_H', 'dual_geo', 'near', 'add_near', 'add_role_H')


def align_scope(label, names, raw_absent, witness):
    require(np.array_equal(label, np.where(names == 'stop', 'STOP', names))
            and np.array_equal(raw_absent, ~witness), 'C14/C15 scope')
    return (label == 'BLOCK') & raw_absent


def group_masks(block, absent, old, current, moving, tested, rigid):
    require(not (absent & ~block).any(), 'missing scope')
    code = old.astype(int)+2*current+4*moving
    groups = dict(block=block, absent=absent)
    for j in range(8):
        groups[f'missing_{j:03b}'] = absent & (code == j)
    none = groups['missing_000']
    groups.update(no_support_rigid=none & rigid, no_support_no_rigid=none & ~rigid,
                  no_support_untested=none & ~tested, no_support_tested=none & tested,
                  free_arrival=absent & moving, free_without_old=absent & moving & ~old)
    return groups


def panel(mask, a, alarms, looked):
    h = mask.any(1)
    result = dict(n=int(mask.sum()), histories=int(h.sum()),
                  groups=len(np.unique(a['group'][h])), scenes=len(np.unique(a['scene'][h])),
                  alerts={k: int(y[mask].sum()) for k, y in alarms.items()})
    result['queries'] = {k: dict(hits=int(y[mask].sum()),
                                no_warning=int((mask & y & ~alarms['H']).sum()))
                         for k, y in looked.items()}
    return result


def main(out, shape, sp, join, score, cp, budget, gp):
    fields = ('value', 'kinds', 'gap', 'label', 'absent', 'group', 'scene')
    values = overlap.private(shape, check(shape, sp), ['dev_'+k for k in fields])
    a = {k: values['dev_'+k] for k in fields}
    b = overlap.private(join, check(join, JOIN), ['names', 'witness', 'surface', 'moving',
                                                 'tested', 'alarm__H', 'alarm__G'])
    c = overlap.private(score, check(score, cp), ['logit__'+k for k in MODELS])
    g = overlap.private(budget, check(budget, gp), ['alarm', *QUERIES])
    label = a['label']
    block = label == 'BLOCK'
    absent = align_scope(label, b['names'], a['absent'], b['witness'])
    alarms = {k: c['logit__'+k] >= 0 for k in MODELS}
    require(np.array_equal(alarms['H'], g['alarm'])
            and np.array_equal(alarms['old_H'], b['alarm__H'])
            and np.array_equal(alarms['G'], b['alarm__G']), 'alarm replay')
    looked = {k: g[k].any(-1) for k in QUERIES}
    proof = a['value'][..., 0]+extent.o.TOL < extent.LIMIT
    old, current, joint = proof.transpose(1, 2, 0, 3)
    moving = b['moving']
    rigid = ((a['kinds'] == 1)[..., None] & (a['gap'].min(-1) < -.001)).transpose(1, 0, 2)
    require(np.array_equal(old, b['surface']) and np.array_equal(old | current, joint)
            and not ((joint | moving) & ~rigid).any()
            and not (moving.any(0) & ~b['tested']).any(), 'address and role support')
    require(all(not (y & ~old.any(0)).any() for y in looked.values()), 'unsupported retrieval')
    groups = group_masks(block, absent, old.any(0), current.any(0), moving.any(0),
                         b['tested'], rigid.any(0))
    require([(absent & u.any(0)).sum() for u in (old, current, joint, moving)]
            == [46, 48, 61, 30], 'C14 and C15 replay')
    for name in ('FREE', 'CONTACT', 'navigation', 'STOP'):
        groups[name] = label == name
    summary = {k: panel(m, a, alarms, looked) for k, m in groups.items()}
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, old=old, current=current, moving=moving, rigid=rigid,
                            tested=b['tested'], **groups, **alarms, **looked)
    dump(out/'done.json', dict(script=digest(__file__), shape=sp, join=JOIN, score=cp,
                               budget=gp, private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(x if i in (2, 5, 7) else Path(x) for i, x in enumerate(sys.argv[1:])))
