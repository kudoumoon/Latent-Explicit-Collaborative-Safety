"""M8a retrospective opportunity audit. Privileged labels, no selection or fitting.

python -m experiments.E4_68M_relations.path_scope OUT PREP RAY
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68I_convergence.bind import save
from . import ray_score as rs, transport_basis as tb
from .curve_fit import pinned

RAY = '048160a402c9eb32e574924462d1576a856678fc1e0082158e64fc1552306afa'


def paired(left, right, common):
    """Pair x centre x path. No shared path is an unobserved comparison."""
    ok = common.any(2)
    check(left.shape == right.shape == common.shape, 'path coverage')
    # The path family is held fixed on the shared active centres of a pair.
    l = (left & common).any(1)
    r = (right & common).any(1)
    support = common.any(1)
    all_alarm = ((right | ~common).all(2) & ok).any(1)
    local = (left & ~right & common).any(1)
    return dict(
        missing=~support.any(1),
        global_same=(l & ~r).any(1),
        global_split=l.any(1) & (~r & support).any(1),
        site_split=l.any(1) & ~all_alarm,
        site_same=local.any(1),
        unavoidable_legal=all_alarm,
        left_ambiguous=((left & common).any(2) & (~left & common).any(2)).any(1),
        right_ambiguous=((right & common).any(2) & (~right & common).any(2)).any(1),
        **{'local_'+name: local[:,j] for j,name in enumerate(tb.PATHS)})


def main(out, prep, ray):
    check(pinned(out,ray) == RAY, 'geometry reference')
    meta = json.loads((ray/'done.json').read_bytes())
    check(digest(prep/'public.npz') == meta['public']
          and digest(ray/'cases.npz') == meta['files']['cases.npz'], 'receipt')
    with np.load(prep/'public.npz') as src:
        v, b = rs.r.estimate(src), tb.build(src,'cpu')
    with np.load(ray/'cases.npz') as z:
        code, active = z['code'], z['active']
        event = np.arange(len(code))//3
        a,c,d = np.where((code[:,None]==2) & (code[None,:]==0) &
                         (event[:,None,None] == event[None,:,None]))
        check(len(a)==90 and np.array_equal(active[a],active[c]),'matched domains')
        avail = b.available.numpy() & active[...,None]
        common = avail[a] & avail[c]
        check(np.array_equal(common,avail[a]) and np.array_equal(common,avail[c]),
              'matched supports required for reported whole-method comparisons')
        native = b.gap.numpy()
        flip, gap = {}, []
        for j,name in enumerate(tb.PATHS):
            g = rs.predictions(v,name)
            m = np.where(avail[:,None,:,j],g,np.inf).min(-1)
            check(np.allclose(m,z[name+'_teacher_min'],atol=1.e-10,rtol=0), 'teacher replay')
            flip[name] = int((((g < -rs.audit.TOL) != (native[...,j] < -rs.audit.TOL))
                               & avail[:,None,:,j]).sum())
            gap.append(g)
    hit = np.stack(gap,-1) < -rs.audit.TOL
    by_pair = paired(hit[a,d],hit[c,d],common)
    by_pair['both_ambiguous'] = by_pair['left_ambiguous'] & by_pair['right_ambiguous']
    moved = (b.address.numpy()!=np.arange(active.shape[1])[None,:,None,None]) & b.visible.numpy()
    different = moved.any(-1) & avail
    split = ((hit & avail[:,None]).any(-1) & (~hit & avail[:,None]).any(-1))
    for name,x in [('left',a),('right',c)]:
        by_pair[name+'_moved_ambiguous'] = (different[x].any(2) & split[x,d]).any(1)
    summary = {k:int(v.sum()) for k,v in by_pair.items()}
    path = save(out,'cases.npz',danger=a,legal=c,action=d,**by_pair)
    seal(out,ray=RAY,public=meta['public'],files={'cases.npz':path},pairs=len(a),
         unique_endpoints=len(set(zip(np.r_[a,c],np.r_[d,d]))),totals=summary,
         off_site=dict(zip(tb.PATHS,different.sum((0,1)).tolist())),
         active=int(active.sum()),float32_class_changes=flip,
         purpose='Privileged hard crossing opportunities. Not a learned result, a bound on soft '
                 'scores, evidence of identity at an old address, or a physical certificate.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
