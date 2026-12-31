"""M41. Score held F2 exchanges after inference. OUT RUN OWNER ARMCHECK."""
from itertools import combinations
from pathlib import Path
import sys
import json

import numpy as np

from . import inside_route as ir, optional_score as os
from .leverage import check, load, digest, seal, OWNER, pinned
from .signature_targets import save


def score(base, lo, hi, target, contact, component, keep):
    check(lo.shape == target.shape == base.shape == hi.shape and lo.ndim == 3
          and (lo <= hi).all() and target.shape[1] == 2, 'pair shape')
    both = (base == target).all(1)
    ok = (np.where(target, lo, ~hi)).all(1)
    possible = (np.where(target, hi, ~lo)).all(1)
    sel = np.broadcast_to(keep, both.shape)
    row = {}
    for cat, use in [('flip', target[:, 0] != target[:, 1]), ('stable_danger', target.all(1)),
                     ('stable_legal', ~target.any(1))]:
        m = sel & use
        q = m[:, None]
        gain = m & ~both & ok
        loss = m & both & ~possible
        def parts(z):
            return [int((z[component == g]).sum()) for g in np.unique(component)]
        row[cat] = dict(n=int(m.sum()), correct=int((m & both).sum()), post=int((m & ok).sum()),
                        upper=int((m & possible).sum()), uncertain=int((m & (lo != hi).any(1)).sum()),
                        broke=int(loss.sum()), repaired=int(gain.sum()), loss=parts(loss),
                        gain=parts(gain), double_inversion=int((loss & (lo == hi).all(1)
                                                               & (lo != base).all(1)).sum()),
                        changed=int((q & (lo == hi) & (lo != base)).sum()))
    for key, label in [('danger', target), ('contact', contact), ('free', ~(target | contact))]:
        use = sel[:, None] & label
        row[key] = dict(ends=int(use.sum()), errors=int((use & (base != target)).sum()),
                        definite_errors=int((use & (lo == hi) & (lo != target)).sum()),
                        unknown=int((use & (lo != hi)).sum()))
    return row


def main(out, run, owner, arm):
    key = pinned(out, run)
    note = json.loads((run/'done.json').read_bytes())
    check(note['script'] == digest(Path(ir.__file__)) and note['model'] == ir.lr.lev.fs.PINS['model']
          and note['transfer'] == ir.lr.lev.fs.PINS['fit'], 'native identity')
    with load(out, run, key) as z:
        data = {k: z[k] for k in ('rows', 'risk', 'upper', 'low', 'high', 'pick', 'unknown',
                                  'initial', 'before', 'after')}
    ids = ir.IDS
    with load(out, owner, OWNER) as o, load(out, arm, os.F2) as arms:
        jj = np.searchsorted(o['ids'], ids)
        check(np.array_equal(o['ids'][jj], ids) and np.array_equal(arms['index'], ids)
              and np.array_equal(arms['component'], o['component'][jj]), 'F2 panel')
        truth, contact = o['y'][jj], o['contact'][jj]
        comp, remote = o['component'][jj], ~o['linked'][jj]
        check(np.array_equal(truth, arms['status'] == 'BLOCK')
              and np.array_equal(contact, arms['status'] == 'CONTACT')
              and np.array_equal(arms['remote'], remote) and len(set(comp)) == 11
              and remote.sum() == 32, 'labels')
        group = arms['group'].reshape(12, 4)
        check((group == group[:, :1]).all() and len(np.unique(group)) == 12, 'grouping')
        member = arms['active']
    index = {(int(i), int(j), mode): t for t, (i, j, mode) in enumerate(data['rows'])}
    check(len(index) == 480 and np.array_equal(data['rows'],
          np.asarray([row for g in ids.reshape(-1, 4) for row in ir.exchanges(g)])), 'schedule')
    pairs = np.array([p for g in ids.reshape(-1, 4) for p in combinations(g, 2)])
    j = np.searchsorted(ids, pairs)
    orig = np.vectorize(lambda h: index[h, h, 'native'])(pairs)
    check((comp[j[:, 0]] == comp[j[:, 1]]).all() and (remote[j[:, 0]] == remote[j[:, 1]]).all()
          and np.array_equal(data['low'][orig], data['high'][orig]), 'pair identity')
    base = data['low'][orig]
    summary, arrays = {}, dict(pairs=pairs, base=base, truth=truth[j], contact=contact[j],
                               comp=comp[j[:, 0]], remote=remote[j[:, 0]])
    examples = []
    for mode in ir.MODES:
        ix = np.array([[index[h, d, mode], index[d, h, mode]] for h, d in pairs])
        lo, hi = data['low'][ix], data['high'][ix]
        arrays[mode+'_low'] = lo
        arrays[mode+'_high'] = hi
        info = {}
        for label, filt in [('all', np.ones((72, 1), bool)), ('remote', remote[j[:, :1]])]:
            for subset, slots in [('original', np.arange(34) == 0), ('full', np.arange(34) >= 0)]:
                info[label+'_'+subset] = score(base, lo, hi, truth[j], contact[j],
                                               comp[j[:, 0]], filt & slots)
        summary[mode] = info
    for h in (88, 90, 101, 102):
        for d in ids[(ids//4) == h//4]:
            for mode in (('native',) if d == h else ir.MODES):
                r = index[h, d, mode]
                i = np.searchsorted(ids, h)
                pick = int(data['pick'][r, 0])
                sites = np.flatnonzero(np.unpackbits(data['after'][r, 0]))
                examples.append(dict(history=h, donor=int(d), mode=mode, danger=bool(truth[i, 0]),
                    contact=bool(contact[i, 0]), alert=[int(data[k][r, 0]) for k in ('low', 'high')],
                    risk=[float(data[k][r, 0]) for k in ('risk', 'upper')], sites=sites.tolist(),
                    pick=pick, member=None if pick < 0 else bool(member[i, pick])))
    sha = save(out, 'cases.npz', **arrays)
    seal(out, files={'cases.npz': sha}, script=digest(Path(__file__)), experiment=key,
         owner=OWNER, arm=os.F2, components=np.unique(comp).tolist(),
         methods=summary, examples=examples,
         scope='F2 group replay. Three donors per historical endpoint. Development only, '
               'no test generalization, removal, authentication or actual motion.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
