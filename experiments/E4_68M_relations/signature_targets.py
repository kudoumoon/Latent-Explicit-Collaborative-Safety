"""M11a. Feasibility on the current F3 grid and strictly fold-specific supervision.
OUT SITE PREP GROUP DATA. No learned predictions are consumed.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import probe_edit, transport_basis as tb, witness_score
from .curve_fit import pinned


def target(active, lo, hi):
    groups = probe_edit.classify(active[:,None], lo, hi)
    return np.select([groups == 0, groups == 1], [1, 0], default=-1).astype(np.int8)


def signature(bits, available, labels):
    """Rows: sites. Columns: actions. Last axis: paths."""
    check(bits.shape == (*labels.shape, available.shape[1]) and len(bits) == len(available)
          and bits.dtype == available.dtype == bool and available.any(1).all()
          and np.isin(labels, [-1,0,1]).all(), 'signature fields')
    known = labels >= 0
    fits = (bits == labels[...,None]) & available[:,None]
    impossible = known & ~fits.any(-1)
    feasible = available & (~known[...,None] | fits).all(1)
    varied = (available[:,None] & bits).any(-1) & (available[:,None] & ~bits).any(-1)
    varying_solutions = (feasible[:,None] & bits).any(-1) & (feasible[:,None] & ~bits).any(-1)
    return dict(impossible=impossible, varied=varied, feasible=feasible,
                multiple=varying_solutions.any(1))


def tally(bits, available, labels):
    r = signature(bits,available,labels)
    possible = r['feasible'].any(-1)
    infeasible = r['impossible'].any(1)
    def n(mask):
        return int(mask.sum())
    out = dict(sites=len(bits), known_centres=n((labels>=0).any(1)), jointly_reachable=n(possible),
               all_individually=n(~infeasible), inconsistent=n(~possible & ~infeasible),
               multiple_signatures=n(r['multiple']), positive=n(labels==1), negative=n(labels==0),
               unresolved=n(labels<0), impossible_positive=n(r['impossible'] & (labels==1)),
               impossible_negative=n(r['impossible'] & (labels==0)),
               disputed_positive=n(r['varied'] & (labels==1)),
               disputed_negative=n(r['varied'] & (labels==0)))
    for j,name in enumerate(tb.PATHS):
        valid = available[:,j,None]
        path = bits[:,:,j]
        out[name] = dict(available=n(valid), matched=n(r['feasible'][:,j]),
                         miss=n(valid & (labels==1) & ~path),
                         false=n(valid & (labels==0) & path))
    return out


def measure(bank, panel, active, labels):
    available = bank.available.numpy()
    bits = bank.gap.numpy() < -.001
    pos = (labels==1).any(1)
    flat = bits.transpose(0,2,1,3)[active]
    truth = labels.transpose(0,2,1)[active]
    site = signature(flat,available[active],truth)
    all_ok = np.zeros_like(active)
    all_ok[active] = site['feasible'].any(-1)
    reachable = np.zeros_like(labels, bool)
    reachable.transpose(0,2,1)[active] = ~site['impossible'] & (truth>=0)
    varied = np.zeros_like(labels,bool)
    varied.transpose(0,2,1)[active] = site['varied']
    h,a,k,b = panel['swap'].T
    check((a==b).all() and np.array_equal(active[h], active[k]), 'swap alignment')
    direct = (labels[h,a]==1) & (labels[k,b]==0)
    local = direct & reachable[h,a] & reachable[k,b]
    joint = direct & all_ok[h] & all_ok[k]
    check(not (joint & ~local).any(), 'joint implies local')
    swap = {}
    for name, valid in [('physical',direct),('individual',local),('joint',joint),
                        ('joint_with_disagreement', joint & (varied[h,a] | varied[k,b]))]:
        use = valid.any(1)
        swap[name] = dict(pairs=int(use.sum()), centres=int(valid.sum()),
                          originals=int((use & (a==0)).sum()),
                          components=len(np.unique(panel['component'][h[use]])))
    reports = {}
    for name, select in [('active',active),('positive',active&pos),('other',active&~pos)]:
        reports[name] = tally(bits.transpose(0,2,1,3)[select], available[select],
                              labels.transpose(0,2,1)[select])
    return reports, swap, dict(all_ok=all_ok,reachable=reachable,varied=varied,
                               physical=direct,local=local,joint=joint)


def save(out,name,**arrays):
    path = out/name
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return digest(path)


def main(out,site,prep,group,data):
    check(pinned(out,site) == probe_edit.SITE, 'M8c input')
    meta = json.loads((site/'done.json').read_bytes())
    comp = witness_score.components(group,data)
    check(digest(site/'sites.npz') == meta['files']['sites.npz'] and
          digest(prep/'public.npz') == witness_score.PUBLIC, 'panel inputs')
    with np.load(prep/'public.npz') as z:
        bank = tb.build(z,'cpu')
    with np.load(site/'sites.npz') as z:
        active = z['masks_active']
        labels = target(active,z['lower_m'],z['upper_m'])
        panel = {k:z[k] for k in ('component','fold','swap','code')}
    with np.load(group/'partition.npz') as partition:
        check(np.array_equal(panel['fold'],partition['fold'][:39])
              and np.array_equal(comp,panel['component']) and panel['swap'].shape==(90,4)
              and not (active & ~bank.valid.numpy()).any(), 'fold or measurement')
    reports, swap, cases = measure(bank,panel,active,labels)
    files = {'cases.npz':save(out,'cases.npz',**cases,**panel)}
    for k in np.unique(panel['fold']):
        tr = np.flatnonzero(panel['fold']!=k)
        name = f'train_{k}.npz'
        files[name] = save(out,name,rows=tr,active=active[tr],labels=labels[tr])
    print(reports, swap, flush=True)
    seal(out, files=files, groups=reports, swaps=swap, site=probe_edit.SITE,
         public=witness_score.PUBLIC, paths=tb.PATHS, script=digest(Path(__file__)),
         scope='F3 development. Same-part interval labels only. A match is existential. '
               'The missing-centre and boundary bands have no label. Multiple counts centres '
               'with distinct feasible vectors differing on unknown actions. Only per-fold '
               'train files may be used as new M11 supervision.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
