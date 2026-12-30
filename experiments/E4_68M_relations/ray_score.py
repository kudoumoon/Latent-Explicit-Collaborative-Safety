"""M8a. Direct geometry versus privileged selection, before fitting. OUT PREP CLOCK."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68I_convergence.bind import save
from . import material_audit as audit, material_model as model, ray_motion as r
from .curve_fit import pinned
from .material_fit import CLOCK


def predictions(v, mode):
    """No scoring data. Hypotheses only, SI. Unsupported sites are masked by the caller."""
    if mode == 'static':
        motion = np.zeros_like(v.motion['ray'])
    else:
        motion = v.motion[mode]
    values = []
    for i in range(0,len(v.point),3):
        args = [torch.from_numpy(a[i:i+3]) for a in (v.point,motion,v.plane,v.action)]
        values.append(model.clearance(*args).numpy())
    return np.concatenate(values)


def report(v, mask, past, code, contact, component):
    check(np.all(mask <= v.valid) and np.all(mask.any(1)) and np.isfinite(past).all(),
          'teacher coverage')
    truth = past-v.point[:,None]
    stable = (np.linalg.norm(truth[:,0],axis=-1) <= .005) & mask
    moving = ~stable & mask
    changed = v.observed[:,0] & (np.abs(v.delta[:,0]) > .005)
    common = np.logical_and.reduce(list(v.mask.values()))
    ledger = dict(code=code, contact=contact, component=component, active=mask,
                  current_valid=v.valid, common=common)
    results = {}
    for mode in ('static', *r.METHODS):
        gap = predictions(v, mode)
        valid = v.valid if mode == 'static' else v.mask[mode]
        for name, use in [('all',valid), ('common',common), ('teacher',common & mask)]:
            key = mode+'_'+name
            seen = use.any(-1)
            best = np.where(use[:,None], gap, np.inf).argmin(-1)
            minima = np.take_along_axis(gap,best[...,None],-1)[...,0]
            best[~seen] = -1
            minima[~seen] = 0.
            ledger[key+'_pick'] = best
            ledger[key+'_min'] = minima
            ledger[key+'_seen'] = seen
            metrics = audit.stats(code, contact, component, minima, seen)
            alarm = (minima < -audit.TOL) & seen[:,None]
            metrics['original_legal_alarms'] = int((alarm[:,0] & (code[:,0] == 0)).sum())
            metrics['available_centres'] = int(use.sum())
            metrics['true_active_available'] = int((use & mask).sum())
            results[key] = metrics
        pred = np.zeros_like(truth) if mode == 'static' else v.motion[mode]
        err = np.linalg.norm(pred-truth,axis=-1)
        for label, select in [('moving',moving),('stable',stable)]:
            positions = (common & select)[:,None].repeat(3,1)
            check(positions.any(),'empty error domain')
            results[mode+'_teacher'][label] = dict(
                n=int(positions.sum()), mae_m=float(err[positions].mean()),
                by_time_m=[float(e[common & select].mean()) for e in err.transpose(1,0,2)])
    counts = dict(active=int(mask.sum()), moving=int(moving.sum()), changed=int(changed.sum()),
                  intersection=int((changed & moving).sum()), common=int(common.sum()),
                  valid=int(v.valid.sum()), common_active=int((common & mask).sum()))
    return counts, results, ledger


def main(out, prep, clock):
    check(pinned(out,clock)==CLOCK,'clock receipt')
    meta = json.loads((clock/'done.json').read_bytes())
    check(digest(prep/'public.npz') == meta['public'] and
          all(digest(clock/k) == meta['files'][k] for k in ('material.npz','scoring.npz')),
          'data identity')
    with np.load(prep/'public.npz') as src:
        v = r.estimate(src)
    with np.load(clock/'material.npz') as m, np.load(clock/'scoring.npz') as t:
        counts, results, ledger = report(v, m['mask'], m['past'], t['code'], t['contact'], t['component'])
    cases = save(out,'cases.npz',**ledger)
    seal(out, clock=CLOCK, public=meta['public'], counts=counts, results=results,
         files={'cases.npz':cases}, scripts={p.name:digest(p) for p in map(
             Path,(__file__,r.__file__,model.__file__,audit.__file__))},
         scope='F3 train only, geometry hypotheses. All uses each input support. Common uses '
         'the same valid centres across methods. Teacher also selects true active centres. '
         'No physical pass or execution. Active-only prediction and total alarm differ. '
         'Errors in metres on common active centres at 24,36,42. Moving iff the measured '
         'material displacement exceeds 5 mm at frame 24. A ray change is not a correspondence.')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path, sys.argv[1:]))
