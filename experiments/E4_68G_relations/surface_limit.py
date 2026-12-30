"""Post hoc analytic envelope for the frozen G9 warning.

A destination contributes exp(-distance/radius). Its closest approach includes
the start, hence contribution is in [exp(-|x|/radius), 1] for every motion.
Independent extremal changes per address, candidate and seed need not coexist.
This is an upper bound on reach, never an executable acquisition policy.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .feedback import digest, seal
from .surface import RADIUS, view, warning
from .surface_reply import POLICIES
from .surface_risk import load_seals, SEEDS, TRAINED, f, take, summaries

ACCESS = '93b2a844f0dfa7d110a8edef6db9d926f319505a4d217845f2161c5811ad84c1'


def sigmoid(logits):
    return np.exp(-np.logaddexp(0., -logits))


def bounds(weight, start, valid, offset, ids=None, count=4):
    """Extrema in probability space including the fixed geometry anchor.

    ids=None allows a different choice of addresses for each end of the bound.
    The same four addresses are shared across all actions in the actual replay.
    """
    shape = weight.shape
    f.check(len(shape) == 3 and start.shape == valid.shape == shape[::2]
            and valid.dtype == bool and offset.shape == shape[:2]
            and 0 < count < shape[-1] and (valid.sum(1) > count).all(), 'bound inputs')
    fixed = np.broadcast_to(valid[:, None], shape)
    lo = np.broadcast_to(start[:, None], shape)
    f.check(((weight >= lo-1.e-10) & (weight <= 1.) & (lo >= 0.)).all()
            and np.isfinite(offset).all(), 'motion violates start point')
    loss = np.where(fixed, weight-lo, 0.)
    gain = np.where(fixed, 1.-weight, 0.)

    def selected(values):
        if ids is None:
            return np.partition(values, -count, axis=2)[:, :, -count:].sum(2)
        f.check(ids.shape == (shape[0], count), 'purchase count')
        return take(values, ids).sum(2)
    normal = np.where(fixed, weight, 0.).sum(2)
    mass = np.stack((normal-selected(loss), normal, normal+selected(gain)))
    f.check((mass > 0).all(), 'nonpositive support')
    return sigmoid(offset+np.log(mass))


def extremes(obs, nodes, addresses):
    # Use float64 distances on the actual FP32 input to expose numerical drift.
    full = type(obs)(*(x.double() if x.dtype != torch.bool else x for x in obs))
    with torch.no_grad():
        _, distance, anchor = warning(full, torch.as_tensor(nodes, dtype=torch.float64))
        weights = torch.exp(-distance/RADIUS).numpy()
        first = torch.exp(-torch.linalg.vector_norm(full.center, dim=-1)/RADIUS).numpy()
        fixed = (full.g-anchor).numpy()
        keep = full.valid[:, -1].numpy()
    return {k: bounds(weights, first, keep, fixed, ids) for k, ids in addresses.items()}


def counts(interval, p, y, contact, slack):
    low, middle, high = interval
    f.check((np.diff(interval, axis=0) >= -1.e-10).all() and
            abs(middle-p).max() < slack, 'probability envelope')
    missed, false = y & (p < .5), ~y & (p >= .5)
    # Include numerically ambiguous cases in the possible set. Exclude them from the
    # definitely reachable side of the relaxed bound.
    up, down = high >= .5-slack, low < .5+slack
    return dict(missed=int(missed.sum()), false=int(false.sum()),
                could_recover=int((missed & up).sum()),
                could_clear=int((false & down).sum()),
                contact_could_clear=int((false & down & contact).sum()),
                unreachable_misses=int((missed & ~up).sum()),
                unreachable_false=int((false & ~down).sum()),
                near=int(((abs(high-.5) <= slack) | (abs(low-.5) <= slack)).sum()),
                possible_changes=int(((up & (p < .5)) | (down & (p >= .5))).sum()),
                max_drift=float(abs(middle-p).max()), rise=summaries(high-middle),
                drop=summaries(middle-low))


def main(out, public, trained, access):
    torch.set_num_threads(3)
    load_seals(trained, public)
    f.check(digest(access/'done.json') == ACCESS, 'paid run identity')
    ledger = json.loads((access/'done.json').read_bytes())
    with np.load(public) as data:
        obs = view(data, 'cpu')
    ids, held = {}, {}
    for name in POLICIES:
        file = access/f'score_{name}.npz'
        f.check(digest(file) == ledger['files'][file.name], 'sealed rows')
        with np.load(file) as paid:
            ids[name] = paid['ids']
            held[name] = {k: paid[k] for k in ('y', 'contact', 'path', 'residual')}
    ids['any_four'] = None
    y, contact, p = (held['geometry'][k] for k in ('y', 'contact', 'path'))
    f.check(all(np.array_equal(v['y'], y) and np.array_equal(v['contact'], contact)
                and np.array_equal(v['path'][0], p[0]) for v in held.values()), 'paired predictions')
    slack = 1.e-5
    collection = {k: [] for k in ids}
    detail = {}
    for seed in SEEDS:
        with np.load(trained/f'surface_{seed}.npz') as prediction:
            ranges = extremes(obs, prediction['motion'], ids)
            detail[str(seed)] = {k: counts(a, prediction['risk'], y, contact, slack)
                                 for k, a in ranges.items()}
            for k, a in ranges.items():
                collection[k].append(a)
    arrays = {k: np.mean(stack, axis=0) for k, stack in collection.items()}
    results = {k: counts(arr, p[0], y, contact, slack) for k, arr in arrays.items()}
    for k, data in held.items():
        lower, _, upper = arrays[k]
        trajectory = data['path']
        f.check((trajectory >= lower-slack).all() and (trajectory <= upper+slack).all()
                and (lower >= arrays['any_four'][0]-slack).all()
                and (upper <= arrays['any_four'][2]+slack).all(), 'prefix outside envelope')
        misses = data['residual'] & (trajectory[0] < .5)
        results[k]['residual_missed'] = int(misses.sum())
        results[k]['residual_reachable'] = int((misses & (upper >= .5-slack)).sum())
    path = out/'private.npz'
    with path.open('xb') as fp:
        np.savez_compressed(fp, **arrays)
    seal(out, access=ACCESS, trained=TRAINED, slack=slack, candidates=int(y.size),
         mean=results, seeds=detail, files={path.name: digest(path)},
         scope='Relaxation only. Independent actions and seeds. Frozen paid destinations only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
