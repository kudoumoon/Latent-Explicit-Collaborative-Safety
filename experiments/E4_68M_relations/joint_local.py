"""M12 local consequences on the same centres as M11b. OUT MODEL SITE PREP OLD.

Evaluate the distribution on four *joint* outcomes directly. The independent
XOR decomposition is also checked, including float32 weight-sum drift.
"""
import json
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import signature_local as local
from .curve_fit import pinned
from .signature_fit import JOINT_ARMS, JOINT_TRAIN

VERSIONS = ('m11b', 'm12')
PAIR_FIELDS = ('four', 'xor', 'marginal_sum')


class Panel(NamedTuple):
    bits: np.ndarray          # centre, action, path
    label: np.ndarray         # centre, action
    available: np.ndarray     # centre, path
    use: np.ndarray           # known and disputed actions D
    k: np.ndarray
    i: np.ndarray             # centre of each unordered pair
    a: np.ndarray
    b: np.ndarray
    code: np.ndarray          # pair, path. 00, 01, 10, 11 in increasing order
    truth: np.ndarray
    states: np.ndarray
    unreachable: np.ndarray
    scale: np.ndarray


def panel(bits, label, available):
    check(bits.ndim == 3 and bits.dtype == available.dtype == bool
          and bits.shape[:2] == label.shape and available.shape == bits.shape[::2]
          and available.any(1).all() and np.isin(label, [-1, 0, 1]).all(), 'joint panel')
    use = ((label >= 0) & (bits & available[:, None]).any(-1)
           & (~bits & available[:, None]).any(-1))
    k = use.sum(1)
    left, right = np.triu_indices(label.shape[1], k=1)
    i, pick = np.nonzero(use[:, left] & use[:, right])
    a, b = left[pick], right[pick]
    code = 2*bits[i, a].astype(np.int8)+bits[i, b]
    truth = 2*label[i, a]+label[i, b]
    possible = np.stack([((code == j) & available[i]).any(1) for j in range(4)], axis=1)
    states = possible.sum(1)
    unreachable = ~possible[np.arange(len(i)), truth]
    scale = 1./(k[i]-1)
    check((states >= 2).all() and np.array_equal(np.bincount(i, minlength=len(k)), k*(k-1)//2)
          and np.isclose(2*scale.sum(), k[k > 1].sum(), rtol=1.e-12, atol=0.), 'pair coverage')
    return Panel(bits, label, available, use, k, i, a, b, code, truth, states, unreachable, scale)


def scopes(p):
    diff = (p.truth == 1) | (p.truth == 2)
    sizes = dict(states4=p.states == 4, states3=p.states == 3, states_le2=p.states <= 2)
    return dict(all=np.ones(len(diff), bool), **sizes, different=diff,
                **{'different_'+name: diff & mask for name, mask in sizes.items()},
                unreachable=p.unreachable)


def coverage(p):
    counts = {}
    for name, keep in scopes(p).items():
        counts[name] = dict(pairs=int(keep.sum()), centres=len(np.unique(p.i[keep])),
                            weight=float(p.scale[keep].sum()), unreachable=int(p.unreachable[keep].sum()),
                            outcomes=np.bincount(p.truth[keep], minlength=4).tolist())
    return dict(centres=len(p.k), k0=int((p.k == 0).sum()), k1=int((p.k == 1).sum()),
                paired_centres=int((p.k > 1).sum()), bits=int(p.k.sum()),
                positive_bits=int((p.label[p.use] == 1).sum()), groups=counts)


def errors(p, weights):
    """Return unscaled pair errors, per-centre marginal and training XOR sums."""
    check(weights.shape == p.available.shape and (weights >= 0).all()
          and np.isfinite(weights).all() and not weights[~p.available].any()
          and np.allclose(weights.sum(1, dtype=float), 1., rtol=local.RTOL, atol=0.), 'weights')
    weights = weights.astype(float, copy=False)
    mass = np.einsum('cap,cp->ca', p.bits, weights)
    marginal = np.where(p.use, (mass-p.label)**2, 0.)
    q = np.stack([((p.code == j)*weights[p.i]).sum(1) for j in range(4)], axis=1)
    four = ((q-np.eye(4)[p.truth])**2).sum(1)
    different = (p.truth == 1) | (p.truth == 2)
    xor = (q[:, 1]+q[:, 2]-different)**2
    both = marginal[p.i, p.a]+marginal[p.i, p.b]
    # joint_target trains on the mass of incorrect parity. For raw weights
    # summing to 1 + delta this differs slightly from the event Brier.
    wrong = np.where(different, q[:, 0]+q[:, 3], q[:, 1]+q[:, 2])**2
    drift = float(np.max(np.abs(four-both-xor), initial=0.))
    check(max(drift, np.max(np.abs(four-both-wrong), initial=0.)) <= 4*local.RTOL,
          'four-class Brier decomposition')
    train_xor = np.bincount(p.i, weights=p.scale*wrong, minlength=len(p.k))
    return np.stack((four, xor, both), axis=1), marginal.sum(1), train_xor, drift


def ratio(total, n):
    return float(total/n) if n else None


def summarize(p, weights, component):
    values, marginal, train_xor, drift = errors(p, weights)
    totals, means = [], {}
    for name, keep in scopes(p).items():
        # The scale always uses all of D, even in a subset such as states4.
        scale = p.scale[keep]
        item = np.stack([np.bincount(p.i[keep], weights=scale*v[keep], minlength=len(p.k))
                         for v in values.T], axis=1)
        totals.append(item)
        means[name] = [ratio(v, scale.sum()) for v in item.sum(0)]
    paired = totals[0]
    single = np.where(p.k == 1, marginal, 0.)
    check(np.allclose(paired[:, 2]+single, marginal, rtol=1.e-12, atol=1.e-12),
          'marginal pair multiplicity')
    per_site = np.column_stack((marginal, paired[:, 1], paired[:, 0]+single, marginal+train_xor))
    overall = [ratio(v, p.k.sum()) for v in per_site.sum(0)]
    by_component = [ratio(per_site[component == c, 2].sum(), p.k[component == c].sum())
                    for c in np.unique(component)]
    report = dict(per_bit=overall, pairs=means, max_closure_delta=drift,
                  component_joint=by_component)
    return report, per_site, np.stack(totals, axis=1)


def inputs(out, model, site, prep, old):
    previous, bank, active, label, component = local.inputs(out, old, site, prep)
    key = pinned(out, model)
    current = json.loads((model/'done.json').read_bytes())
    fields = ('public', 'group', 'dataset', 'target', 'owners', 'parent', 'labels', 'cache',
              'paths', 'fixed_from', 'site', 'steps', 'seeds', 'pin', 'order')
    check(current['architecture'] == 'JointSignature' and current['arms'] == list(JOINT_ARMS)
          and current['trained'] == list(JOINT_TRAIN)
          and all(current[k] == previous[k] for k in fields), 'M12 model edition')
    return key, (previous, current), bank, active, label, component


def predictions(old, model, meta, bank, active, bits, arm):
    """Check both sealed support tensors, then retain only same-site conditional weights."""
    archive = []
    for seed in local.SEEDS:
        name = f'{arm}_{seed}.npz'
        pair, audits = [], {}
        for version, folder, info in zip(VERSIONS, (old, model), meta, strict=True):
            check(digest(folder/name) == info['files'][name], version+' '+name+' hash')
            with np.load(folder/name) as z:
                source, fixed, weights = z['source'], z['fixed'], z['weights']
                _, audit = local.reconstruct(bits, bank.available.numpy(), bank.valid.numpy(),
                                             weights, source, z['support'], arm)
            if not pair:
                before = source, fixed
            else:
                check(np.array_equal(source, before[0]) and np.array_equal(fixed, before[1]),
                      name+' changed frozen identity or fixed marginal')
            pair.append(weights[active])
            audits[version] = audit
        check(arm != 'original' or np.array_equal(*pair), 'M8b control changed')
        archive.append(np.stack(pair))
        yield str(seed), archive[-1], audits
    yield 'mean', np.mean(archive, axis=0, dtype=float), None


def main(out, model, site, prep, old):
    pin, meta, bank, active, label, component = inputs(out, model, site, prep, old)
    bits = (bank.gap < -.001).numpy()
    rows, centres = np.where(active)
    comp = component[rows]
    p = panel(bits.transpose(0, 2, 1, 3)[active], label.transpose(0, 2, 1)[active],
              bank.available.numpy()[active])
    counts = coverage(p)
    check(counts['bits'] > 0, 'no supervised bits')
    methods, audit, records = {}, {}, {}
    for arm in JOINT_ARMS:
        methods[arm] = {}
        for seed, pair, drift in predictions(old, model, meta, bank, active, bits, arm):
            tag = f'{arm}_{seed}'
            if drift is not None:
                audit[tag] = drift
            scores = {}
            for version, weights in zip(VERSIONS, pair, strict=True):
                summary, sites, grouped = summarize(p, weights, comp)
                scores[version] = summary
                records[f'{tag}_{version}_weights'] = weights
                records[f'{tag}_{version}_sites'] = sites
                records[f'{tag}_{version}_groups'] = grouped
            methods[arm][seed] = scores
        print(arm, methods[arm]['mean'], flush=True)
    path = out/'joint_local.npz'
    per_bit = ('marginal', 'xor', 'four_plus_singletons', 'training_form')
    with path.open('xb') as stream:
        np.savez_compressed(stream, rows=rows, centres=centres, component=comp, groups=list(scopes(p)),
                            per_bit=per_bit, pair_fields=PAIR_FIELDS, **p._asdict(), **records)
    seal(out, train=pin, old=local.MODEL, site=meta[0]['site'], public=meta[0]['public'],
         script=digest(Path(__file__)), files={path.name:digest(path)}, arms=JOINT_ARMS,
         seeds=local.SEEDS, components=np.unique(comp).tolist(), counts=counts,
         pair_fields=PAIR_FIELDS, per_bit_fields=per_bit, methods=methods, audit=audit,
         scope='F3 development OOF. Same true active centres. No execution. '
         'D contains known bits with both outcomes among available paths. For each unordered '
         'pair a < b the outcome order is 00,01,10,11. Different means true 01 or 10. '
         'Unreachable truths included. Pair means use 1/(k-1) within each group, with k '
         'from all D at that centre. marginal_sum is the sum for both actions. Per-bit '
         'scores divide the full weighted sum by sum(k), including k=1 marginal only. '
         'Training form uses squared wrong-parity mass. Mean averages raw path weights '
         'before scoring. No renormalization. component_joint follows components order. '
         'Private _sites and _groups hold additive numerators per centre. Group axes are '
         'centre, group, pair_fields. Frozen support is audited before dropping membership.')


if __name__ == '__main__':
    torch.set_num_threads(3)
    main(*map(Path, sys.argv[1:]))
