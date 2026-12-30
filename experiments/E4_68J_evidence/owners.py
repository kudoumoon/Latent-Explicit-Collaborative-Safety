"""Offline F3 train-only whole-path fixed and active gap intervals, in metres.

python -m experiments.E4_68J_evidence.owners OUT ROOT TARGET
Keep owners.npz private. A null fixed upper bound means right censoring.
These are component minima, independent of which object was touched first.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import digest
from experiments.E4_68F_relations.targets import (
    MANIFEST, Pack, TOL, dispatch_keys, indexed, physical, require, write,
)


ORDER = '8ed2ffef422b99c2bc444781fa64a89512279e07f64c64bed3dc87149d6f23bf'
TARGET = '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333'


def interval(bounds, owner):
    lo, hi = bounds
    require(lo is not None and np.isfinite(lo), 'nonfinite lower gap')
    if hi is None:
        require(owner == 'fixed', 'only fixed upper may be censored')
        hi = np.inf
    else:
        require(np.isfinite(hi) and lo <= hi, 'invalid upper gap')
    return lo, hi


def states(bounds):
    lo, hi = np.moveaxis(bounds, -1, 0)
    return np.select([hi < -TOL, lo > TOL, (lo >= -TOL) & (hi <= TOL)],
                     ['BLOCK', 'FREE', 'CONTACT'], default='REVIEW')


def group(pack, index):
    base = f'Sample_{index:06d}/'
    lineage = pack.read(base+'metadata/lineage.json')['histories']
    requests = indexed(pack.read(base+'actions/request.json')['requests'], 'history_key')
    truth = indexed(pack.read(base+'scoring/physical_truth.json')['rows'], 'candidate_key')
    histories = [item['history_key'] for item in lineage]
    parents = {item['parent_key'] for item in lineage}
    require(len(lineage) == len(requests) == 3 and set(histories) == set(requests)
            and len(parents) == 1, 'parent or history join')
    keys = []
    for entry in lineage:
        request = requests[entry['history_key']]
        require(entry['family'] == 'F3' and entry['split'] == 'train'
                and entry['query_frame'] == 48 and entry['request_key'] == request['request_key'],
                'F3 training request')
        keys.extend(dispatch_keys(request))
    require(len(keys) == len(truth) == 102 and set(keys) == set(truth), 'candidate join')
    return parents.pop(), histories, [truth[key] for key in keys]


def extract(rows, reference):
    """Do not infer a missing component from the union or its classification."""
    merged = physical(rows)
    for key, arr in merged.items():
        require(np.array_equal(arr.reshape(-1, 34), reference[key]), 'F mismatch '+key)
    values = {owner: np.asarray([interval(r[owner+'_gap_m'], owner) for r in rows],
                                dtype=np.float64).reshape(-1, 34, 2)
              for owner in ('fixed', 'active')}
    joint = np.minimum(values['fixed'], values['active'])
    expected = np.stack((reference['gap'], reference['gap_upper']), axis=-1)
    require(np.array_equal(joint, expected), 'joint interval must be component minimum')
    labels = states(joint)
    require(np.array_equal(labels == 'BLOCK', reference['y'])
            and np.array_equal(labels == 'CONTACT', reference['contact'])
            and not (labels == 'REVIEW').any(), 'joint physical labels')

    # Different conservative slacks may enclose the same fixed minimum.
    # Check feasibility across all three histories without changing any target.
    triple = values['fixed'].reshape(-1, 3, 34, 2)
    require((triple[..., 0].max(1) <= triple[..., 1].min(1)).all(),
            'disjoint fixed intervals across histories')
    changed = (triple != triple[:, :1]).any(axis=1)
    f, a = states(values['fixed']), states(values['active'])
    report = dict(shape=list(joint.shape), fixed_censored=int(np.isposinf(triple[..., 1]).sum()),
                  fixed_triples=int(changed.shape[0]*34),
                  fixed_unequal=int(changed.any(-1).sum()),
                  fixed_lower_unequal=int(changed[..., 0].sum()),
                  fixed_upper_unequal=int(changed[..., 1].sum()),
                  joint=dict(Counter(labels.ravel().tolist())),
                  fixed=dict(Counter(f.ravel().tolist())), active=dict(Counter(a.ravel().tolist())),
                  cross=dict(Counter(x+'/'+y for x, y in zip(f.flat, a.flat, strict=True))))
    return values, report


def main(out, root, target):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'owners.npz').exists() or (out/'done.json').exists():
        raise FileExistsError('existing owners output')
    require(digest(target) == TARGET, 'F target edition')
    pack = Pack(root)
    parents, histories, rows = set(), [], []
    for index in range(1, 14):
        parent, keys, ordered = group(pack, index)
        parents.add(parent)
        histories.extend(keys)
        rows.extend(ordered)
    require(len(parents) == 13 and len(set(histories)) == 39 and
            sha256('\n'.join(histories).encode()).hexdigest() == ORDER, 'F history order')
    with np.load(target, allow_pickle=False) as ref:
        values, report = extract(rows, ref)
    require(report['shape'] == [39, 34, 2] and
            report['joint'] == dict(BLOCK=345, CONTACT=4, FREE=977), 'F3 denominators')
    path = out/'owners.npz'
    write(path, values)
    report.update(owners=digest(path), target=TARGET, pin=MANIFEST, order=ORDER,
                  fixed_null_upper='positive infinity', unit='m', tolerance_m=TOL)
    with (out/'done.json').open('x') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
