"""Offline F3 same-history active BLOCK pair diagnostics on sealed site logits.

python -m experiments.E4_68F_relations.locality OUT PUBLIC.npz TARGETS.npz NAME PRED.npz ...
An active proxy identifies a recorded first-touch association, not a material
point. Distinct supports need not require different physical interventions.
"""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from .score import GRID, SHAPE, SIZE, TAPS, check, digest, equal_alt, mean, ordering, top_four


def distance_prior(public):
    """Use the model's untrained soft geometric bias alone across the full grid."""
    import torch
    from .model import geometry
    torch.set_num_threads(1)
    inputs = [torch.as_tensor(public[k], dtype=torch.bool if k == 'valid' else torch.float32)
              for k in ('z', 'valid', 'pose', 'k', 'action')]
    return geometry(*inputs)[2].reshape(*SHAPE, len(TAPS), *GRID).numpy()


def roster(action, y, source):
    """Take all supported unordered pairs. Empty tap sets do not imply disjointness."""
    check(source.ndim == 2 and source.shape[1] == 4 and source.dtype.kind in 'iu'
          and (source >= 0).all() and (source < [*y.shape, 49, SIZE]).all()
          and y[source[:, 0], source[:, 1]].all(), 'active addresses')
    support = defaultdict(set)
    for h, d, f, p in source.tolist():
        support[h, d].add(f * SIZE + p)
    pairs = []
    for h, bank in enumerate(action):
        equal = set(map(tuple, equal_alt(bank)))
        chosen = {}
        for d in range(len(bank)):
            if (h, d) in support:
                chosen[d] = {TAPS.index(i//SIZE)*SIZE + i%SIZE for i in support[h, d]
                             if i//SIZE in TAPS}
        for a, b in combinations(chosen, 2):
            sa, sb = chosen[a], chosen[b]
            valid = bool(sa and sb)
            disjoint = valid and sa.isdisjoint(sb)
            spatial = disjoint and {i%SIZE for i in sa}.isdisjoint(i%SIZE for i in sb)
            pairs.append(dict(h=h, parent=h//3+1, a=a, b=b, valid=valid, disjoint=disjoint,
                              all49=support[h, a].isdisjoint(support[h, b]), spatial=spatial,
                              equal=(a, b) in equal, sa=sorted(sa), sb=sorted(sb)))
    return pairs


def opportunities(rows):
    def count(key):
        return sum(int(r[key]) for r in rows)
    return dict(pairs49=len(rows), disjoint49=count('all49'), available=count('valid'),
                missing=len(rows)-count('valid'), overlap=count('valid')-count('disjoint'),
                disjoint=count('disjoint'), spatial=count('spatial'),
                overlap_after_dropping_time=count('disjoint')-count('spatial'),
                equal_alt=sum(r['equal'] and r['disjoint'] for r in rows))


def contrast(x, own, other):
    """Log ratio of softmax masses. A common offset per action cancels."""
    a, b = x[own].astype(float), x[other].astype(float)
    offset = max(a.max(), b.max())
    return float(np.logaddexp.reduce(a-offset) - np.logaddexp.reduce(b-offset))


def measure(pair, scores, picks):
    h, a, b = pair['h'], pair['a'], pair['b']
    sa, sb = pair['sa'], pair['sb']
    da = contrast(scores[h, a], sa, sb)
    db = contrast(scores[h, b], sb, sa)
    size_ratio = np.log(len(sa)/len(sb))
    row = dict(parent=pair['parent'], h=h, spatial=pair['spatial'], equal=pair['equal'],
               cross=da+db, both_prefer=da > 0 and db > 0,
               both_prefer_mean=da > size_ratio and db > -size_ratio)
    for k in (1, 4):
        pa, pb = set(picks[h, a, :k]), set(picks[h, b, :k])
        aa, bb = not pa.isdisjoint(sa), not pb.isdisjoint(sb)
        ab, ba = not pa.isdisjoint(sb), not pb.isdisjoint(sa)
        row['own'+str(k)] = int(aa)+int(bb)
        row['other'+str(k)] = int(ab)+int(ba)
        row['both'+str(k)] = aa and bb
        row['exclusive'+str(k)] = aa and bb and not (ab or ba)
    return row


def summarize(rows):
    stats = ordering([r['cross'] for r in rows])
    stats['histories'] = len({r['h'] for r in rows})
    stats['parents'] = len({r['parent'] for r in rows})
    for key in ('both_prefer', 'both_prefer_mean', 'own1', 'other1', 'both1', 'exclusive1',
                'own4', 'other4', 'both4', 'exclusive4'):
        stats[key] = sum(int(r[key]) for r in rows)
    return stats


def grouped(rows):
    return dict(disjoint=summarize(rows), spatial=summarize([r for r in rows if r['spatial']]),
                equal_alt=summarize([r for r in rows if r['equal']]))


def evaluate(site, pairs):
    check(site.shape == (*SHAPE, len(TAPS), *GRID) and site.dtype.kind in 'fiu'
          and np.isfinite(site).all(), 'site logits')
    scores = site.reshape(*SHAPE, -1)
    picks = top_four(scores)  # full grid, no proxy mask
    rows = [measure(pair, scores, picks) for pair in pairs if pair['disjoint']]
    parents = {f'{i:02d}': grouped([r for r in rows if r['parent'] == i]) for i in range(1, 14)}
    macro = {}
    for key in ('disjoint', 'spatial', 'equal_alt'):
        group = [m[key] for m in parents.values() if m[key]['n']]
        macro[key] = dict(parents=len(group), margin=mean([r['margin'] for r in group]),
                          **{k: mean([r[k]/r['n'] for r in group])
                             for k in ('win', 'both_prefer', 'both4', 'exclusive4')})
    return dict(all=grouped(rows), parents=parents, macro=macro)


def main(out, public, targets, *args):
    names = args[::2]
    check(names and len(args) % 2 == 0 and len(set(names)) == len(names)
          and 'geometry' not in names, 'unique prediction name/path pairs, geometry reserved')
    out.mkdir(exist_ok=True)
    dest = out/'done.json'
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(public, allow_pickle=False) as obs:
        bank = obs['action']
        check(bank.shape == (*SHAPE, 3) and np.isfinite(bank).all()
              and np.array_equal(bank, np.repeat(bank[::3], 3, axis=0))
              and all(len(equal_alt(a)) == 16 for a in bank[::3]), 'dispatch bank')
        prior = distance_prior(obs)
    with np.load(targets, allow_pickle=False) as z:
        y = z['y']
        check(y.shape == SHAPE and y.dtype == bool and y.sum() == 345, 'F3 train')
        pairs = roster(bank, y, z['source'])
    check(len(pairs) == 164, 'active pair count')
    totals = opportunities(pairs)
    by_parent = {f'{i:02d}': opportunities([p for p in pairs if p['parent'] == i])
                 for i in range(1, 14)}
    result = dict(scope='F3 train, same-history BLOCK active first-touch proxies only. '
                        'No material identity, causal use or action permission inferred.',
                  taps=TAPS, public=digest(public), targets=digest(targets), script=digest(Path(__file__)),
                  model=digest(Path(__file__).with_name('model.py')),
                  score=digest(Path(__file__).with_name('score.py')),
                  opportunities=dict(all=totals, parents=by_parent),
                  methods=dict(geometry=evaluate(prior, pairs)))
    for name, path in zip(names, args[1::2], strict=True):
        with np.load(path, allow_pickle=False) as pred:
            method = evaluate(pred['site'], pairs)
            for key in ('displaced', 'alternate'):
                if key + '_site' in pred:
                    method.setdefault('interventions', {})[key] = evaluate(pred[key+'_site'], pairs)
        result['methods'][name] = dict(prediction=digest(Path(path)), **method)
    with dest.open('x') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
