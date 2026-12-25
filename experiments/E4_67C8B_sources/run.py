"""Paired C4 source exchanges for the three sealed C8-A quartets."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C4_safety.run import standard, raw, predict, read, check
from experiments.E4_67C8B_sources.measure import (
    agrees, expected_swap, mass_path, matching, overlap, split_terms, swap_result,
)


def get_history(i, feat, geom, job, params, w):
    f, fi = feat
    g, gi = geom
    folder, ix = job
    check(gi[i]['split'] == 'dev' and gi[i]['source'] == fi[i]['source'], 'history')
    data = raw(i, f, g, fi, gi)
    x = standard(data, params)
    y = read(g, i + '.eval.npz', gi[i]['evaluation'])
    logits, scores = predict(w, x, data['d'], data['cmd'])
    old = read(folder, i + '.npz', ix['predictions'][i])
    use = np.arange(34) != 1
    agrees(logits[use], old['joint'][use])
    agrees(scores, old['joint_source'])
    check(np.array_equal(np.isfinite(scores), old['mask']), 'C4 support domain')
    return dict(x=x, d=data['d'], cmd=data['cmd'], logits=logits, scores=scores, truth=y)


def diagnose(key, row, histories, weights, out):
    (minus, a), (i, b), (plus, j), (k, l) = key['keys']
    check(i == minus != plus == k and j == a != b == l and abs(a-b) == 14, 'roles')
    pair = [histories[minus], histories[plus]]
    lo, hi = pair
    check(all(np.array_equal(lo[t], hi[t]) for t in ('d', 'cmd'))
          and np.array_equal(lo['x']['G'], hi['x']['G']), 'non-H conditions')
    actions = [a, b]
    d = lo['d'][actions]
    truth = [p['truth']['labels'][actions].tolist() for p in pair]
    check(truth == [['FREE', 'FREE'], ['BLOCK', 'FREE']], 'physical labels')
    witness = np.stack([p['truth']['count'][actions] > 0 for p in pair])
    check(witness.any(2).ravel().tolist() == row['support'] == [False, False, True, False],
          'physical sources')
    support = witness[1, 0]
    base = np.stack([p['logits'][actions] for p in pair])
    ref = row['methods']['joint']
    agrees(base.ravel(), ref['logit'])
    scores = np.stack([p['scores'][actions] for p in pair])
    u, c = mass_path(scores)
    agrees(c.sum(1), [ref['da'], ref['db']])
    agrees((c[0] - c[1]).sum(), ref['D'])
    widths = d.sum(2)
    live = widths > 0
    check(np.array_equal(live, np.isfinite(scores[0])), 'reach')
    amplitude = np.linalg.norm(hi['x']['H'] - lo['x']['H'], axis=1)
    idx, ctrl, match = matching(support, witness.any((0, 1)), d, amplitude)
    code = live[0].astype(int) + 2 * live[1]
    reach = {s: int((support & (code == n)).sum())
             for n, s in enumerate(('neither', 'a_only', 'b_only', 'both'))}

    def swap(mask):
        changed = []
        for src, donor in (pair, pair[::-1]):
            h = src['x']['H'].copy()
            h[mask] = donor['x']['H'][mask]
            logits, _ = predict(weights, dict(src['x'], H=h), src['d'], src['cmd'])
            changed.append(logits[actions])
        changed = np.stack(changed)
        agrees(changed, expected_swap(u, base, mask))
        return swap_result(base, changed)

    masks = {'support': support, 'matched': np.zeros_like(support), 'control': np.zeros_like(support)}
    masks['matched'][idx] = True
    masks['control'][ctrl] = True
    swaps = {s: swap(m) if m.any() else None for s, m in masks.items()}
    if match['missing'] == 0 and match['matched']:
        agrees(swaps['support']['logits'], swaps['matched']['logits'])
    with (out / (row['case'] + '.npz')).open('xb') as f:
        np.savez_compressed(f, contributions=c, scores=scores, d=d, support=support,
                            amplitude=amplitude, matched=idx, control=ctrl)
    return dict(case=row['case'], group=row['group'], base=base.tolist(),
                support_reach=reach, reachable=live.sum(1).tolist(),
                shared=int(live.all(0).sum()), match=match, swaps=swaps,
                decomposition=split_terms(c, live, support),
                positive_overlap=overlap(c.clip(min=0), support),
                coverage_overlap=overlap(widths, support))


def main(out):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    root, keys = archive('C8A', 'quartets', 's67c8ascore1', 'private.json')
    previous = json.loads((root / 'summary.json').read_bytes())
    check(previous['order'] == ['minus_a', 'minus_b', 'plus_a', 'plus_b'] and
          previous['threshold'] == .5 and previous['screened'] == 56, 'C8-A panel')
    feat = archive('C2', 'local', 's67c2feat1', 'index.json')
    geom = archive('C2', 'local', 's67c2geo3', 'index.json')
    job = archive('C4', 'safety', 's67c4fit1', 'index.json')
    params = read(job[0], 'fitted.npz', job[1]['model'])
    w = {k.split('__')[1]: v for k, v in params.items() if k.startswith('joint__')}
    check(set(w) == {'cmd', 'H', 'G'}, 'frozen C4 joint')
    ids = [tuple(i for i, j in k['keys']) for k in keys]
    check(len(ids) == 3 and ids[0] != ids[1] == ids[2] and len(set(sum(ids, ()))) == 4,
          'histories')
    histories = {i: get_history(i, feat, geom, job, params, w) for i in sorted(set(sum(ids, ())))}
    results = []
    for n, (key, row) in enumerate(zip(keys, previous['cases'], strict=True), 1):
        check(key['case'] == row['case'] == f'Q{n}', 'case')
        results.append(diagnose(key, row, histories, w, out))
        print(row['case'], 'closed and verified', flush=True)
    report = dict(cases=results, threshold=.5, history_order=['minus', 'plus'], actions=['a', 'b'])
    with (out / 'summary.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
