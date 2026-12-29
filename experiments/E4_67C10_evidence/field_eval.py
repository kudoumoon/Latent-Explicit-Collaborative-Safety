"""Score sealed C10-E addresses against C10-D. No fitting or inference here."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.metrics import ANGLE, LENGTH, PAIRS
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.prepare import save, sha
from experiments.E4_67C9_motion.score import dispatch
from wms.safemove import require
from wms.smb import Development

from .corridor import PREP, TICKS, ROWS, COLS
from .separability import records, read

N = len(TICKS)*ROWS*COLS
LIVE = LENGTH > 0
THRESHOLD = .9


def sealed(pred, parts):
    pins = [sha(p/'done.json') for p in parts]
    meta = json.loads((pred/'done.json').read_bytes())
    names = meta['names']
    require(len(parts) == 3 and int((pred/'exit').read_text()) == 0
            and meta['parts'] == pins and sha(pred/'predictions.npz') == meta['predictions']
            and isinstance(names, list) and names and len(names) == len(set(names)),
            'prediction provenance')
    with np.load(pred/'predictions.npz', allow_pickle=False) as f:
        require(sorted(f.files) == sorted(names), 'method set')
        values = {k: f[k] for k in names}
    for q in values.values():
        require(q.dtype == np.float64 and q.shape == (90, 34, 3) and np.isfinite(q).all(),
                'prediction format')
        addr, score, mass = q.transpose(2, 0, 1)
        require(np.equal(addr, np.floor(addr)).all() and (addr >= 0).all() and (addr < N).all()
                and ((score >= 0) & (score <= 1)).all() and (mass >= 0).all(), 'prediction values')
    return values, pins


def evidence(index, ix):
    """Map both banks to the same action order. Check angles, lengths and common rays."""
    out = np.empty((*ix.shape, N), dtype=np.uint8)
    angle = np.deg2rad(ANGLE)
    template = np.stack((np.sin(angle), np.zeros(34), np.cos(angle)), axis=-1)*LENGTH[:, None]/4
    for g, group in enumerate(ix):
        for arm, ids in enumerate(group):
            require(np.all(ids//34 == ids[0]//34), 'mixed histories')
            key = f'{ids[0]//34+231:03d}'
            x = read(index[key], key, 'blind')
            a = x['actions_m'][ids % 34]
            require(np.allclose(a, a[0, 2]*template, atol=1e-9, rtol=1e-9)
                    and np.array_equal(x['ticks'], TICKS), 'action order or timestamps')
            if arm == 0:
                first = x
            else:
                require(all(np.array_equal(first[k], x[k]) for k in first), 'unregistered triad')
            raw = read(index[key], key, 'targets')['count']
            require(raw.shape == (34, len(TICKS), ROWS, COLS) and raw.dtype == np.uint8
                    and raw.max() <= 144, 'support shape')
            out[g, arm] = raw.reshape(34, N)[ids % 34]
    require(not out[:, :, ~LIVE].any(), 'STOP evidence')
    return out


def risk_strata(parent, y, gate):
    """B's two frozen alert masks only stratify address scores."""
    with open('docs/goal/E4_67C10/B/runs.csv') as f:
        row, = [v for v in csv.DictReader(f) if v['task'] == 'cx27riskscore']
    p = parent/row['run']
    require(sha(p/'done.json') == row['evidence_sha256']
            and sha(p/'cases.npz') == json.loads((p/'done.json').read_bytes())['cases'],
            'C10-B identity')
    with np.load(p/'cases.npz', allow_pickle=False) as f:
        require(np.array_equal(y, f['y']) and np.array_equal(gate, f['gate']), 'B alignment')
        h, geo = f['H_paired'] >= 0, f['physical_paired'] >= 0
    masks = {k+'_'+s: LIVE & gate & selection & (y == v)
             for k, selection in [('H_only', h & ~geo), ('physical_only', geo & ~h)]
             for v, s in enumerate(('free', 'block'))}
    require([int(t.sum()) for t in masks.values()] == [68, 19, 68, 22], 'risk strata')
    return masks, row['evidence_sha256']


def pairs(support, counts):
    """Pairs of flattened query indices. A common block need not share a pixel."""
    cells = np.arange(support.size).reshape(support.shape)
    a, b = np.nonzero(np.triu(LIVE & (LENGTH[:, None] == LENGTH), 1))
    i, j = PAIRS.T
    banks = {'action': (cells[:, :, a], cells[:, :, b]),
             'history': (cells[:, i][:, :, LIVE], cells[:, j][:, :, LIVE])}
    flat = np.packbits(counts.reshape(support.size, -1) > 0, axis=1)
    for k, (left, right) in banks.items():
        u, v = left.ravel(), right.ravel()
        both = support.ravel()[u] & support.ravel()[v]
        shared = (flat[u] & flat[v]).any(1)
        yield k, (u, v, both, both & ~shared)


def fraction(n, d):
    return float(n/d) if d else None


def scene_rates(scenes, active, value):
    """Pooled within a scene, then equal weight to scenes with a denominator."""
    return [float(value[active & (scenes == s)].mean())
            for s in np.unique(scenes[active])]


def pair_stats(pair, addr, points, hit, scenes):
    u, v, both, separate = pair
    scene = scenes[u]
    require(np.array_equal(scene, scenes[v]), 'cross-scene swap')
    cross_u, cross_v = points[u, addr[v]] > 0, points[v, addr[u]] > 0
    joint, swapped = hit[u] & hit[v], cross_u & cross_v
    delta = (hit[u].astype(int)+hit[v]-cross_u-cross_v)/2
    def measures(mask):
        rates = scene_rates(scene, mask, joint)
        return dict(pairs=int(mask.sum()), scenes=len(rates), joint=int(joint[mask].sum()),
                    different=int((addr[u] != addr[v])[mask].sum()),
                    cross_joint=int(swapped[mask].sum()),
                    own_hits=int(hit[u[mask]].sum()+hit[v[mask]].sum()),
                    cross_hits=int(cross_u[mask].sum()+cross_v[mask].sum()),
                    scene_joint=float(np.mean(rates)) if rates else None,
                    scene_gap=float(np.mean(scene_rates(scene, mask, delta))) if rates else None)
    return dict(both=measures(both), separate=measures(separate))


def unique_blocks(addr, mask):
    """One charge per history and distinct time/row/column, independent of action."""
    a, m = addr.reshape(-1, 34), mask.reshape(-1, 34)
    return sum(len(np.unique(row[sel])) for row, sel in zip(a, m, strict=True))


def tally(mask, available, hit, high):
    success, support = int(hit[mask].sum()), int(available[mask].sum())
    proposal = mask & high
    issued, correct = int(proposal.sum()), int(hit[proposal].sum())
    return dict(n=int(mask.sum()), support=support, hits=success,
                recall=fraction(success, support), high=issued, high_hits=correct,
                high_on_empty=int((proposal & ~available).sum()),
                high_wrong_block=int((proposal & available & ~hit).sum()),
                precision=fraction(correct, issued), high_recall=fraction(correct, support))

def evaluate(q, counts, comparisons, strata, scene):
    points = counts.reshape(-1, N)
    addr = q[..., 0].ravel().astype(int)
    score = q[..., 1].ravel()
    high = score >= THRESHOLD
    live = np.broadcast_to(LIVE, q.shape[:-1]).ravel()
    available = points.any(1)
    chosen = points[np.arange(len(addr)), addr]
    hit = chosen > 0
    scenes = np.broadcast_to(scene[:, None, None], q.shape[:-1]).ravel()
    # Replace the complete nomination row by each of the two derangements.
    swaps = np.stack([np.roll(addr.reshape(q.shape[:-1]), n, axis=1).ravel() for n in (1, 2)])
    crossed = points[np.arange(len(addr)), swaps] > 0
    delta = hit.astype(float)-crossed.mean(0)
    active = live & available
    rr, gaps = [scene_rates(scenes, active, e) for e in (hit, delta)]
    all_live = tally(live, available, hit, high)
    all_live.update(opened=unique_blocks(addr, live),
                    high_opened=unique_blocks(addr, live & high),
                    swapped_hits=[int(v[live].sum()) for v in crossed],
                    scene_recall=float(np.mean(rr)) if rr else None,
                    scene_history_gap=float(np.mean(gaps)) if gaps else None,
                    scene_n=len(rr),
                    top_brier=float(np.mean((score[live]-hit[live])**2)))
    summary = dict(all=all_live,
                   strata={k: tally(mask.ravel(), available, hit, high)
                           for k, mask in strata.items()},
                   by_scene=[[int(x.sum()) for x in
                              (mask, mask & available, mask & hit, mask & high, mask & high & hit,
                               mask & crossed[0], mask & crossed[1])]
                             for s in np.unique(scenes) for mask in [live & (scenes == s)]])
    for k, comparison in comparisons.items():
        summary[k] = pair_stats(comparison, addr, points, hit, scenes)
    return summary, np.stack((chosen, crossed[0], crossed[1]), -1).reshape(q.shape)


def main(out, root, prep, pred, *parts):
    values, pins = sealed(pred, parts)
    info = verify_input(prep)
    require(sha(prep/'done.json') == PREP, 'C9 intake')
    ix, y, gate, scenes = dispatch(Development(root, split='dev'), prep)
    strata, risk = risk_strata(parts[0].parent, y, gate)
    counts = evidence(records(parts), ix)
    support = counts.any(-1)
    comparisons = dict(pairs(support, counts))
    scene = np.unique(scenes, return_inverse=True)[1]
    cases = dict(ix=ix, scene=scene, y=y, gate=gate, support=support, **strata)
    for name, vectors in comparisons.items():
        cases['pairs_'+name] = np.stack(vectors)
    report = dict(commands=2970, stops=90, threshold=THRESHOLD, scenes=22, groups=30,
                  columns=['commands', 'support', 'hits', 'high', 'high_hits', 'swap1', 'swap2'],
                  methods={})
    for name, pred_rows in values.items():
        q = pred_rows.reshape(-1, 3)[ix]
        result, checked = evaluate(q, counts, comparisons, strata, scene)
        report['methods'][name] = result
        cases['proposals_'+name], cases['replay_'+name] = q, checked
        print(name, result['all']['hits'], result['all']['support'], flush=True)
    with (out/'cases.npz').open('xb') as f:
        np.savez_compressed(f, **cases)
    save(out/'summary.json', report)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                              pred=sha(pred/'done.json'), source=info, parts=pins, risk=risk))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
