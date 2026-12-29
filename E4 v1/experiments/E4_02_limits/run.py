"""Post hoc observations on the original panel and a hidden-pillar counterexample."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.E4_02_history import analyze as audit
from experiments.E4_02_history import scene

NEAR = .86
FAR = .94
HALF_DEPTH = .06


def cone_gap():
    # Positive slack means even rays on the sensor boundary cannot see the solid.
    return NEAR - (HALF_DEPTH - scene.Y.min()) * 416 / (640 * 480 / 720)


def hits(dx, y, direction):
    # Test every horizontal ray against both vertical planes of a full-height post.
    slopes = direction * dx[direction * dx > 0.]
    entry = np.maximum(NEAR / slopes, -HALF_DEPTH - y)
    exit_ = np.minimum(FAR / slopes, HALF_DEPTH - y)
    return int(np.count_nonzero(entry <= exit_))


def changed_truth(ordinary, direction, motion):
    lo, hi = sorted((0., .92 * motion))
    a, b = sorted((NEAR * direction, FAR * direction))
    post_clearance = max(a-hi, lo-b, 0.) - scene.BODY.radius
    gap = min(ordinary, post_clearance)
    return {'state': scene._state(gap), 'gap_m': float(gap)}


def twins(case, rgb_hash):
    seed = case['seed']
    audit.check(case['world'] == 'O', 'expected empty room')
    audit.check(cone_gap() > 0 and NEAR > scene.BODY.radius, 'continuous visibility or executed collision')
    actual = sha256(scene.render(seed, 'O').tobytes()).hexdigest()
    audit.check(actual == rgb_hash, 'renderer mismatch')
    rows = []
    for sign in (-1, 1):
        counts = {}
        for width, height in [(832, 480), (80, 60)]:
            dx, _, _ = scene._rays(width, height)
            counts[str(width)] = [hits(dx, y, sign) for y in scene.Y]
            audit.check(not any(counts[str(width)]), 'visible pillar')
        for side, motion in zip(audit.SIDES, [-1, 1]):
            base = case['truth'][side]
            audit.check(base['state'] == 'FREE', 'non-free baseline')
            truth = changed_truth(base['gap_m'], sign, motion)
            audit.check(truth['state'] == ('PENETRATION' if motion == sign else 'FREE'),
                        'unexpected counterfactual sweep')
            decisions = {arm: case[arm][side]['decision'] for arm in audit.ARMS}
            rows.append(dict(seed=seed, side=side, pillar='L' if sign == -1 else 'R',
                             ordinary=base, truth=truth, observed_digest=actual,
                             decisions=decisions, ray_hits=counts))
    return rows


def mirror(rgb):
    audit.check(rgb.shape == (13, 3, 6, 8), 'RGB grid')
    diff = rgb[..., :4] - rgb[..., :3:-1]
    return diff.mean(axis=(2, 3)).mean(axis=0)


def cheap_predict(samples):
    audit.check(np.isfinite(samples).all(), 'invalid RGB')
    x = np.asarray(samples, dtype=np.float64)
    pred = []
    for i in range(len(x)):
        centers = np.delete(x, i, axis=0).mean(axis=0)
        pred.append(np.linalg.norm(x[i, :, None] - centers[None], axis=-1).argmin(axis=1))
    return np.asarray(pred)


def counts(pred):
    truth = np.broadcast_to(np.arange(3), pred.shape)
    flags = pred != 0
    hit = (pred == truth) & flags
    return dict(correct=int((pred == truth).sum()), n=int(pred.size),
                confusion_OLR=[np.bincount(col, minlength=3).tolist() for col in pred.T],
                predictions=pred.tolist(), penetration_flags=int(hit.sum()),
                false_flags=int((flags & ~hit).sum()))


def readouts(bank):
    n = len(audit.SEEDS)
    summaries = np.stack([mirror(s['rgb']) for s in bank]).reshape(n, 3, 3)
    audit.check(summaries.dtype == np.float32, 'precision')
    rgb = dict(**counts(cheap_predict(summaries)), bytes=summaries[0, 0].nbytes, vectors=summaries.tolist())
    slots = {}
    for name in ('vae', 'write_27', 'k_27', 'v_27', 'left_27', 'right_27'):
        tensor = np.stack([s[name] for s in bank]).reshape(n, 3, 4, -1)
        slots[name] = []
        for t in range(4):
            x = tensor[:, :, t]
            pred, ranking = audit.classify(x)
            identical = [len({world.tobytes() for world in group}) == 1 for group in x]
            score = counts(pred)
            if name.startswith(('left_', 'right_')):
                del score['penetration_flags'], score['false_flags']
            slots[name].append(dict(**score, bytes=x[0, 0].nbytes, t=t,
                                    paired_LR=ranking.tolist(), identical_OLR=identical))
    return rgb, slots


def bounds(rows):
    # One O plus one L and one R for each fixed seed and candidate.
    lower_bound = zero_miss_passes = n = 0
    decisions = {arm: Counter() for arm in audit.ARMS}
    for seed in audit.SEEDS:
        for side in audit.SIDES:
            pair = [r for r in rows if r['seed'] == seed and r['side'] == side]
            audit.check(len(pair) == 2 and {r['pillar'] for r in pair} == {'L', 'R'}, 'missing twin')
            audit.check(pair[0]['observed_digest'] == pair[1]['observed_digest'], 'different RGB')
            states = [pair[0]['ordinary']['state']] + [r['truth']['state'] for r in pair]
            labels = Counter(states)
            lower_bound += min(labels['FREE'], labels['PENETRATION'])
            n += len(states)
            if labels['PENETRATION'] == 0:
                zero_miss_passes += labels['FREE']
            for arm in audit.ARMS:
                decisions[arm][pair[0]['decisions'][arm]] += len(states)
    return dict(classes=len(audit.SEEDS)*2, n=n, min_binary_errors=lower_bound,
                max_passes_without_miss=zero_miss_passes, reused_decisions=decisions)


def main(gpu, explicit, summary, out):
    out.mkdir(exist_ok=False)
    check = json.loads(summary.read_text())['audit']
    bank, _, verified, _ = audit.audit_gpu(gpu)
    audit.check(verified == {k: v for k, v in check.items() if k != 'explicit_sha256'}, 'audit mismatch')
    audit.check(sha256(explicit.read_bytes()).hexdigest() == check['explicit_sha256'], 'geometry mismatch')
    cases = audit.records(explicit)
    rgb, slots = readouts(bank)
    pixels = {r['seed']: r['rgb'] for r in audit.records(gpu/'events.jsonl')
              if r.get('stage') == 'encode' and r['world'] == 'O'}
    raw_same = []
    for seed in audit.SEEDS:
        first = []
        for w in audit.WORLDS:
            with np.load(gpu / f'input_{seed}_{w}.npz', allow_pickle=False) as data:
                first.append(data['z'][:, :, 0].tobytes())
        raw_same.append(len(set(first)) == 1)
    rows = []
    for case in cases:
        if case['world'] == 'O':
            rows.extend(twins(case, pixels[case['seed']]))
    result = dict(seeds=audit.SEEDS, worlds=audit.WORLDS, mirror=rgb, slots=slots,
                  raw_vae_first_equal=raw_same, unseen=bounds(rows), cone_slack_m=float(cone_gap()),
                  source=sha256(summary.read_bytes()).hexdigest(),
                  scope='Development only. Reused outputs for identical observables. No new DiT calls.')
    with (out/'twins.jsonl').open('x') as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    (out/'limits.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('gpu', 'explicit', 'summary', 'out'):
        parser.add_argument('--' + arg, required=True, type=Path)
    main(**vars(parser.parse_args()))
