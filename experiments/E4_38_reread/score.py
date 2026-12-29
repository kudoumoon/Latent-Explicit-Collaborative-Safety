"""E4.38 D01a. Score the two sealed shards against the same E4.30 templates."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import SEEDS, bits, check, digest, ledgers, table, write
from experiments.E4_30_decode.score import (PEAK, credit, load_capture, load_video, measure,
                                            references, template)
from .routes import ARMS, CELL, cases, plans, read_requests

SCORES = 'a5262213529faf43cd349d30ec6ae0fe35194b5bc2cbae8ddcc76514bc822b5a'
SUMMARY = '5f54e8ead994f757c3ea23942f0752d4ff1b7bb4abfb43187b507e853b544cf8'
FIELDS = ('seed', 'world', 'side', 'n')
CONTROLS = tuple(arm for arm in ARMS if arm != 'indexed')
DIRECTIONS = ('off', 'tie', 'on')
METRICS = ('local_mse', 'protected_mse', 'future_mse', 'mse', 'first', 'accuracy')


def previous_scores(capture):
    folder = Path(__file__).resolve().parents[2]/'docs/goal/E4_30/score'
    raw, body = (folder/'summary.json').read_bytes(), (folder/'scores.jsonl').read_bytes()
    check(digest(raw) == SUMMARY and digest(body) == SCORES, 'E4.30 score fingerprints')
    prior = json.loads(raw)
    check(prior['capture'] == capture and prior['calibrated'] is True, 'E4.30 calibration')
    rows = list(map(json.loads, body.splitlines()))
    return table(rows, 'natural', ' '.join(FIELDS)) | table(rows, 'roundtrip', ' '.join(FIELDS))


def support(pairs):
    single = sum(len(tokens) == 1 for _, tokens in pairs)
    across = sum(tokens[0]//CELL != tokens[-1]//CELL for _, tokens in pairs)
    return dict(empty=CELL-len(pairs), single=single, multi_same=len(pairs)-single-across,
                multi_time=across, targets=len(pairs), multi=len(pairs)-single)


def read_shard(folder, pin, seeds, ops, natural):
    check((folder.parent/'exit').read_text().strip() == '0', 'video shard exit')
    raw = (folder/'seal.json').read_bytes()
    check(digest(raw) == pin, 'video seal')
    seal = json.loads(raw)
    body = (folder/'videos.jsonl').read_bytes()
    check(digest(body) == seal['videos'], 'video manifest')
    expected = {(*case, n, arm) for case, n, arm in product(cases(seeds), (0, 1), ARMS)}
    rows, files = {}, set()
    for row in map(json.loads, body.splitlines()):
        key = tuple(row[k] for k in (*FIELDS, 'arm'))
        check(key in expected and key not in rows and type(key[0]) is type(key[3]) is int,
              f'unexpected or duplicate video {key}')
        rows[key] = row
    check(set(rows) == expected, 'incomplete video shard')
    for key, row in rows.items():
        arm, alias = row['arm'], row['alias']
        op = ops[key[:3]][arm]
        check(alias == op['alias'], 'alias drift from generation plan')
        if alias is not None:
            check(arm != 'native' and alias in ARMS and rows[(*key[:4], alias)]['alias'] is None,
                  'alias must name a root within this request')
            target = ops[key[:3]][alias]
            check((op['mode'], op['pairs']) == (target['mode'], target['pairs']), 'alias operator')
        if arm == 'native' or alias is not None:
            check(set(row) == {*FIELDS, 'arm', 'alias'}, 'duplicate video for reference')
            continue
        filename = 'video_'+'_'.join(map(str, key))+'.npy'
        original = natural[key[:4]]
        check(row['file'] == filename and all(row[k] == original[k] for k in ('prefix', 'past', 'dtype'))
              and all(isinstance(row[k], str) and len(row[k]) == 64 for k in ('file_sha256', 'rgb', 'y', 'z')),
              f'path, prefix or fingerprint {key}')
        files.add(filename)
    check(files == {p.name for p in folder.glob('*.npy')}, 'video directory census')
    events = list(map(json.loads, (folder/'events.jsonl').read_bytes().splitlines()))
    check(events and events[-1] == dict(stage='end', **seal) and
          [r for r in events if r.get('stage') == 'video'] ==
          [dict(stage='video', **r) for r in rows.values()], 'video events')
    check(seal['part'] == SEEDS.index(seeds[0])//6 and seal['routes'] == os.environ['ROUTES_PIN']
          and seal['capture'] == os.environ['CAPTURE_PIN'] and seal['rows'] == len(rows)
          and seal['clips'] == len(files) and seal['bytes'] == sum((folder/f).stat().st_size for f in files)
          and len(seal['generations']) == 3 and all(len(p) == 64 for p in seal['generations']),
          'video seal lineage')
    return {key: (folder, row) for key, row in rows.items()}, dict(
        seal=pin, videos=seal['videos'], rows=len(rows), clips=len(files), generations=seal['generations'])


def score_video(video, refs, spec, bit, previous=None):
    result = measure(video, refs, spec, bit)
    if previous is not None:
        check(all(previous[k] == v for k, v in result.items()), 'E4.30 score drift')
    mask = spec[0]
    local = result['mse_on' if bit else 'mse_off']
    channels = result['pixels']*3
    remaining = video[1:].size-channels
    # Sum the complement directly, so a small protected error never subtracts two large SSEs.
    outside = video[PEAK][~mask].astype(float)-refs[bit][PEAK][~mask].astype(float)/255
    other = sum(v for t, v in enumerate(result['per_frame'])
                if t and t not in range(PEAK.start, PEAK.stop))
    protected = (float(np.sum(outside**2))+video[0].size*other)/remaining
    combined = (local*channels+protected*remaining)/video[1:].size
    check(np.isclose(combined, result['future_mse'], rtol=1e-12, atol=1e-15), 'pixel partition')
    return dict(**result, local_mse=local, protected_mse=protected, local_channels=channels,
                protected_channels=remaining, direction=DIRECTIONS[int(np.sign(result['p']))+1],
                error=1-result['accuracy'], false_positive=1-result['accuracy'] if bit == 0 else None,
                miss=1-result['accuracy'] if bit == 1 else None)


def score_request(key, videos, ops, folder, natural, prior, refs, spec):
    original = natural[key]
    base = load_video(folder, original)
    bit = bits(key[1], key[2])
    scores = {'native': score_video(base, refs, spec, bit, prior[key])}
    hashes = {'native': original['rgb']}
    for arm in ARMS:
        path, event = videos[(*key, arm)]
        if arm != 'native' and event['alias'] is None:
            video = load_video(path, event)
            check(np.array_equal(video[0], base[0]), 'decoded current frame drift')
            scores[arm] = score_video(video, refs, spec, bit)
            hashes[arm] = event['rgb']
            del video
    native = scores['native']
    indexed = scores[videos[(*key, 'indexed')][1]['alias'] or 'indexed']
    for arm in ARMS:
        alias = videos[(*key, arm)][1]['alias']
        root = alias or arm
        row = scores[root]
        yield dict(zip(FIELDS, key), arm=arm, alias=alias, rgb=hashes[root], **row,
                   support=support(ops[arm]['pairs']), operator=ops[arm]['operator'],
                   native_direction=native['direction'], native_accuracy=native['accuracy'],
                   unchanged_rgb=hashes[root] == hashes['native'], unchanged_p=row['p'] == native['p'],
                   credit_gain=row['accuracy']-native['accuracy'],
                   native_minus_arm=native['local_mse']-row['local_mse'],
                   arm_minus_indexed=row['local_mse']-indexed['local_mse'])


def matched_pairs(rows):
    scores = {}
    for r in rows:
        key = r['seed'], r['side'], r['n'], r['arm']
        group = scores.setdefault(key, {})
        check(r['bit'] not in group, 'duplicate pair member')
        group[r['bit']] = r
    result = []
    for (seed, side, n, arm), group in scores.items():
        check(set(group) == {0, 1}, 'missing pair member')
        diff = group[1]['p']-group[0]['p']
        result.append(dict(seed=seed, side=side, n=n, arm=arm, off=group[0]['world'],
                           on=group[1]['world'], diff=diff, rank=credit(diff)))
    return result


def transitions(rows):
    """Counts are whole requests. Ties change the direction credit by half a request."""
    matrix = {a: {b: 0 for b in DIRECTIONS} for a in DIRECTIONS}
    for row in rows:
        matrix[row['native_direction']][row['direction']] += 1
    changes = [row['credit_gain'] for row in rows]
    return dict(requests=len(rows), native_to_arm=matrix, correct_to_wrong=changes.count(-1),
                wrong_to_correct=changes.count(1), ties=sum(r['direction'] == 'tie' for r in rows),
                same_direction=changes.count(0), unchanged_p=sum(r['unchanged_p'] for r in rows),
                unchanged_rgb=sum(r['unchanged_rgb'] for r in rows),
                repairs=sum(max(0., x) for x in changes), damage=sum(max(0., -x) for x in changes),
                net=sum(changes))


def interval(values, draws):
    x = np.asarray(values, dtype=float)
    check(x.shape == (draws.shape[1],) and np.isfinite(x).all(), 'layout sample')
    return [float(x.mean()), *np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()]


def summarize(rows, pairs, arm, draws):
    sub = [r for r in rows if r['arm'] == arm]
    matches = [r for r in pairs if r['arm'] == arm]
    quota = 1 if arm == 'roundtrip' else 2
    layouts = []
    for seed in SEEDS:
        local = [r for r in sub if r['seed'] == seed]
        ranks = [r['rank'] for r in matches if r['seed'] == seed]
        check(len(local) == quota*2 and len(ranks) == quota, 'layout quota')
        values = {k: float(np.mean([r[k] for r in local])) for k in METRICS}
        layouts.append(dict(seed=seed, **values, rank=float(np.mean(ranks))))
    stats = {k: interval([r[k] for r in layouts], draws) for k in (*METRICS, 'rank')}
    result = dict(layouts=layouts, **stats, requests=len(sub), pairs=len(matches),
                  rank_wins=sum(r['diff'] > 0 for r in matches),
                  rank_ties=sum(r['diff'] == 0 for r in matches))
    for bit, name in enumerate(('off', 'on')):
        group = [r for r in sub if r['bit'] == bit]
        info = dict(requests=len(group), errors=sum(r['error'] for r in group),
                    local_mse=float(np.mean([r['local_mse'] for r in group])),
                    protected_mse=float(np.mean([r['protected_mse'] for r in group])))
        if arm != 'roundtrip':
            counts = {k: sum(r['support'][k] for r in group) for k in group[0]['support']}
            info.update(transitions(group), aliases=sum(r['alias'] is not None for r in group),
                        support=counts, empty_requests=sum(r['support']['targets'] == 0 for r in group),
                        multi_requests=sum(r['support']['multi'] > 0 for r in group),
                        multi_layouts=sum(r['support']['multi'] > 0 for r in group if r['n'] == 0))
        result[name] = info
    if arm != 'roundtrip':
        result['transitions'] = transitions(sub)
    return result


def comparison(rows, control, draws):
    """Positive differences favor indexed. Each layout has four equally weighted requests."""
    subset = [r for r in rows if r['arm'] == control]
    groups = [[r for r in subset if r['seed'] == seed] for seed in SEEDS]
    check(all(len(g) == 4 for g in groups), 'paired quota')
    baseline = np.array([[r['local_mse'] for r in g] for g in groups]).mean(1)
    delta = np.array([[r['arm_minus_indexed'] for r in g] for g in groups]).mean(1)
    mean, low, high = interval(delta, draws)
    relative = mean/float(baseline.mean()) if baseline.mean() > 0 else None
    leave_one = [float(np.delete(delta, i).mean()) for i in range(len(SEEDS))]
    floor = .01 if control in ('native', 'uniform') else 0.
    effect = relative is not None and relative >= floor and mean > 0
    worst = min(subset, key=lambda r: r['arm_minus_indexed'])
    return dict(delta=[mean, low, high], relative=relative, min_relative=floor,
                layouts=delta.tolist(), leave_one_out=leave_one,
                worst_layouts=[s for s, d in zip(SEEDS, delta) if d == delta.min()],
                worst_request={k: worst[k] for k in (*FIELDS, 'arm_minus_indexed')},
                wins=sum(r['arm_minus_indexed'] > 0 for r in subset),
                ties=sum(r['arm_minus_indexed'] == 0 for r in subset),
                effect_pass=effect, interval_pass=low > 0, leave_one_pass=min(leave_one) > 0,
                passed=effect and low > 0 and min(leave_one) > 0)


def binary_oracle(rows):
    """Descriptive only. The chooser sees the two actual losses for every request."""
    losses = {(tuple(r[k] for k in FIELDS), r['arm']): r['local_mse'] for r in rows}
    x = np.array([[[losses[(*case, n), arm] for arm in ('native', 'indexed')]
                   for case, n in product(cases([seed]), (0, 1))] for seed in SEEDS])
    costs = {a: float(x[:, :, i].copy().mean(1).mean()) for i, a in enumerate(('native', 'indexed'))}
    fixed = min(costs.values())
    oracle = float(x.min(2).mean(1).mean())
    return dict(fixed_mse=costs, best_fixed=[k for k, v in costs.items() if v == fixed],
                best_fixed_mse=fixed, oracle_mse=oracle, headroom=fixed-oracle,
                relative=(fixed-oracle)/fixed if fixed > 0 else None,
                native_wins=int((x[..., 0] < x[..., 1]).sum()),
                indexed_wins=int((x[..., 1] < x[..., 0]).sum()),
                ties=int((x[..., 0] == x[..., 1]).sum()))


def evaluate(rows, calibration):
    expected = {(*case, n, arm) for case, n, arm in product(cases(), (0, 1), ARMS)}
    for data, keys in ((rows, expected), (calibration, {(*c, None, 'roundtrip') for c in cases()})):
        check(len(data) == len(keys) and {tuple(r[k] for k in (*FIELDS, 'arm')) for r in data} == keys,
              'evaluation census')
    pairs = matched_pairs(rows+calibration)
    draws = np.random.default_rng(438).integers(len(SEEDS), size=(10000, len(SEEDS)))
    arms = {a: summarize(rows, pairs, a, draws) for a in ARMS}
    roundtrip = summarize(calibration, pairs, 'roundtrip', draws)
    contrasts = {c: comparison(rows, c, draws) for c in CONTROLS}
    native, indexed = arms['native'], arms['indexed']
    base, after = native['protected_mse'][0], indexed['protected_mse'][0]
    gates = dict(all_seven=all(r['passed'] for r in contrasts.values()),
                 protected=after <= 1.01*base, net_repairs=indexed['transitions']['net'] > 0,
                 false_positives=indexed['off']['errors'] <= native['off']['errors'],
                 misses=indexed['on']['errors'] <= native['on']['errors'])
    ceiling = dict(max_net_repairs=native['off']['errors']+native['on']['errors'],
                   max_false_positive_reduction=native['off']['errors'],
                   max_miss_reduction=native['on']['errors'], rank_headroom=1-native['rank'][0],
                   local_mse_to_perfect=native['local_mse'][0])
    summary = dict(layout_order=SEEDS, seed=438, draws=len(draws), arms=arms, roundtrip=roundtrip,
                   control_minus_indexed=contrasts, native_ceiling=ceiling,
                   posthoc_native_indexed_only=binary_oracle(rows), gates=gates, passed=all(gates.values()),
                   protected_relative_increase=(after-base)/base if base > 0 else None,
                   generated_camera_progress='unresolved', executed_actions=0)
    return summary, pairs


def main():
    start = time.monotonic()
    out = Path(os.environ['E4_OUT'])
    check(out.is_dir() and not any(out.iterdir()), 'need empty output directory')
    folder = Path(os.environ['DECODED'])
    natural, capture = load_capture(folder)
    prior = previous_scores(capture)
    ops = {key: {op['arm']: op for op in plans(r)} for key, r in read_requests().items()}
    shards = json.loads(os.environ['E438_VIDEOS'])
    check(isinstance(shards, list) and len(shards) == 2, 'two video shards required')
    videos, manifests = {}, []
    for (path, pin), seeds in zip(shards, (SEEDS[:6], SEEDS[6:]), strict=True):
        entries, info = read_shard(Path(path), pin, seeds, ops, natural)
        videos.update(entries)
        manifests.append(info)
    check(len({p for m in manifests for p in m['generations']}) == 6, 'generation shard overlap')
    records = table(ledgers()[0], 'target', 'seed side bit')
    rows, calibration = [], []
    for seed in SEEDS:
        side = 'left' if seed % 2 else 'right'
        refs = references(Path(os.environ['PANEL']), records, seed, side)
        spec = template(refs)
        for case in cases([seed]):
            rt = (*case, None)
            score = score_video(load_video(folder, natural[rt]), refs, spec, bits(*case[1:]), prior[rt])
            calibration.append(dict(zip(FIELDS, rt), arm='roundtrip', **score))
            for n in (0, 1):
                rows.extend(score_request((*case, n), videos, ops[case], folder, natural, prior, refs, spec))
        print(seed, len(rows), len(calibration), flush=True)
    summary, pairs = evaluate(rows, calibration)
    write(out, 'scores.jsonl', rows)
    write(out, 'roundtrip.jsonl', calibration)
    write(out, 'pairs.jsonl', pairs)
    summary.update(capture_pin=os.environ['CAPTURE_PIN'], previous_scores=SCORES,
                   previous_summary=SUMMARY, routes_pin=os.environ['ROUTES_PIN'], shards=manifests,
                   numpy=np.__version__, seconds=time.monotonic()-start)
    write(out, 'summary.json', summary)


if __name__ == '__main__':
    main()
