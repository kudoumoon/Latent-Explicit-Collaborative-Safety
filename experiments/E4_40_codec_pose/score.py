"""E4.40 D01, archived without execution. No official data or results exist.

Only the sealed public index and archived E4.35 table enter scoring. There is no
access to a renderer, either kind of video or the numerical pose fitter here.
"""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, bits, check, digest
from experiments.E4_35_pose.pose import ANGLE_E, E, F

SCORES35 = '19c780e7d9cc6c0219d5821eac5b2f0b41b9b9aeb6d4df2721d42f911d72b207'
SEAL35 = '300620201cfa030b4f984be7ac3cdc01cb60b19c7ebca35df19b8cad74f99b04'
INPUTS35 = '8e8d90210e6cb837dc8dafe00ff23735ddcf7e791c8063a17386292d7d220c75'
DATA35 = Path(__file__).resolve().parents[2]/'docs/goal/E4_35/data'
FIELDS = ('seed', 'world', 'side', 'tick')
SIGNS = {'left': -1, 'right': 1}
METRIC = ('main', 'baseline', 'raw')
IMAGE = {'image': 'baseline', 'image_raw': 'raw'}
CHANNELS = (*METRIC, *IMAGE)
EXCURSION, PROGRESS_E = .46, .10
TRIPLET = (0, 8, 16)
RNG_SEED, DRAWS = 440, 10000


def keys():
    for seed in SEEDS:
        yield seed, 'O', None, None  # The unencoded origin, once per layout.
        for world, side, tick in product(WORLDS, SIDES, range(17)):
            yield seed, world, side, tick


def check_order(rows):
    for i, (key, row) in enumerate(zip(keys(), rows, strict=True)):
        check(row['index'] == i and tuple(row[f] for f in FIELDS) == key,
              f'incomplete or reordered panel at {i}')


def original_panel(positions=None):
    """Called only after sealing. The public replay uses the pinned E4.35 x values."""
    body = (DATA35/'scores.jsonl').read_bytes()
    sources = (DATA35/'inputs.jsonl').read_bytes()
    seal = (DATA35/'seal.json').read_bytes()
    check(digest(body) == SCORES35 and digest(sources) == INPUTS35
          and digest(seal) == SEAL35 and json.loads(seal)['inputs'] == INPUTS35,
          'E4.35 public archive drift')
    audits = [json.loads(line) for line in sources.splitlines()]
    rows = [json.loads(line) for line in body.splitlines()]
    check([r['seed'] for r in audits] == list(SEEDS)
          and [r['index'] for r in rows] == list(range(1224)), 'E4.35 census')
    commands = [r for r in rows if r['group'] in ('open', 'wall')]
    expected = product(SEEDS, SIDES, range(2), range(17))
    ref = {}
    for key, r in zip(expected, commands, strict=True):
        seed, side, bit, tick = key
        check((r['seed'], r['sign'], r['group'], r['tick'])
              == (seed, SIGNS[side], ('open', 'wall')[bit], tick), 'E4.35 command order')
        x = r['pose'][0] if positions is None else float(positions[side][tick])
        check(r['pose'] == [x, 0., 0.], 'E4.15 and E4.35 commands disagree')
        ref[key] = r
    check(len(ref) == 816, 'E4.35 command census')
    return ref, {r['seed']: r for r in audits}


def measure_errors(values, x, sign, depth):
    """Report metric and rescaled shift channels, with no imputation across them."""
    out = {}
    check(sign in (-1, 1) and math.isfinite(x), 'invalid signed position')
    check(depth is None or (math.isfinite(depth) and depth > 0), 'invalid anchor')
    for method in METRIC:
        item = values[method]
        p, reason = item['estimate'], item['reason']
        if p is None:
            check(bool(reason), 'missing reason for unresolved measurement')
            out[method] = dict(estimate=None, reason=reason, over_limit=None)
            continue
        check(reason is None and depth is not None and len(p) == 3 and all(map(math.isfinite, p)),
              'invalid pose')
        check(method == 'main' or p[1:] == [0., 0.], 'non-lateral shift')
        dx, dy, da = p[0] - x, p[1], p[2]
        planar = math.hypot(dx, dy)
        out[method] = dict(estimate=p, reason=None, dx=dx, dy=dy, da=da, planar=planar,
                           over_limit=planar > E or abs(da) > ANGLE_E)
    check(out['baseline']['estimate'] in (None, out['raw']['estimate']), 'verified peak drift')
    for channel, source in IMAGE.items():
        base = out[source]
        if base['estimate'] is None:
            out[channel] = dict(estimate=None, reason=base['reason'], over_limit=None)
            continue
        shift = base['estimate'][0]
        progress = sign * shift / EXCURSION
        residual = progress - sign * x / EXCURSION
        out[channel] = dict(estimate=progress, reason=None, delta_px=shift * F / depth,
                            progress_error=residual, over_limit=abs(residual) > PROGRESS_E)
    return out


def score_frames(inputs, positions=None):
    """Join all 1,632 decoded frames to the 816 rendering rows, exactly twice each."""
    check_order(inputs)
    refs, audits = original_panel(positions)
    rows = []
    for item in inputs:
        seed, world, side, tick = (item[f] for f in FIELDS)
        audit = audits[seed]
        check(item['history'] == audit['origin'] and item['depth'] == audit['sensor']
              and item['past'] == audit['past'][world], 'E4.35 historical input mismatch')
        depth = item['anchor_m']
        sign, bit, x, before = 1, None, 0., None
        if side is not None:
            sign, bit = SIGNS[side], bits(world, side)
            old = refs[seed, side, bit, tick]
            x = old['pose'][0] if positions is None else float(positions[side][tick])
            before = dict(index=old['index'], target=old['target'],
                          estimate_sha256=old['estimate_sha256'],
                          **measure_errors(old, x, sign, depth))
        else:
            check(item['target'] == item['history'] and item['fp32'] is None, 'still control')
        row = {f: item[f] for f in (*FIELDS, 'index', 'target', 'fp32', 'estimate_sha256')}
        row.update(sign=sign, bit=bit, pose=[x, 0., 0.], progress=sign * x / EXCURSION,
                   anchor_m=depth, peak_px=F * EXCURSION / depth if depth is not None else None,
                   before=before, **measure_errors(item, x, sign, depth))
        rows.append(row)
    return rows


def errors(channel):
    return ('progress_error',) if channel in IMAGE else ('dx', 'dy', 'da', 'planar')


def stats(rows, channel):
    used = [r for r in rows if r[channel]['estimate'] is not None]
    failures = [r['index'] for r in used if r[channel]['over_limit']]
    metrics = {}
    if used:
        for field in errors(channel):
            v = np.array([r[channel][field] for r in used])
            metrics[field] = dict(mean=float(v.mean()), mae=float(abs(v).mean()),
                                  p95_abs=float(np.percentile(abs(v), 95)),
                                  max_abs=float(abs(v).max()),
                                  worst_index=used[int(abs(v).argmax())]['index'])
    return dict(n=len(rows), measured=len(used), coverage=len(used)/len(rows),
                excess=len(failures), over_limit=failures, errors=metrics,
                reasons=dict(Counter(r[channel]['reason'] for r in rows if r[channel]['reason'])))


def paired(rows, channel):
    """Compare matched frames. Error increments use only jointly measured rows."""
    old = [r['before'][channel]['estimate'] is not None for r in rows]
    new = [r[channel]['estimate'] is not None for r in rows]
    both = [r for r, a, b in zip(rows, old, new, strict=True) if a and b]
    unique = {r['before']['index']: available for r, available in zip(rows, old, strict=True)}
    result = dict(n=len(rows), original_n=len(unique), original_measured=sum(unique.values()),
                  before=sum(old), after=sum(new), both=len(both),
                  lost=sum(old)-len(both), gained=sum(new)-len(both),
                  coverage_before=sum(old)/len(rows), coverage_after=sum(new)/len(rows),
                  coverage_delta=(sum(new)-sum(old))/len(rows))
    for field in errors(channel):
        for name, frames in [('before', [r['before'] for r in both]), ('after', both)]:
            result[f'{field}_mae_{name}'] = (float(np.mean([abs(r[channel][field]) for r in frames]))
                                            if both else None)
        result[f'{field}_mae_delta'] = (result[f'{field}_mae_after'] - result[f'{field}_mae_before']
                                        if both else None)
    return result


def bootstrap(values, draws):
    """Equal layout means. State how many layouts and resamples have paired support."""
    valid = np.array([v is not None for v in values])
    data = np.array([0. if v is None else v for v in values], dtype=float)
    check(np.isfinite(data).all(), 'nonfinite layout statistic')
    n = valid[draws].sum(1)
    ok = n > 0
    means = data[draws].sum(1)[ok] / n[ok]
    return dict(mean=float(data[valid].mean()) if valid.any() else None,
                ci95=np.percentile(means, [2.5, 97.5]).tolist() if means.size else None,
                layouts=int(valid.sum()), valid_draws=int(ok.sum()))


def repeats(rows, key):
    counts = Counter(r[key] for r in rows)
    return dict(n=len(rows), distinct=len(counts), repeated_hashes=sum(v > 1 for v in counts.values()),
                extra_occurrences=len(rows)-len(counts), max_multiplicity=max(counts.values()))


def channel_report(rows, channel, draws):
    by_layout, clips = [], []
    for seed in SEEDS:
        local = [r for r in rows if r['seed'] == seed]
        shots = local[1:]
        for world, side in product(WORLDS, SIDES):
            clip = [r for r in shots if (r['world'], r['side']) == (world, side)]
            missing = [r['tick'] for r in clip if r[channel]['estimate'] is None]
            clips.append(dict(seed=seed, world=world, side=side, missing=missing,
                              complete=not missing, triplet=not set(missing).intersection(TRIPLET)))
        group = [c for c in clips if c['seed'] == seed]
        by_layout.append(dict(seed=seed, **stats(local, channel), clips=len(group),
                              complete=sum(c['complete'] for c in group),
                              triplet=sum(c['triplet'] for c in group),
                              paired=paired(shots, channel)))
    by_condition = {}
    for world, side in product(WORLDS, SIDES):
        group = [c for c in clips if (c['world'], c['side']) == (world, side)]
        by_condition[f'{world}_{side}'] = dict(clips=len(group),
                                              complete=sum(c['complete'] for c in group),
                                              triplet=sum(c['triplet'] for c in group))
    units = dict(any_excess=[r['excess'] > 0 for r in by_layout],
                 complete=[r['complete']/r['clips'] for r in by_layout],
                 triplet=[r['triplet']/r['clips'] for r in by_layout])
    intervals = {k: bootstrap(v, draws) for k, v in units.items()}
    paired_ci = {key: bootstrap([r['paired'][key] for r in by_layout], draws)
                 for key in by_layout[0]['paired'] if key.startswith('coverage_') or '_mae_' in key}
    overall = stats(rows, channel)
    still = stats([r for r in rows if r['side'] is None], channel)
    shots = [r for r in rows if r['side'] is not None]
    by_tick = {}
    for tick in range(17):
        group = [r for r in shots if r['tick'] == tick]
        by_tick[str(tick)] = dict(**stats(group, channel), paired=paired(group, channel))
    required = 'triplet' if channel in IMAGE else 'complete'
    gates = dict(no_excess=overall['excess'] == 0,
                 still=still['measured'] == 12 and still['excess'] == 0,
                 **{k: v[required] >= 11 for k, v in by_condition.items()})
    return dict(overall=overall, still=still, roundtrip=stats(shots, channel),
                by_tick=by_tick, by_layout=by_layout, clips=clips, by_condition=by_condition,
                intervals=intervals, paired=paired(shots, channel), paired_intervals=paired_ci,
                required=required, gates=gates, passed=all(gates.values()))


def summarize(rows):
    check_order(rows)
    shots = [r for r in rows if r['side'] is not None]
    links = Counter(r['before']['index'] for r in shots)
    check(len(links) == 816 and set(links.values()) == {2}, 'incorrect E4.35 pairing')
    draws = np.random.default_rng(RNG_SEED).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    channels = {ch: channel_report(rows, ch, draws) for ch in CHANNELS}
    hashes = []
    for seed in (None, *SEEDS):
        group = [r for r in shots if seed is None or r['seed'] == seed]
        hashes.append(dict(seed=seed, fp32=repeats(group, 'fp32'), uint8=repeats(group, 'target'),
                           rendered=repeats([r['before'] for r in group], 'target')))
    return dict(total=len(rows), layouts=len(SEEDS), clips=len(shots)//17,
                original_commands=len(links), triplet=list(TRIPLET), draws=DRAWS, seed=RNG_SEED,
                limits=dict(planar_m=E, angle_deg=ANGLE_E, progress=PROGRESS_E),
                channels=channels, hashes=hashes, all_targets=repeats(rows, 'target'),
                passed={k: channels[k]['passed'] for k in ('main', 'image')})


def replay(folder):
    """Validate the public projection, rebuild each frame and compare all statistics."""
    seal = json.loads((folder/'seal.json').read_bytes())
    body = (folder/'inputs.jsonl').read_bytes()
    check(digest(body) == seal['inputs'] and seal['count'] == 1644 and seal['scores35'] == SCORES35,
          'public index seal')
    rows = score_frames([json.loads(line) for line in body.splitlines()])
    recorded = (folder/'scores.jsonl').read_bytes()
    summary = json.loads((folder/'summary.json').read_bytes())
    check(summary['seal'] == seal and summary['scores'] == digest(recorded)
          and rows == [json.loads(line) for line in recorded.splitlines()], 'public score mismatch')
    result = summarize(rows)
    check(result == {k: v for k, v in summary.items() if k not in ('seal', 'scores', 'seconds')},
          'public summary mismatch')
    return result


if __name__ == '__main__':
    import sys
    path = Path(sys.argv[1])
    report = replay(path if path.is_dir() else path.parent)
    print(json.dumps(report, allow_nan=False))
