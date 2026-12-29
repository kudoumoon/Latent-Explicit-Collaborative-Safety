"""Replay E4.41A using public ledgers and image-shift evidence only."""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, bits, check, digest


ROOT = Path(__file__).resolve().parents[2]
DATA30 = ROOT/'docs/goal/E4_30/capture'
DATA35 = ROOT/'docs/goal/E4_35/data'
CAPTURE = '20d8a6fe661f2a8ae08ef00e3f91eb42cb2bfb254af14e713d50a3242eab556d'
ROUNDTRIP = '1c812be63f302336d405dcd766ab193197cd6955e330941d6373e6fc082e2902'
PANEL = '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26'
SCORES35 = '19c780e7d9cc6c0219d5821eac5b2f0b41b9b9aeb6d4df2721d42f911d72b207'
SEAL35 = '300620201cfa030b4f984be7ac3cdc01cb60b19c7ebca35df19b8cad74f99b04'
INPUTS35 = '8e8d90210e6cb837dc8dafe00ff23735ddcf7e791c8063a17386292d7d220c75'
VERSIONS = dict(numpy='1.26.4', opencv='4.11.0')
FIELDS = ('seed', 'world', 'side', 'tick')
SIGNS = {'left': -1, 'right': 1}
CHANNELS = ('verified', 'raw')
F, EXCURSION, LIMIT = 640 * 480 / 720, .46, .10
TICKS = tuple(range(17))
WINDOWS = dict(ends=(0, 16), triplet=(0, 8, 16), peak_window=(7, 8, 9),
               five=(0, 7, 8, 9, 16), complete=TICKS)
RNG_SEED, DRAWS = 441, 10000


def lineage():
    return dict(development='78357275c2695ac6094f0c0b06ce219eb42be478', versions=VERSIONS,
                panel=PANEL, capture=CAPTURE, roundtrip=ROUNDTRIP, scores35=SCORES35,
                inputs35=INPUTS35, seal35=SEAL35)


def check_clip(row, key):
    seed, world, side = key
    check(seed in SEEDS and world in WORLDS and side in SIDES
          and (row['seed'], row['world'], row['side']) == key
          and row['stage'] == 'roundtrip' and row['n'] is None and row['dtype'] == 'torch.float16'
          and row['file'] == f'roundtrip_{seed}_{world}_{side}_None.npy', 'roundtrip key or precision')


def roundtrip_ledger(folder):
    """Read only the pinned capture summary and its matched round-trip ledger."""
    capture = (folder/'capture.json').read_bytes()
    body = (folder/'roundtrip.jsonl').read_bytes()
    check(digest(capture) == CAPTURE and json.loads(capture)['roundtrip'] == digest(body) == ROUNDTRIP,
          'E4.30 capture or roundtrip ledger changed')
    clips, origins = {}, {}
    for key, line in zip(product(SEEDS, WORLDS, SIDES), body.splitlines(), strict=True):
        row = json.loads(line)
        check_clip(row, key)
        identity = row['prefix'], row['past']
        check(origins.setdefault(key[:2], identity) == identity, 'roundtrip history drift')
        clips[key] = row
    check(len(clips) == 96, 'roundtrip census')
    return clips


def fingerprint(record):
    return {k: record[k] for k in ('file', 'file_sha256', 'rgb', 'dtype', 'prefix', 'past')}


def keys():
    for seed in SEEDS:
        yield seed, 'O', None, None
        for world, side, tick in product(WORLDS, SIDES, TICKS):
            yield seed, world, side, tick


def check_order(rows):
    for i, (key, row) in enumerate(zip(keys(), rows, strict=True)):
        check(row['index'] == i and tuple(row[k] for k in FIELDS) == key, f'wrong row at {i}')


def read_sealed(root, seal):
    body = (root/'inputs.jsonl').read_bytes()
    check(json.loads((root/'seal.json').read_bytes()) == seal
          and all(seal[k] == v for k, v in lineage().items())
          and seal['count'] == 1644 and seal['inputs'] == digest(body), 'index seal mismatch')
    rows = list(map(json.loads, body.splitlines()))
    check_order(rows)
    return rows


def original_panel(positions):
    """Use just the frozen command positions and the two archived simple-peak channels."""
    seal = (DATA35/'seal.json').read_bytes()
    inputs = (DATA35/'inputs.jsonl').read_bytes()
    body = (DATA35/'scores.jsonl').read_bytes()
    check(digest(seal) == SEAL35 and digest(inputs) == INPUTS35 and digest(body) == SCORES35
          and json.loads(seal)['inputs'] == INPUTS35 and json.loads(seal)['panel'] == PANEL,
          'E4.35 archive drift')
    audits = list(map(json.loads, inputs.splitlines()))
    rows = list(map(json.loads, body.splitlines()))
    check([a['seed'] for a in audits] == list(SEEDS)
          and [r['index'] for r in rows] == list(range(1224)), 'E4.35 census')
    commands = [r for r in rows if r['group'] in ('open', 'wall')]
    refs = {}
    for key, row in zip(product(SEEDS, SIDES, (0, 1), TICKS), commands, strict=True):
        seed, side, bit, tick = key
        check((row['seed'], row['sign'], row['group'], row['tick'])
              == (seed, SIGNS[side], ('open', 'wall')[bit], tick), 'E4.35 command key')
        x = row['pose'][0] if positions is None else float(positions[side][tick])
        check(row['pose'] == [x, 0., 0.] and 0 <= SIGNS[side]*x <= EXCURSION,
              'E4.15 command drift')
        refs[key] = row
    check(len(refs) == 816, 'E4.35 reference census')
    return refs, {a['seed']: a for a in audits}


def pixel_offset(x, depth):
    value = x * F / depth
    check(math.isfinite(value) and abs(value-round(value)) <= 1e-9, 'off-grid peak')
    return round(value)


def validate_reading(obs):
    """Reconstruct winner, support and acceptance from sealed per-block records."""
    depth, peaks, delta = obs['anchor_m'], obs['peaks'], obs['delta_px']
    check(depth is None or (math.isfinite(depth) and depth > 0), 'invalid anchor')
    if not peaks:
        reason = 'missing_anchor' if depth is None else 'no_texture'
        check(delta is None and not obs['checks'] and obs['reason'] == reason, 'unresolved peak')
        return
    radius = min(math.floor(.68*F/depth), 304)
    offsets = [p[0] for p in peaks]
    check(all(type(d) is int and abs(d) <= radius and math.isfinite(c) for d, c in peaks)
          and offsets == sorted(set(offsets)) and max(peaks, key=lambda p: p[1])[0] == delta,
          'peak selection')
    supported = []
    for key, block in zip(product((60, 420), range(112, 721, 76)), obs['checks'], strict=True):
        check((block['r'], block['c']) == key, 'verification grid')
        if block['reason'] in ('outside', 'constant'):
            continue
        dx, dy = block['offset']
        corr = block['score']
        check(all(map(math.isfinite, (dx, dy, corr))), 'nonfinite block')
        reason = 'edge' if max(abs(dx), abs(dy)) == 4 else 'weak' if corr < .55 else None
        check(block['reason'] == reason, 'verification block reason')
        if reason is None and math.hypot(dx, dy) <= 2:
            supported.append(block)
    sufficient = (len(supported) >= 8
                  and all(sum(b['r'] == r for b in supported) >= 3 for r in (60, 420))
                  and max(b['c'] for b in supported)-min(b['c'] for b in supported) >= 304)
    mean = float(np.mean([b['score'] for b in supported])) if supported else None
    check(obs['support'] == len(supported) and obs['mean'] == mean
          and obs['reason'] == (None if sufficient else 'check_support'), 'verification evidence')


def progress(delta, reason, peak, sign, expected):
    if delta is None:
        check(bool(reason), 'unexplained missing peak')
        return dict(delta_px=None, progress=None, reason=reason, error=None, over_limit=None)
    check(reason is None and type(delta) is int and sign in (-1, 1)
          and math.isfinite(peak) and peak > 0 and 0 <= expected <= 1, 'invalid shift')
    value = sign * delta / peak
    error = value - expected
    return dict(delta_px=delta, progress=value, reason=None, error=error, over_limit=abs(error) > LIMIT)


def channels(delta, reason, peak, sign, expected):
    return dict(verified=progress(delta if reason is None else None, reason, peak, sign, expected),
                raw=progress(delta, reason if delta is None else None, peak, sign, expected))


def original_channels(row, depth, peak, sign, expected):
    raw, verified = row['raw'], row['baseline']
    value = raw['estimate']
    check(verified['estimate'] in (None, value) and (value is None or value[1:] == [0., 0.]),
          'E4.35 horizontal peak mismatch')
    delta = None if value is None else pixel_offset(value[0], depth)
    return channels(delta, verified['reason'], peak, sign, expected)


def score_frames(inputs, clips, positions=None):
    check_order(inputs)
    refs, audits = original_panel(positions)
    rows, anchors = [], {}
    for item in inputs:
        seed, world, side, tick = (item[f] for f in FIELDS)
        audit, obs = audits[seed], item['reading']
        check(item['history'] == audit['origin'] and item['depth'] == audit['sensor']
              and item['past'] == audit['past'][world], 'historical input mismatch')
        validate_reading(obs)
        depth = obs['anchor_m']
        check(anchors.setdefault(seed, depth) == depth, 'unequal historical depth anchors')
        peak = F * EXCURSION / depth if depth is not None else None
        sign, bit, expected, before = 1, None, 0., None
        if side is None:
            check(item['source'] is None and item['fp32'] is None
                  and item['target'] == item['history'], 'still control changed')
        else:
            check(item['source'] == fingerprint(clips[seed, world, side]) and item['fp32'] is not None,
                  'roundtrip index mismatch')
            sign, bit = SIGNS[side], bits(world, side)
            old = refs[seed, side, bit, tick]
            expected = abs(old['pose'][0])/EXCURSION
            before = dict(index=old['index'], target=old['target'],
                          estimate_sha256=old['estimate_sha256'],
                          **original_channels(old, depth, peak, sign, expected))
        row = {k: item[k] for k in (*FIELDS, 'index', 'target', 'fp32')}
        row.update(sign=sign, bit=bit, expected=expected, peak_px=peak, anchor_m=depth, before=before,
                   **channels(obs['delta_px'], obs['reason'], peak, sign, expected))
        rows.append(row)
    return rows


def stats(rows, channel):
    used = [r for r in rows if r[channel]['progress'] is not None]
    bad = [r['index'] for r in used if r[channel]['over_limit']]
    errors = np.array([abs(r[channel]['error']) for r in used])
    reasons = Counter(r[channel]['reason'] for r in rows if r[channel]['reason'])
    check(sum(reasons.values()) + len(used) == len(rows), 'missing refusal reasons')
    return dict(n=len(rows), measured=len(used), coverage=len(used)/len(rows),
                excess=len(bad), over_limit=bad, reasons=dict(reasons),
                mae=float(errors.mean()) if used else None,
                p95_abs=float(np.percentile(errors, 95)) if used else None,
                max_abs=float(errors.max()) if used else None,
                worst_index=used[int(errors.argmax())]['index'] if used else None)


def paired(rows, channel):
    """Frame-paired errors condition on joint availability, coverage uses all rows."""
    old = [r['before'][channel]['progress'] is not None for r in rows]
    new = [r[channel]['progress'] is not None for r in rows]
    unique = {r['before']['index']: ok for r, ok in zip(rows, old, strict=True)}
    common = [r for r, a, b in zip(rows, old, new, strict=True) if a and b]
    before = [abs(r['before'][channel]['error']) for r in common]
    after = [abs(r[channel]['error']) for r in common]
    n = len(rows)
    return dict(n=n, original_n=len(unique), original_measured=sum(unique.values()),
                before=sum(old), after=sum(new), both=len(common),
                lost=sum(old)-len(common), gained=sum(new)-len(common),
                coverage_before=sum(old)/n, coverage_after=sum(new)/n,
                coverage_delta=(sum(new)-sum(old))/n,
                mae_before=float(np.mean(before)) if common else None,
                mae_after=float(np.mean(after)) if common else None,
                mae_delta=float(np.subtract(after, before).mean()) if common else None)


def bootstrap(values, draws):
    """Average within layout first. Resample entire layouts, including missing ones."""
    valid = np.array([v is not None for v in values])
    data = np.array([v if v is not None else 0. for v in values], dtype=float)
    check(len(data) == len(SEEDS) and np.isfinite(data).all(), 'invalid layout statistic')
    n = valid[draws].sum(1)
    supported = n > 0
    means = data[draws].sum(1)[supported] / n[supported]
    return dict(mean=float(data[valid].mean()) if valid.any() else None,
                ci95=np.percentile(means, [2.5, 97.5]).tolist() if means.size else None,
                layouts=int(valid.sum()), missing_layouts=[s for s, ok in zip(SEEDS, valid) if not ok],
                valid_draws=int(supported.sum()))


def joint_coverage(rows, channel):
    """Each clip contributes once, and only if every requested tick is measurable."""
    old, new = set(), set()
    keys = set()
    for row in rows:
        key = row['seed'], row['world'], row['side']
        keys.add(key)
        if row['before'][channel]['progress'] is None:
            old.add(key)
        if row[channel]['progress'] is None:
            new.add(key)
    n = len(keys)
    return dict(clips=n, measured=n-len(new), coverage=(n-len(new))/n, before=n-len(old),
                both=n-len(old | new), lost=len(new-old), gained=len(old-new),
                coverage_delta=(len(old)-len(new))/n)


def group_report(rows, channel, draws):
    """Report both frame denominators and complete-window denominators."""
    def metrics(group):
        return dict(**stats(group, channel), paired=paired(group, channel),
                    joint=joint_coverage(group, channel))

    layouts = [dict(seed=seed, **metrics([r for r in rows if r['seed'] == seed])) for seed in SEEDS]
    intervals = {k: bootstrap([r[k] for r in layouts], draws)
                 for k in ('coverage', 'mae', 'p95_abs', 'max_abs')}
    intervals['any_excess'] = bootstrap([r['excess'] > 0 for r in layouts], draws)
    for k in ('coverage_before', 'coverage_after', 'coverage_delta', 'mae_before', 'mae_after', 'mae_delta'):
        intervals['paired_'+k] = bootstrap([r['paired'][k] for r in layouts], draws)
    for k in ('coverage', 'coverage_delta'):
        intervals['joint_'+k] = bootstrap([r['joint'][k] for r in layouts], draws)
    return dict(**metrics(rows), by_layout=layouts, intervals=intervals)


def channel_report(rows, channel, draws):
    shots = [r for r in rows if r['side'] is not None]
    still = [r for r in rows if r['side'] is None]
    overall = stats(rows, channel)
    by_layout = [dict(seed=seed, **stats([r for r in rows if r['seed'] == seed], channel))
                 for seed in SEEDS]
    by_tick = {str(t): group_report([r for r in shots if r['tick'] == t], channel, draws)
               for t in TICKS}
    windows = {name: group_report([r for r in shots if r['tick'] in ticks], channel, draws)
               for name, ticks in WINDOWS.items()}
    conditions, clips = {}, []
    for world, side in product(WORLDS, SIDES):
        group = [r for r in shots if (r['world'], r['side']) == (world, side)]
        entries = []
        for seed in SEEDS:
            clip = [r for r in group if r['seed'] == seed]
            missing = [r['tick'] for r in clip if r[channel]['progress'] is None]
            flags = {k: set(missing).isdisjoint(ticks) for k, ticks in WINDOWS.items()}
            entries.append(dict(seed=seed, world=world, side=side, missing=missing, **flags))
        clips.extend(entries)
        counts = {k: sum(r[k] for r in entries) for k in WINDOWS}
        intervals = {k: bootstrap([r[k] for r in entries], draws) for k in WINDOWS}
        conditions[f'{world}_{side}'] = dict(clips=len(entries), **counts,
                                              frames=stats(group, channel), intervals=intervals)
    return dict(overall=overall, still=stats(still, channel), by_layout=by_layout,
                any_excess=bootstrap([r['excess'] > 0 for r in by_layout], draws),
                by_condition=conditions, by_tick=by_tick, windows=windows, clips=clips)


def repeats(rows, key):
    counts = Counter(r[key] for r in rows)
    return dict(n=len(rows), distinct=len(counts), extra_occurrences=len(rows)-len(counts),
                repeated_hashes=sum(v > 1 for v in counts.values()), max_multiplicity=max(counts.values()))


def summarize(rows):
    check_order(rows)
    shots = [r for r in rows if r['side'] is not None]
    links = Counter(r['before']['index'] for r in shots)
    check(len(links) == 816 and set(links.values()) == {2}, 'incorrect E4.35 pairing')
    draws = np.random.default_rng(RNG_SEED).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    channels = {ch: channel_report(rows, ch, draws) for ch in CHANNELS}
    verified = channels['verified']
    conditions = verified['by_condition']
    gates = dict(no_excess=verified['overall']['excess'] == 0,
                 still=verified['still']['measured'] == 12,
                 triplet={k: v['triplet'] >= 11 for k, v in conditions.items()},
                 peak_window={k: v['peak_window'] >= 11 for k, v in conditions.items()})
    primary = gates['no_excess'] and gates['still'] and all(gates['triplet'].values())
    passed = dict(primary=primary, peak_window=primary and all(gates['peak_window'].values()))
    hashes = []
    for seed in (None, *SEEDS):
        group = [r for r in shots if seed is None or r['seed'] == seed]
        hashes.append(dict(seed=seed, fp32=repeats(group, 'fp32'), uint8=repeats(group, 'target'),
                           rendered=repeats([r['before'] for r in group], 'target')))
    return dict(total=len(rows), layouts=len(SEEDS), clips=len(shots)//17, original_commands=len(links),
                draws=DRAWS, seed=RNG_SEED, windows={k: list(t) for k, t in WINDOWS.items()},
                limit=LIMIT, channels=channels, all_targets=repeats(rows, 'target'), hashes=hashes,
                gates=gates, passed=passed)


def replay(folder):
    """Verify the public projection without a renderer, video files, or an estimator."""
    seal = json.loads((folder/'seal.json').read_bytes())
    inputs = read_sealed(folder, seal)
    rows = score_frames(inputs, roundtrip_ledger(DATA30))
    recorded = (folder/'scores.jsonl').read_bytes()
    summary = json.loads((folder/'summary.json').read_bytes())
    check(summary['seal'] == seal and summary['scores'] == digest(recorded)
          and rows == list(map(json.loads, recorded.splitlines())), 'public score mismatch')
    result = summarize(rows)
    check(result == {k: v for k, v in summary.items()
                     if k not in ('seal', 'scores', 'seconds', 'peak_rss_kib')}, 'public summary mismatch')
    return result


if __name__ == '__main__':
    import sys
    path = Path(sys.argv[1])
    report = replay(path if path.is_dir() else path.parent)
    print(json.dumps(report, allow_nan=False))
