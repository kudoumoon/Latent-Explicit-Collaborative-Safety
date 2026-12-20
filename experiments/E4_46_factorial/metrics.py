"""Layout inference and public replay from both sets of E4.46 Gram matrices."""
import json
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, check, digest
from .algebra import (ARMS, CELLS, CHANNELS, COEF_ORDER, EPS, RAW_ORDER, TERMS, close,
                      decompose)

BOOTSTRAP_SEED = 446
DRAWS = 10000


def effects(row):
    values = {}
    d = row['directions']
    for name, arm in d['arms'].items():
        values[name] = arm['joint']['score']
        for side in SIDES:
            values[name + '_' + side] = arm[side]['score']
        for key in ('gain', 'target', 'output', 'dot', 'error'):
            values[name + '_' + key] = arm['joint'][key]
    for name in ('natural', 'reverse', 'swap'):
        pair = values['fixed'], values[name]
        values['fixed_minus_' + name] = None if None in pair else pair[0] - pair[1]
    values['joint_upper'] = d['arms']['fixed']['joint']['upper']
    values['separate_upper'] = d['separate_upper']
    for name, arm in row['arms'].items():
        values[name + '_mse'] = arm['mse']
        for k in TERMS:
            for what in ('target', 'output', 'dot', 'error', 'gain'):
                values[f'{name}_term_{k}_{what}'] = arm['terms'][k][what]
    c = row['arms']['natural']['conditional']
    values.update(d=c['d'], delta_mse=c['delta_mse'])
    for k, v in c['fractions'].items():
        values['fraction_' + k] = v
        values['removed_' + k] = c['removed'][k]
    for k, mse in c['after'].items():
        values[f'after_{k}_mse'] = mse
        for name in (*ARMS, 'reference'):
            values[f'{name}_minus_after_{k}'] = row['arms'][name]['mse'] - mse
    return values


def interval(values, draws):
    missing = [s for s, v in zip(SEEDS, values, strict=True) if v is None]
    info = dict(layouts=values, undefined=missing)
    if missing:
        return dict(**info, mean=None, ci=None, delete_one=None)
    x = np.asarray(values, dtype=np.float64)
    check(x.shape == (len(SEEDS),) and np.isfinite(x).all(), 'layout statistic')
    loo = [float(np.delete(x, i).mean()) for i in range(len(SEEDS))]
    mean = float(x.mean())
    without = loo[SEEDS.index(41510)]
    return dict(**info, mean=mean, ci=np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist(),
                delete_one=loo, without_41510=without, influence_41510=mean - without,
                minima=[s for s, v in zip(SEEDS, x, strict=True) if v == x.min()],
                maxima=[s for s, v in zip(SEEDS, x, strict=True) if v == x.max()],
                positive=int((x > 0).sum()), zero=int((x == 0).sum()), negative=int((x < 0).sum()))


def decide(stats):
    def above(k, threshold=0., field='mean'):
        r = stats[k]
        if r['undefined']:
            return False
        return (r['mean'] if field == 'mean' else min(r[field])) > threshold

    def at_least(k, threshold):
        return not stats[k]['undefined'] and stats[k]['mean'] >= threshold

    static = stats['current']
    calibration = dict(roundtrip=at_least('roundtrip', .8),
                       positive_each=above('roundtrip', field='layouts'),
                       current=not static['undefined'] and max(map(abs, static['layouts'])) <= EPS)
    calibrated = all(calibration.values())
    fixed = dict(effect=at_least('fixed', .01), positive_ci=above('fixed', field='ci'),
                 left=above('fixed_left'), right=above('fixed_right'),
                 native_delete_one=above('fixed_minus_natural', field='delete_one'))
    for name in ('natural', 'reverse', 'swap'):
        fixed[name + '_ci'] = above('fixed_minus_' + name, field='ci')
    offside = dict(effect=at_least('d', .01), positive_ci=above('d', field='ci'),
                   delete_one=above('d', field='delete_one'),
                   beats_current=stats['after_C_mse']['mean'] < stats['current_mse']['mean'])
    upper = stats['separate_upper']
    return dict(calibration=calibration, calibrated=calibrated, fixed=fixed,
                fixed_candidate=calibrated and all(fixed.values()),
                close_coefficient_family=calibrated and not upper['undefined'] and upper['mean'] < .01,
                offside=offside, offside_candidate=all(offside.values()))


def summarize(rows):
    check([r['seed'] for r in rows] == list(SEEDS), 'layout order or census')
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    samples = [effects(r) for r in rows]
    check(all(d.keys() == samples[0].keys() for d in samples), 'layout fields')
    stats = {k: interval([d[k] for d in samples], draws) for k in samples[0]}
    return dict(layout_order=list(SEEDS), bootstrap_seed=BOOTSTRAP_SEED, draws=DRAWS,
                stats=stats, gates=decide(stats))


def score_layout(record, scores, previous):
    """Apply the identical reduction to private-run and public records."""
    seed = record['seed']
    check(record['channels'] == CHANNELS and record['frames'] == list(range(1, 17)),
          'frame census')
    inverse = np.asarray(record['max_inverse_error'])
    check(inverse.shape == (29,) and np.all((inverse >= 0) & (inverse <= EPS)), 'inverse closure')
    row = decompose(np.asarray(record['rgb_gram']), np.asarray(record['coefficient_gram']))
    for arm in ARMS:
        local = row['arms'][arm]
        old = [scores[(arm, seed, *c)] for c in CELLS[arm]]
        projected = np.asarray(record['frame_mse'][arm])
        check(projected.shape == (len(old), 16), 'frame MSE census')
        close(projected, np.array([r['per_frame'][1:] for r in old]), 'E4.30 frame MSE')
        close(local['clip_mse'], np.array([r['future_mse'] for r in old]), 'E4.30 clip MSE')
        close(local['clip_mse'], projected.mean(1), 'frame to clip')
        reference = previous[arm]['layouts'][SEEDS.index(seed)]
        check(reference['seed'] == seed, 'E4.30 layout')
        close(local['mse'], reference['future_mse'], 'E4.30 layout MSE')
        local['original_mse'] = reference['future_mse']
    return dict(seed=seed, **row)


def compare_replay(actual, saved, field=''):
    # Compare raw sums in the same units as all other closure checks.
    sums = {'target_ss', 'output_ss', 'product', 'sse', 'gain_sum', 'explainable_ss',
            'separate_explainable_ss'}
    if isinstance(actual, dict):
        check(actual.keys() == saved.keys(), 'public fields ' + field)
        for k, v in actual.items():
            compare_replay(v, saved[k], k)
    elif isinstance(actual, list):
        for a, b in zip(actual, saved, strict=True):
            compare_replay(a, b, field)
    elif isinstance(actual, float):
        denom = CHANNELS if field in sums else 1
        check(isinstance(saved, float) and abs(actual - saved) / denom <= EPS,
              'public numerical replay ' + field)
    else:
        check(type(actual) is type(saved) and actual == saved, 'public replay ' + field)


def verify(folder):
    from .sources import PINS, public
    scores, previous, _, _ = public()
    report = json.loads((folder / 'summary.json').read_bytes())
    check(report['sources'] == PINS and report['rgb_order'] == RAW_ORDER and
          report['coefficient_order'] == COEF_ORDER and report['epsilon'] == EPS,
          'public metadata')
    records = {}
    for name in ('grams.jsonl', 'layouts.jsonl'):
        body = (folder / name).read_bytes()
        check(digest(body) == report['files'][name], 'artifact ' + name)
        records[name] = list(map(json.loads, body.splitlines()))
    rows = [score_layout(r, scores, previous) for r in records['grams.jsonl']]
    stats = summarize(rows)
    # Numerical agreement is on normalized values. All input hashes are exact.
    compare_replay(rows, records['layouts.jsonl'])
    compare_replay(stats, report['statistics'])
    return stats['gates']


if __name__ == '__main__':
    import sys
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
