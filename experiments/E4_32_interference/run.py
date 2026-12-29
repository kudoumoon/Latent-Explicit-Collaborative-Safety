"""E4.32 D01. CPU-only, post-hoc opportunity on paired natural worlds."""
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment import run as original
from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, check, digest, write


ARCHIVE = (Path(__file__).resolve().parents[2] / 'docs/evidence/e4_v2'
           / 'E4_29_increment/run_20261217_173917_892474')
PINS = {
    'panel.jsonl': '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26',
    'labels.jsonl': 'c4ad5d7c8ce0f5e5c620f31a401ebca3e816f6a8921da7cdbd128a6228341c31',
    'contrasts.jsonl': 'fa6ee3e6ae333daa93ccfdcbd85b1013ce2c4b221bfe8b23d17aca6594d6eeeb',
}
OPPOSITE = {'left': (('O', 'R'), ('L', 'B')), 'right': (('O', 'L'), ('R', 'B'))}
DRAWS = 10000
RNG_SEED = 432


def pinned(path):
    raw = path.read_bytes()
    check(digest(raw) == PINS[path.name], str(path))
    return [json.loads(line) for line in raw.splitlines()]


def verify_clip(path, rendered, frames, pin, events):
    check(not path.is_symlink(), str(path))
    raw = path.read_bytes()
    fingerprint = dict(file_sha256=digest(raw), rgb=digest(rendered.tobytes()),
                       first=digest(rendered[0].tobytes()), last=digest(rendered[-1].tobytes()))
    check(all(pin[k] == fingerprint[k] for k in ('file_sha256', 'rgb'))
          and fingerprint['first'] == fingerprint['last']
          and all(event[k] == v for event in events for k, v in fingerprint.items()),
          f'fingerprint mismatch: {path}')
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        check(data.files == ['rgb'], str(path))
        rgb = data['rgb']
    check(rgb.shape == (frames, 480, 832, 3) and rgb.dtype == rendered.dtype == np.uint8
          and np.array_equal(rgb, rendered), f'pixel mismatch: {path}')
    return fingerprint


def verify_panel(panel, records):
    from experiments.E4_15_revisit import scene

    panels = pinned(panel / 'scored/panel.jsonl')
    check([row['seed'] for row in panels] == list(SEEDS), 'panel keys')
    histories = [original.table(log, 'encode', 'seed world') for log in records]
    targets = original.table(records[0], 'target', 'seed side bit')
    check(all(set(h) == set(product(SEEDS, WORLDS)) for h in histories)
          and set(targets) == set(product(SEEDS, SIDES, (0, 1))), 'clip ledger keys')
    rows = []
    for row in panels:
        seed = row['seed']
        check(scene.geometry(seed) == row['geometry'], f'geometry: {seed}')
        current = histories[0][seed, 'O']['first']
        for world in WORLDS:
            event = verify_clip(panel / 'past' / f'{seed}_{world}.npz',
                                scene.history(seed, world), 13, row['past'][world],
                                [h[seed, world] for h in histories])
            check(event['first'] == current, 'history boundary')
            rows.append(dict(seed=seed, world=world, clip='past', **event))
        for side, bit in product(SIDES, (0, 1)):
            off, on = OPPOSITE[side][bit]
            ref = scene.future(seed, off, side)
            other = scene.future(seed, on, side)
            check(ref.dtype == other.dtype and np.array_equal(ref, other),
                  f'opposite wall changes reference: {seed} {side} {bit}')
            event = verify_clip(panel / 'future' / f'{seed}_{side}_{bit}.npz', ref, 17,
                                row['future'][side][str(bit)], [targets[seed, side, bit]])
            check(event['first'] == current, 'reference boundary')
            rows.append(dict(seed=seed, side=side, bit=bit, clip='future', off=off, on=on,
                             on_rgb=digest(other.tobytes()), **event))
        print('verified history and references', seed, flush=True)
    return rows


def group(off, on):
    """Compare two counterfactual choices on exactly two common noise draws."""
    d0, d1 = on[0] - off[0], on[1] - off[1]
    flip = (d0 < 0 < d1) or (d1 < 0 < d0)
    h = min(abs(d0), abs(d1)) / 2 if flip else 0.
    keep, remove = sum(on) / 2, sum(off) / 2
    return dict(off=off, on=on, d=[d0, d1], flip=bool(flip), h=h, keep=keep, remove=remove,
                oracle_group=min(keep, remove),
                oracle_noise=(min(on[0], off[0]) + min(on[1], off[1])) / 2)


def paired(y, contrasts):
    check(y.shape == (len(SEEDS), 4, 2, 2) and np.isfinite(y).all()
          and (y >= 0).all(), 'invalid loss panel')
    dd = {(r['seed'], r['side'], r['fixed'], r['flip']): r['dd'] for r in contrasts}
    check(len(contrasts) == len(dd) == 96, 'contrast census')
    groups, same = [], []
    for i, seed in enumerate(SEEDS):
        for j, side in enumerate(SIDES):
            # Reversing the command swaps which wall toggles. Same-side changes
            # also change the target, so never add these to the decision set.
            for change, key in [('opposite', side), ('same', SIDES[1-j])]:
                for fixed, (a, b) in enumerate(OPPOSITE[key]):
                    off, on = [y[i, WORLDS.index(w), j].tolist() for w in (a, b)]
                    value = (on[1] - on[0]) - (off[1] - off[0])
                    check(value == dd[seed, side, fixed, change], 'contrast mismatch')
                    row = dict(seed=seed, side=side, fixed=fixed, off_world=a, on_world=b,
                               dd=value)
                    if change == 'opposite':
                        groups.append(dict(**row, **group(off, on)))
                    else:
                        same.append(dict(**row, off=off, on=on, d=[on[n]-off[n] for n in (0, 1)]))
    return groups, same


def by_layout(groups, same):
    layouts = []
    for seed in SEEDS:
        g = [r for r in groups if r['seed'] == seed]
        s = [r for r in same if r['seed'] == seed]
        check(len(g) == len(s) == 4, 'layout census')
        d = np.array([r['d'] for r in g])
        values = {k: np.mean([r[k] for r in g])
                  for k in ('keep', 'remove', 'oracle_group', 'oracle_noise', 'h', 'flip')}
        layouts.append(dict(seed=seed, **values, any_flip=any(r['flip'] for r in g),
                            d=d.mean(), improved=(d > 0).mean(), harmed=(d < 0).mean(),
                            tied=(d == 0).mean(), abs_d=np.abs(d).mean(),
                            abs_dd=np.abs([r['dd'] for r in g]).mean(),
                            same_abs_d=np.abs([r['d'] for r in s]).mean(),
                            same_abs_dd=np.abs([r['dd'] for r in s]).mean()))
    return layouts


def estimates(layouts, indices):
    # Each index row selects entire layouts with a shared resampling plan.
    stats = {k: np.array([r[k] for r in layouts])[indices].mean(axis=1)
             for k in layouts[0] if k != 'seed'}
    check((stats['keep'] > 0).all(), 'nonpositive mean on loss')
    for k in ('h', 'd'):
        stats[k + '_relative'] = stats[k] / stats['keep']
    check(all(np.isfinite(v).all() for v in stats.values()), 'nonfinite estimate')
    return stats


def summarize(layouts):
    n = len(layouts)
    index = np.arange(n)
    point = {k: float(v[0]) for k, v in estimates(layouts, index[None, :]).items()}
    resample = np.random.default_rng(RNG_SEED).integers(n, size=(DRAWS, n))
    ci = {k: np.percentile(v, [2.5, 97.5]).tolist()
          for k, v in estimates(layouts, resample).items()}
    omitted = estimates(layouts, np.array([index[index != i] for i in index]))
    delete_one = [dict(omitted=r['seed'], **{k: float(v[i]) for k, v in omitted.items()})
                  for i, r in enumerate(layouts)]
    flip_layouts = [r['seed'] for r in layouts if r['any_flip']]
    conditional = (point['h_relative'] >= .01 and min(omitted['h_relative']) >= .005
                   and len(flip_layouts) >= 6)
    fixed = ci['d'][0] > 0 and point['d_relative'] >= .01
    priority = (['fixed'] if fixed else []) + (['conditional'] if conditional else [])
    return dict(point=point, ci95=ci, delete_one=delete_one, flip_layouts=flip_layouts,
                bootstrap=dict(seed=RNG_SEED, draws=DRAWS, unit='layout', method='percentile'),
                gates=dict(fixed=fixed, conditional=bool(conditional), priority=priority))


def main():
    started = time.monotonic()
    root = Path(os.environ['E4_OUT'])
    check(root.is_dir() and not any(root.iterdir()), 'need empty output directory')
    ref, final = Path(os.environ['E415']), Path(os.environ['E418'])
    records = original.ledgers()
    for source, (_, pin) in zip((ref, final), original.LEDGERS, strict=True):
        check(digest((source / 'events.jsonl').read_bytes()) == pin, 'remote event ledger')
    labels = pinned(ARCHIVE / 'labels.jsonl')
    contrasts = pinned(ARCHIVE / 'contrasts.jsonl')
    check(original.audit(ref, final, records) == labels, 'recomputed labels differ')
    write(root, 'clips.jsonl', verify_panel(Path(os.environ['PANEL']), records))
    groups, same = paired(original.arrange(labels), contrasts)
    layouts = by_layout(groups, same)
    requests = [dict(seed=g['seed'], side=g['side'], fixed=g['fixed'], n=n,
                     on=g['on'][n], off=g['off'][n], d=g['d'][n])
                for g in groups for n in (0, 1)]
    report = summarize(layouts)
    report.update(scope='development only, natural world pairs, no KV intervention',
                  layouts=len(layouts), groups=len(groups), on_requests=len(requests),
                  endpoints=len(labels), worst_removal=min(requests, key=lambda r: r['d']),
                  best_removal=max(requests, key=lambda r: r['d']),
                  pins=PINS, ledgers=original.LEDGERS, numpy=np.__version__)
    write(root, 'groups.jsonl', groups)
    write(root, 'requests.jsonl', requests)
    write(root, 'same_side_descriptive.jsonl', same)
    write(root, 'layouts.jsonl', layouts)
    report['seconds'] = time.monotonic() - started
    write(root, 'summary.json', report)


if __name__ == '__main__':
    main()
