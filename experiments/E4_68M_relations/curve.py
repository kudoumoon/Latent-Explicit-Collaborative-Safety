"""M1. F3 train-only scale curve from three sealed banks.

python -m experiments.E4_68M_relations.curve OUT M68SCALE1 L68NEST1 K68FIELD2 TARGETS.npz
Only done.json may be shared. Private risk arrays have axes history, unseen
training subset, seed (mean last), dispatch. subset gives the source file index.
"""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.relook import ORDER, PIN
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.compare import PUBLIC, SCOPE, TARGET
from experiments.E4_68G_relations.feedback import seal


PINS = {
    'm68scale1': 'fa19bb55b4fc6d9d2f8be03797f50aff93b7757dedcf7d2f7528c2df2a529a7f',
    'l68nest1': '3d1a40928a079d4814fb99fc8b923d1810fcd486716ca04c01759574e73baa4b',
    'k68field2': '052ed07cafdd5c79f1a883fa5a91f68441a16622e725793f5e48d49972cbe200',
}
SEEDS = (6801, 6802, 6803)
METHODS = ('6801', '6802', '6803', 'mean')
PREFIX = {1: 'predict', 2: 'inner', 3: 'field'}
KEYS = {1: {'test', 'risk', 'site'}, 2: {'risk', 'site', 'vote', 'pair', 'pooled'},
        3: {'risk', 'site', 'vote', 'pair'}}
FOLD = np.arange(39)//3 % 4


def splits(n):
    """M indexes the training fold. L and K index omitted folds."""
    folds = range(4)
    if n == 1:
        return [(k,) for k in folds]
    return [tuple(k for k in folds if k not in omit) for omit in combinations(folds, 4-n)]


def receipts(folders):
    banks = []
    for n, (folder, pin) in enumerate(zip(folders, PINS.values(), strict=True), 1):
        path = folder/'done.json'
        check(digest(path) == pin, 'bank seal '+str(n))
        data = json.loads(path.read_bytes())
        check(data['pin'] == PIN and data['order'] == ORDER and data['public'] == PUBLIC,
              'F3 input edition')
        prefix = PREFIX[n]+'_'
        check({k for k in data['files'] if k.startswith(prefix)} ==
              {f'{prefix}{j}_{s}.npz' for j in range(len(splits(n))) for s in SEEDS},
              'prediction roster')
        banks.append(data)
    one, two, three = banks
    check(one['capture'] == two['capture'] == three['capture'] and two['field'] == PINS['k68field2']
          and one['target'] == two['target'] == TARGET and one['link'] == two['link']
          and one['replies'] == two['replies'] and one['seeds'] == two['seeds'] == list(SEEDS)
          and one['epochs'] == two['epochs'] == 10, 'training identity')
    check(two['splits'] == [dict(exclude=[k for k in range(4) if k not in train],
                                 train=np.flatnonzero(np.isin(FOLD, train)).tolist())
                            for train in splits(2)], 'nested split')
    check(three['audit'] == [dict(fold=k, seed=s, test=np.flatnonzero(FOLD == k).tolist(),
                                  risk=0., site=0.) for k in range(4) for s in SEEDS],
          'G4 replay')
    return banks


def read(path, pin, n, test):
    check(digest(path) == pin, 'prediction hash '+path.name)
    with np.load(path, allow_pickle=False) as data:
        check(sorted(data.files) == sorted(KEYS[n]), 'prediction keys')
        if n == 1:
            ids = data['test']
            check(ids.dtype.kind in 'iu' and np.array_equal(ids, test), 'single fold test order')
        risk = data['risk']
        rows = len(test) if n == 1 else len(FOLD)
        check(risk.shape == (rows, 34) and risk.dtype.kind == 'f'
              and ((risk >= 0) & (risk <= 1)).all(), 'risk values')
        if n == 2:
            # L only retained four measured tiles. They cannot rank the full grid.
            return risk[test], None
        site = data['site']
        check(site.shape == (rows, 34, len(score.TAPS)*score.SIZE)
              and site.dtype.kind == 'f' and np.isfinite(site).all(), 'site scores')
        return (risk, site) if n == 1 else (risk[test], site[test])


def nominate(predictions):
    """Match G4's float64 accumulation and float32 export before ranking."""
    risks, picks = [], []
    for risk, site in predictions:
        risks.append(risk)
        if site is not None:
            picks.append(score.top_four(site))
            if len(picks) == 1:
                total = site.astype(float)
            else:
                total += site
    check(len(risks) == len(SEEDS) and len(picks) in (0, len(SEEDS)), 'seed coverage')
    risks.append(np.mean(risks, axis=0, dtype=float).astype(np.float32))
    result = dict(risk=np.stack(risks, axis=1).astype(float))
    if picks:
        picks.append(score.top_four((total/len(SEEDS)).astype(np.float32)))
        result['picks'] = np.stack(picks, axis=1)
    return result


def collect(folder, files, n):
    reps = 1 if n == 3 else 3
    seen = np.zeros(len(FOLD), int)
    shape = (len(FOLD), reps, len(METHODS), 34)
    data = dict(subset=np.empty(shape[:2], int), risk=np.empty(shape))
    if n != 2:
        data['picks'] = np.empty((*shape, 4), int)
    for j, train in enumerate(splits(n)):
        test = np.flatnonzero(~np.isin(FOLD, train))
        names = [f'{PREFIX[n]}_{j}_{seed}.npz' for seed in SEEDS]
        predictions = nominate(read(folder/name, files[name], n, test) for name in names)
        check(predictions.keys() == data.keys()-{'subset'}, 'localization coverage')
        slot = seen[test]
        data['subset'][test, slot] = j
        for key, value in predictions.items():
            data[key][test, slot] = value
        seen[test] += 1
    check((seen == reps).all(), 'unseen model coverage')
    return data


def evaluate(data, truth):
    """Score each unseen fit separately, then average losses for each candidate."""
    y, contact = truth['y'], truth['contact']
    alarm = data['risk'] >= .5
    block, touch = y[:, None, None], contact[:, None, None]
    data.update(alarm=alarm, brier=(data['risk']-block)**2, missed=block & ~alarm,
                false_free=~(block | touch) & alarm, false_contact=touch & alarm)
    metrics = ['brier', 'missed', 'false_free', 'false_contact']
    if 'picks' in data:
        proxy = truth['proxy'].reshape(*y.shape, -1)
        active = (truth['kind'] == 1) & proxy.any(-1)
        rank = score.rank(proxy[:, None, None], data['picks'])
        hit = active[:, None, None] & (rank > 0)
        data.update(rank=rank, hit4=hit, joint4=hit & alarm)
        metrics += ['hit4', 'joint4']
    losses = {k: data[k].mean(axis=1) for k in metrics}
    results = {}
    for i, name in enumerate(METHODS):
        def summary(rows):
            return {k: float(v[rows, i].mean() if k == 'brier' else v[rows, i].sum())
                    for k, v in losses.items()}
        results[name] = dict(**summary(slice(None)),
                             parents=[summary(slice(j, j+3)) for j in range(0, len(y), 3)])
    return results


def main(out, first, second, third, target):
    folders = (first, second, third)
    banks = receipts(folders)
    check(digest(target) == TARGET, 'F3 targets')
    predictions = [collect(folder, bank['files'], n)
                   for n, (folder, bank) in enumerate(zip(folders, banks, strict=True), 1)]
    with np.load(target, allow_pickle=False) as z:
        truth = score.labels(z)
    available = truth['proxy'].any((-1, -2))
    active = truth['kind'] == 1
    y, contact = truth['y'], truth['contact']
    check([y.sum(), contact.sum(), active.sum(), (active & available).sum()] ==
          [345, 4, 79, 78], 'F3 denominators')
    cases = dict(y=y, contact=contact, kind=truth['kind'], available=available)
    results = {}
    for n, data in enumerate(predictions, 1):
        results[str(n)] = dict(train_folds=splits(n), subsets_per_history=data['subset'].shape[1],
                               full_localization=n != 2, scores=evaluate(data, truth))
        cases.update({f'n{n}_{k}': v for k, v in data.items()})
    out.mkdir(exist_ok=True, parents=True)
    private = out/'private.npz'
    with open(private, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        np.savez_compressed(stream, **cases)
    seal(out, scope=SCOPE, inputs=PINS, target=TARGET, public=PUBLIC, script=digest(Path(__file__)),
         threshold=.5, seeds=SEEDS, methods=METHODS, taps=score.TAPS,
         denominators=dict(n=y.size, block=345, free=977, contact=4, active49=79, active=78),
         averaging='Equal per-candidate loss over unseen subsets. Mean ensembles seeds within subset.',
         localization='Active first-touch proxy at five taps. joint4 also requires an alarm.',
         results=results, files={private.name: digest(private)})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
