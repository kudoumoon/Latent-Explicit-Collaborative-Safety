"""Post-selection scoring of same-action changes. Never select a query using this code."""
import json
from pathlib import Path
import sys

import numpy as np

from .feedback import SHAPE, digest, seal
from .paired_update import evaluate
from .tickets import confirm
from .posterior import METHODS, private_csv, validate, update
from experiments.E4_68F_relations import relook as f


TARGETS = '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333'
REPLIES = 'b9ecdedd6447af9be123d4eb55e8d901ce2ded1e0a41ad30920585c17147008d'
PRIOR = '0444f1981eec2c66bdb122740f4b228f934872205b52eb605eef925ce37312ee'


def opportunities(y, code):
    """Exact empirical identifiability if given group ID and the entire reply map.

    Two unlike-label pairs per changed triple. A single common patch need not
    distinguish both pairs, even if their full maps differ.
    """
    f.check(y.ndim == 2 and y.dtype == bool and y.size and len(y) % 3 == 0
            and code.ndim == 3 and code.shape[:2] == y.shape and code.shape[2] > 0
            and code.dtype.kind in 'iub', 'group and map shape')
    yy = y.reshape(-1, 3, y.shape[1])
    maps = code.reshape(-1, 3, *code.shape[1:])
    changed = yy.any(1) & ~yy.all(1)
    varies = (maps[:, 1:] != maps[:, :1]).any((1, 3))
    rows = []
    counts = [0, 0, 0]
    common = 0
    for g, d in np.argwhere(changed).tolist():
        label = yy[g, :, d]
        pair = np.argwhere(label[:, None] & ~label[None, :])
        diff = maps[g, pair[:, 0], d] != maps[g, pair[:, 1], d]
        n = int(diff.any(1).sum())
        counts[n] += 1
        both = int(diff.all(0).sum())
        common += int(both > 0)
        for (i, j), mask in zip(pair.tolist(), diff, strict=True):
            rows.append(dict(parent=g, d=d, block_h=3*g+i, legal_h=3*g+j,
                             distinct=int(mask.sum()), shared_separator_count=both))
    n0, n1, n2 = counts
    u = int(changed.sum())*3
    f.check(n1+n2 == int((changed & varies).sum()) and
            n1+2*n2 == sum(r['distinct'] > 0 for r in rows), 'map accounting')
    return dict(groups=changed.size, variable=int(varies.sum()), flipped=u//3,
                intersection=n1+n2, unlike_pairs=len(rows), different_pairs=n1+2*n2,
                group_bins=counts, both_single_address=common, oracle_errors=n0+n1,
                oracle_brier=(2*n0/3+n1/2)/u if u else None), rows


def read_train(target, replies):
    f.check(digest(target) == TARGETS and digest(replies) == REPLIES, 'F3 edition')
    with np.load(target, allow_pickle=False) as t, np.load(replies, allow_pickle=False) as b:
        y, hit, refute, gap = t['y'], b['hit'], b['refute'], b['gap']
    f.check(y.shape == SHAPE[:2] and y.sum() == 345 and
            all(a.dtype == bool and a.shape == SHAPE for a in (hit, refute, gap)), 'F3 roster')
    return y, hit.astype(np.uint8)+2*refute.astype(np.uint8), gap


def atlas(out, target, replies):
    y, code, gap = read_train(target, replies)
    # Same fixed draw already evaluated in F. No new purchase, no policy optimization.
    uniform = np.random.default_rng(f.SEED).choice(f.PATCHES, f.FEE, replace=False)
    scopes = {'hit': code % 2, 'reply': code, 'reply_with_gap': code+4*gap,
              'uniform': code[:, :, uniform]}
    stats, rows = {}, []
    for name, data in scopes.items():
        stats[name], detail = opportunities(y, data)
        rows.extend(dict(scope=name, **r) for r in detail)
    f.check(stats['hit']['variable'] == 0 and stats['reply']['variable'] == 55 and
            stats['reply']['flipped'] == 45 and 12 <= stats['uniform']['different_pairs'] <= 21,
            'receipt disagreement')
    mask = np.ptp(y.astype(int).reshape(13, 3, 34), axis=1).repeat(3, 0).astype(bool)
    refuted = (scopes['uniform'] >= 2).any(2)
    f.check((refuted & mask & ~y).sum() == 12 and not (refuted & mask & y).any(),
            'F uniform cross-check')
    file = out/'support.csv'
    private_csv(file, rows)
    seal(out, targets=TARGETS, replies=REPLIES, files={file.name: digest(file)}, support=stats,
         scope='F3 train post-hoc map identifiability only. No ticket selection or action.')


def paid_arrays(rows, p, like, code):
    n, a = p.shape
    f.check([(int(r['h']), int(r['d'])) for r in rows] == list(np.ndindex(n, a)), 'ticket order')
    def field(name, kind):
        return np.asarray([r[name] for r in rows], dtype=kind).reshape(n, a)
    address = field('patch', int)
    answer = field('response', int)
    h, d = np.indices(p.shape)
    f.check(((address >= 0) & (address < code.shape[-1])).all() and
            np.array_equal(code[h, d, address], answer), 'unverified paid reply')
    likelihood = like[h, d, address]
    post = field('posterior', float)
    check_post = update(p.ravel(), likelihood.reshape(-1, 2, 4), answer.ravel()).reshape(n, a)
    f.check(np.array_equal(p, field('prior', float)) and np.allclose(
        post, check_post, atol=1.e-12, rtol=0.), 'update replay mismatch')
    return address, answer, likelihood, post


def paid(out, target, replies, prior, prediction, run):
    """Read sealed G6 estimates. Check actual purchased replies before any paired contrasts."""
    y, code, gap = read_train(target, replies)
    receipt = json.loads((run/'done.json').read_bytes())
    updates = run/'updates.csv'
    f.check(receipt['predictions'] == digest(prediction) and receipt['targets'] == TARGETS
            and receipt['replies'] == REPLIES and receipt['files'][updates.name] == digest(updates)
            and digest(prior) == PRIOR, 'receipt identity')
    with np.load(prediction, allow_pickle=False) as archive, np.load(prior, allow_pickle=False) as base:
        p, like = archive['risk'].astype(float), archive['like'].astype(float)
        validate(p, like)
        f.check(np.array_equal(base['risk'], p), 'common risk prior')
    records, _ = confirm(run, receipt, prediction.stem, p, like, code, gap)
    results, detail = {}, []
    for method in METHODS:
        results[method] = {}
        for stage in ('first', 'one_of_four'):
            rows = [r for r in records if r['method'] == method and r['stage'] == stage]
            f.check(all(int(r['rank']) == 1 if stage == 'first' else int(r['use']) == 1
                        for r in rows), 'preselected response')
            address, answer, local, post = paid_arrays(rows, p, like, code)
            summary, pairs = evaluate(y, address, answer, local, p, post)
            f.check(len(pairs) == 90 and summary['all']['prior']['brier_n'] == 135, 'paired count')
            if stage == 'first':
                f.check((address == address[:, :1]).all(), 'unshared first ticket')
            results[method][stage] = summary
            detail.extend(dict(method=method, stage=stage, **r) for r in pairs)
    file = out/'paired.csv'
    private_csv(file, detail)
    seal(out, targets=TARGETS, replies=REPLIES, prior=PRIOR, predictions=digest(prediction),
         purchase=digest(run/'done.json'), files={file.name: digest(file)}, results=results,
         scope='F3 train post-selection reply exchange. Same address only. No extra purchase.')


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    {'atlas': atlas, 'paid': paid}[mode](*map(Path, args))
