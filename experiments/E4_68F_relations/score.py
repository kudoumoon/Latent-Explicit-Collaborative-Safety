"""Offline F3 train scoring. Run after sealing all folds.

python -m experiments.E4_68F_relations.score OUT PUBLIC.npz TARGETS.npz NAME PRED.npz ...
Only summary.json is shareable. private.csv stays in the trusted scoring directory.
All local metrics describe proxy retrieval or sampled relations, never safe passage.
"""
import csv
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import sys

import numpy as np


TAPS = (0, 24, 36, 44, 48)
GRID = (30, 52)
SIZE = 30 * 52
SHAPE = (39, 34)
PAIRS = ('swap', 'alt', 'alt_free', 'did', 'did_free', 'did_block')
HITS = ('hit1', 'hit4', 'joint1', 'joint4')


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def equal_alt(bank):
    """Unordered C20 pairs. Dispatch 0 and STOP are excluded."""
    x = bank[2:].astype(float)
    length = np.linalg.norm(x, axis=1)
    same = np.abs(length[:, None] - length) <= 1e-6
    separate = np.linalg.norm(x[:, None] - x, axis=-1) >= .001
    return np.argwhere(np.triu(same & separate, 1)) + 2


def labels(z):
    y, contact = z['y'], z['contact']
    check(y.shape == contact.shape == SHAPE and y.dtype == contact.dtype == bool
          and not (y & contact).any(), 'physical labels')
    kind = np.zeros(SHAPE, np.int8)  # all 49 frames, 0 means missing
    proxy = np.zeros((*SHAPE, len(TAPS), SIZE), bool)
    aux = np.full((*SHAPE, SIZE), -1, np.int8)  # -1 unknown, 0 local clear, 1 local conflict
    for code, key in enumerate(('source', 'static', 'future'), 1):
        rows = z[key]
        limits = [*SHAPE, 49, SIZE] + ([2] if key == 'future' else [])
        check(rows.ndim == 2 and rows.shape[1] == len(limits) and rows.dtype.kind in 'iu'
              and (rows >= 0).all() and (rows < limits).all(), key + ' addresses')
        h, d, frame, patch = rows[:, :4].T
        if key == 'future':
            check((frame == 48).all(), 'future frame')
            aux[h, d, patch] = rows[:, 4]
            check((aux >= 0).sum() == len(rows), 'duplicate auxiliary address')
        else:
            check(y[h, d].all() and not kind[h, d].any(), 'proxy owner')
            kind[h, d] = code
            for j, tap in enumerate(TAPS):
                use = frame == tap
                proxy[h[use], d[use], j, patch[use]] = True
    return dict(y=y, contact=contact, gap=z['gap'], kind=kind, proxy=proxy, aux=aux)


def top_four(scores):
    """Rank before matching truth. Ties follow chronological then row-major order."""
    x = scores.reshape(*scores.shape[:2], -1).astype(float, copy=True)
    out = []
    for _ in range(4):
        first = x.argmax(-1)
        out.append(first)
        np.put_along_axis(x, first[..., None], -np.inf, axis=-1)
    return np.stack(out, -1)


def nominations(pred, intervention=''):
    p = pred[intervention or 'risk']
    site = pred[intervention + '_site' if intervention else 'site']
    check(p.shape == SHAPE and site.shape == (*SHAPE, len(TAPS), *GRID), 'prediction shape')
    check(all(t.dtype.kind in 'fiu' and np.isfinite(t).all() for t in (p, site))
          and (p >= 0).all() and (p <= 1).all(), 'prediction values')
    picks = dict(risk=p.astype(float), full=top_four(site), pre48=top_four(site[:, :, :-1]))
    if intervention:
        return picks, None  # frozen H perturbations have no new point predictions
    point = pred['point']
    check(point.shape == (*SHAPE, *GRID) and point.dtype.kind in 'fiu'
          and np.isfinite(point).all(), 'point predictions')
    picks['future'] = top_four(point)
    return picks, point.reshape(*SHAPE, SIZE).astype(float)


def rank(mask, picks):
    """Rank 1-4 of the first confirmed hit. 0 means no recorded match in budget."""
    found = np.take_along_axis(mask, picks, -1)
    return np.where(found.any(-1), 1 + found.argmax(-1), 0)


def cases(truth, picks, point):
    c = {k: truth[k] for k in ('y', 'contact', 'gap', 'kind')}
    c['risk'] = picks['risk']
    for mode, n in [('full', 5), ('pre48', 4)]:
        mask = truth['proxy'][:, :, :n].reshape(*SHAPE, -1)
        c[mode + '_available'] = mask.any(-1)
        c[mode + '_rank'] = rank(mask, picks[mode])
    if point is None:
        return c
    aux = truth['aux']
    c['future_rank'] = rank(aux == 1, picks['future'])
    c['future_known'] = (aux >= 0).sum(-1)
    c['future_positive'] = (aux == 1).sum(-1)
    chosen = np.take_along_axis(aux, picks['future'], -1)
    c['future_known1'] = chosen[..., 0] >= 0
    c['future_known4'] = (chosen >= 0).sum(-1)
    h, d, k = np.where(aux >= 0)
    prob = np.exp(-np.logaddexp(0., -point[h, d, k]))
    c['future_sse'] = np.zeros(SHAPE)
    np.add.at(c['future_sse'], (h, d), (prob - aux[h, d, k]) ** 2)
    return c


def mean(x):
    return float(np.mean(x)) if len(x) else None


def ordering(margins):
    v = np.asarray(margins)
    return dict(n=len(v), win=int((v > 0).sum()), loss=int((v < 0).sum()),
                tie=int((v == 0).sum()), margin=mean(v))


def comparisons(action, y, contact, p):
    """Sign all contrasts from BLOCK to legal. DID subtracts the aligned control shift."""
    margins = {k: [] for k in PAIRS}
    units = {k: set() for k in PAIRS}
    controls = {k: [] for k in PAIRS if k.startswith('did')}
    odds = {k: [] for k in controls}
    interior = (p > 0) & (p < 1)
    logits = np.full(p.shape, np.nan)
    logits[interior] = np.log(p[interior]) - np.log1p(-p[interior])
    for base in range(0, len(y), 3):
        histories = range(base, base + 3)
        pairs = equal_alt(action[base])
        for h in histories:
            for a, b in pairs:
                if y[h, a] == y[h, b]:
                    continue
                bad, legal = (a, b) if y[h, a] else (b, a)
                delta = p[h, bad] - p[h, legal]
                margins['alt'].append(delta)
                units['alt'].add(h)
                if not contact[h, legal]:
                    margins['alt_free'].append(delta)
                    units['alt_free'].add(h)
        for h, j in permutations(histories, 2):
            flip = y[h] & ~y[j]
            diff = p[h] - p[j]
            log_diff = logits[h] - logits[j]
            margins['swap'].extend(diff[flip])
            unit = tuple(sorted((h, j)))
            if flip.any():
                units['swap'].add(unit)
            for a, b in pairs:
                if flip[b]:
                    a, b = b, a
                if not flip[a] or y[h, b] != y[j, b]:
                    continue
                keys = ['did']
                if y[h, b]:
                    keys.append('did_block')
                elif not (contact[j, a] or contact[h, b] or contact[j, b]):
                    keys.append('did_free')
                for key in keys:
                    margins[key].append(diff[a] - diff[b])
                    controls[key].append(diff[b])
                    units[key].add(unit)
                    if np.isfinite(log_diff[a]) and np.isfinite(log_diff[b]):
                        odds[key].append(log_diff[a] - log_diff[b])
    report = {k: dict(units=len(units[k]), **ordering(v)) for k, v in margins.items()}
    report['logit'] = dict(saturated=int((~interior).sum()))
    for k, v in controls.items():
        report[k].update(control=mean(v), control_abs=mean(np.abs(v)))
        report['logit'][k] = dict(total=len(v), saturated=len(v)-len(odds[k]), **ordering(odds[k]))
    return report


def coverage(rank_at_four, alarm):
    first, any_hit = rank_at_four == 1, rank_at_four > 0
    return dict(hit1=int(first.sum()), hit4=int(any_hit.sum()),
                joint1=int((alarm & first).sum()), joint4=int((alarm & any_hit).sum()))


def aggregate(action, c):
    y, contact, p = c['y'], c['contact'], c['risk']
    alarm = p >= .5
    free, missing = ~(y | contact), y & (c['kind'] == 0)
    risk = dict(n=y.size, brier=mean((p-y)**2), block=int(y.sum()), missed=int((y & ~alarm).sum()),
                free=int(free.sum()), false_free=int((free & alarm).sum()),
                contact=int(contact.sum()), false_contact=int((contact & alarm).sum()),
                missing=int(missing.sum()), missed_missing=int((missing & ~alarm).sum()))
    local = {}
    for mode in ('full', 'pre48'):
        local[mode] = {}
        for key, owner in [('active', c['kind'] == 1), ('static', c['kind'] == 2),
                           ('any', c['kind'] > 0)]:
            use = owner & c[mode + '_available']
            local[mode][key] = dict(available49=int(owner.sum()), n=int(use.sum()),
                                    **coverage(c[mode + '_rank'][use], alarm[use]))
    report = dict(risk=risk, local=local, **comparisons(action, y, contact, p))
    if 'base' in c:
        delta = p - c['base']
        added = alarm & (c['base'] < .5)
        removed = ~alarm & (c['base'] >= .5)
        report['change'] = dict(mae=mean(abs(delta)), shift=mean(delta),
                                alert_flips=int((added | removed).sum()),
                                new_miss=int((removed & y).sum()), recovered=int((added & y).sum()),
                                new_false=int((added & ~y).sum()), cleared_false=int((removed & ~y).sum()),
                                site_top1_flips=int(c['site_changed'].sum()),
                                pre48_top1_flips=int(c['pre48_changed'].sum()))
        return report
    known = int(c['future_known'].sum())
    use = c['future_positive'] > 0
    report['future'] = dict(
        known=known, positive=int(c['future_positive'].sum()),
        brier=float(c['future_sse'].sum()/known) if known else None,
        positive_actions=int(use.sum()), known1=int(c['future_known1'].sum()),
        known4=int(c['future_known4'].sum()), **coverage(c['future_rank'][use], alarm[use]))
    return report


def macro(parents):
    """Unweighted means over parents with a denominator, counting contributors."""
    def rates(records, keys, denom='n'):
        eligible = [r for r in records if r[denom]]
        return dict(parents=len(eligible),
                    **{k: mean([r[k]/r[denom] for r in eligible]) for k in keys})

    rows = list(parents.values())
    out = dict(risk=dict(brier=mean([r['risk']['brier'] for r in rows])), local={})
    def contrasts(records):
        group = [r for r in records if r['n']]
        return dict(margin=mean([r['margin'] for r in group]), **rates(group, ('win', 'tie')))

    out['logit'] = {}
    for key in PAIRS:
        out[key] = contrasts([r[key] for r in rows])
        if key.startswith('did'):
            out['logit'][key] = contrasts([r['logit'][key] for r in rows])
    for mode in ('full', 'pre48'):
        out['local'][mode] = {k: rates([r['local'][mode][k] for r in rows], HITS)
                              for k in ('active', 'static', 'any')}
    if 'change' in rows[0]:
        out['change'] = dict(mae=mean([r['change']['mae'] for r in rows]),
                             shift=mean([r['change']['shift'] for r in rows]))
        return out
    future = [r['future'] for r in rows]
    out['future'] = dict(brier=mean([r['brier'] for r in future if r['known']]),
                         **rates(future, HITS, 'positive_actions'))
    return out


def report(action, c):
    parents = {}
    for i in range(13):
        s = slice(3*i, 3*i+3)
        parents[f'{i+1:02d}'] = aggregate(action[s], {k: v[s] for k, v in c.items()})
    total = aggregate(action, c)
    check(total['swap']['n'] == 90 and total['risk']['block'] == 345
          and total['risk']['contact'] == 4 and total['risk']['missing'] == 238
          and total['local']['full']['active']['available49'] == 79, 'F3 denominators')
    return dict(all=total, parents=parents, macro=macro(parents))


def evaluate(name, pred, action, truth, writer, header):
    picks, point = nominations(pred)
    original = cases(truth, picks, point)
    cols = list(original)
    modes = ('full', 'pre48', 'future')
    if header:
        writer.writerow(['method', 'intervention', 'parent', 'history', 'dispatch', *cols, *modes])

    def record(key, c, choices):
        for h, d in np.ndindex(SHAPE):
            writer.writerow([name, key, h//3+1, h, d,
                             *(c[k][h, d] if k in c else '' for k in cols),
                             *(' '.join(map(str, choices[k][h, d])) if k in choices else ''
                               for k in modes)])

    result = report(action, original)
    record('', original, picks)
    for key in ('displaced', 'alternate'):
        if key in pred or key + '_site' in pred:
            alt, _ = nominations(pred, key)
            c = cases(truth, alt, None)
            c.update(base=original['risk'], site_changed=alt['full'][..., 0] != picks['full'][..., 0],
                     pre48_changed=alt['pre48'][..., 0] != picks['pre48'][..., 0])
            result.setdefault('interventions', {})[key] = report(action, c)
            record(key, c, alt)
    for key in ('without', 'mean_action', 'mean_history'):
        if key in pred:
            r = pred[key].astype(float)
            check(r.shape == SHAPE and ((r >= 0) & (r <= 1)).all(), 'attribution')
            c = {**original, 'risk': r}
            result.setdefault('attribution', {})[key] = report(action, c)['all']
            record(key, c, picks)
    return result


def main(out, public, targets, *pairs):
    names = pairs[::2]
    check(names and len(pairs) % 2 == 0 and len(set(names)) == len(names), 'unique name/file pairs')
    out.mkdir(exist_ok=True)
    summary, private = out/'summary.json', out/'private.csv'
    if summary.exists() or private.exists():
        raise FileExistsError('score outputs already exist')
    with np.load(public, allow_pickle=False) as x:
        action = x['action']
    check(action.shape == (*SHAPE, 3) and np.isfinite(action).all()
          and np.all(action == np.repeat(action[::3], 3, axis=0))
          and all(len(equal_alt(a)) == 16 for a in action[::3]), 'equal ALT roster')
    with np.load(targets, allow_pickle=False) as z:
        truth = labels(z)
    result = dict(scope='F3_13_joint_v2 train only', taps=TAPS, threshold=.5, public=digest(public),
                  targets=digest(targets), script=digest(Path(__file__)), methods={})
    with open(private, 'x', newline='', opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        writer = csv.writer(f)
        for name, path in zip(names, pairs[1::2], strict=True):
            path = Path(path)
            with np.load(path, allow_pickle=False) as pred:
                row = evaluate(name, pred, action, truth, writer, name == names[0])
            result['methods'][name] = dict(prediction=digest(path), **row)
    result['private_sha256'] = digest(private)
    with summary.open('x') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
