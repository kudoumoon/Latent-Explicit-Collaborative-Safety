"""M3 post hoc, within-component dose by HY contrasts of sealed train-side predictions.

python -B -m experiments.E4_68M_relations.dose_interaction OUT SCORE
OUT/dependencies contains the launcher's sha256sum of SCORE/done.json.
Only done.json is shareable. Component numerators and denominators stay private.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest, mean
from experiments.E4_68G_relations.feedback import seal
from . import wide_score as ws


ARMS = ('geometry', 'bound')
DOSES = ('core', 'remote', 'all')
LEVELS = ws.METHODS


def receipt(out, folder):
    manifest = folder/'done.json'
    pins = [line.split(None, 1) for line in (out/'dependencies').read_text().splitlines()]
    pin = digest(manifest)
    check([value for value, path in pins if Path(path) == manifest] == [pin], 'score receipt')
    meta = json.loads(manifest.read_bytes())
    check(meta['script'] == digest(Path(ws.__file__)) and meta['order_m'] == ws.ORDER
          and meta['dataset'] == ws.wide.DATA and meta['group'] == ws.wide.GROUP
          and meta['target'] == ws.TARGET and meta['seeds'] == list(ws.SEEDS)
          and meta['doses'] == list(DOSES) and meta['steps'] == ws.wide.STEPS
          and meta['threshold'] == .5, 'score edition')
    check(digest(folder/'cases.npz') == meta['files']['cases.npz'], 'case hash')
    return pin, meta


def risks(cases):
    # Last prediction per dose uses mean probability, not mean alarms or mean losses.
    p = np.array([[[cases[f'{arm}_{dose}_{seed}_risk'] for seed in LEVELS]
                   for dose in DOSES] for arm in ARMS])
    check(p.shape == (2, 3, 4, *ws.SHAPE) and p.dtype.kind == 'f'
          and ((p >= 0) & (p <= 1)).all(), 'risk array')
    average = np.mean(p[:, :, :-1], axis=2, dtype=float).astype(np.float32)
    check(np.array_equal(average, p[:, :, -1]), 'seed mean')
    return p.astype(float, copy=False)


def outcomes(labels, p):
    """Recompute matched quantities from each arm. Tied ranks are never wins."""
    y, contact = labels['y'], labels['contact']
    check(y.shape == contact.shape == p.shape[-2:] and y.dtype == contact.dtype == bool
          and not (y & contact).any(), 'physical labels')
    alarm = p >= .5
    h, a = np.indices(y.shape)
    loss = (p - y)**2
    values = dict(brier=(h.ravel(), loss.reshape(*loss.shape[:-2], -1)),
                  original_brier=(h[:, 0], loss[..., 0]))
    for name, mask, error in [('miss', y, ~alarm), ('false_free', ~(y | contact), alarm),
                              ('false_contact', contact, alarm)]:
        for prefix, use in [('', mask), ('original_', mask & (a == 0))]:
            values[prefix+name] = h[use], error[..., use]
    for name in ('swap', 'alt'):
        pair = labels[name]
        check(pair.ndim == 2 and pair.shape[1] == 4 and pair.dtype.kind in 'iu'
              and (pair >= 0).all() and (pair < [*y.shape, *y.shape]).all()
              and len(np.unique(pair, axis=0)) == len(pair), 'comparison rows')
        i, a, j, b = pair.T
        check(y[i, a].all() and not y[j, b].any()
              and all(np.array_equal(labels[k][i], labels[k][j])
                      for k in ('group', 'family', 'component')), 'unmatched comparison')
        if name == 'swap':
            check((a == b).all() and (i != j).all(), 'swap action')
        else:
            check((i == j).all() and (a != b).all() and (pair[:, (1, 3)] >= 2).all(), 'ALT pair')
        values[name+'_win'] = i, p[..., i, a] > p[..., j, b]
        values[name+'_both'] = i, alarm[..., i, a] & ~alarm[..., j, b]
    return values


def component_sums(panel, component, history, values):
    """Last axis is an anonymous component position within this panel, including empty cells."""
    owners = np.unique(component[panel])
    selected = panel[history]
    n = np.empty(len(owners), dtype=int)
    sums = np.empty((*values.shape[:-1], len(owners)), dtype=float)
    for k, owner in enumerate(owners):
        keep = selected & (component[history] == owner)
        n[k] = keep.sum()
        sums[..., k] = values[..., keep].sum(axis=-1, dtype=float)
    return n, sums


def verify(meta, panel, metric, n, sums):
    """Cross-check every replayed arm against the previous aggregate score."""
    # The original-action Brier is new. Its support must equal the panel's history count.
    if metric == 'original_brier':
        check(n.sum() == meta['roster'][panel]['histories'], 'original support')
        return
    supported = n > 0
    check(meta['denominators'][panel][metric] ==
          dict(n=int(n.sum()), components=int(supported.sum())), 'denominator replay')
    for i, arm in enumerate(ARMS):
        for j, dose in enumerate(DOSES):
            for k, seed in enumerate(LEVELS):
                source = meta['scores'][arm][dose][seed][panel]
                total = sums[i, j, k]
                micro = source['micro'][metric]
                if metric == 'brier' and not supported.any():
                    check(micro is None, 'undefined Brier')
                else:
                    actual = total.sum()/n.sum() if metric == 'brier' else total.sum()
                    check(abs(actual-micro) < 1e-12, 'micro replay '+metric)
                macro = source['macro'][metric]
                if supported.any():
                    average = (total[supported]/n[supported]).mean()
                    check(abs(average-macro) < 1e-12, 'macro replay '+metric)
                else:
                    check(macro is None, 'undefined macro')


def contrast(n, sums, dose, level):
    """Difference before division keeps equal count changes exactly tied."""
    selected = n > 0
    changes = (sums[:, dose, level] - sums[:, 0, level])[:, selected]
    geometry, bound = changes/n[selected]
    delta = (changes[1]-changes[0])/n[selected]
    return dict(geometry=mean(geometry), bound=mean(bound), interaction=mean(delta),
                negative=int((delta < 0).sum()), zero=int((delta == 0).sum()),
                positive=int((delta > 0).sum()))


def analyze(meta, labels, p):
    values = outcomes(labels, p)
    table, denominators, private = {}, {}, {}
    for panel, mask in ws.panels(labels).items():
        summaries = table[panel] = {d: {seed: {} for seed in LEVELS} for d in DOSES[1:]}
        denominators[panel] = {}
        for metric, (history, rows) in values.items():
            n, sums = component_sums(mask, labels['component'], history, rows)
            verify(meta, panel, metric, n, sums)
            denominators[panel][metric] = dict(n=int(n.sum()), components=int((n > 0).sum()))
            private[f'{panel}_{metric}_n'] = n
            private[f'{panel}_{metric}_sum'] = sums
            for j, dose in enumerate(DOSES[1:], 1):
                for k, seed in enumerate(LEVELS):
                    summaries[dose][seed][metric] = contrast(n, sums, j, k)
    return table, denominators, private


def main(out, folder):
    pin, meta = receipt(out, folder)
    with np.load(folder/'cases.npz') as cases:
        labels = {k: cases[k] for k in (*ws.partition.COLUMNS, 'fold', 'linked',
                                        'y', 'contact', 'swap', 'alt')}
        p = risks(cases)
    fold, linked, _ = ws.partition.design(labels)
    check(np.array_equal(fold, labels['fold']) and np.array_equal(linked, labels['linked'])
          and (labels['family'] == 1).sum() == 33, 'partition replay')
    table, denominators, private = analyze(meta, labels, p)
    dest = out/'components.npz'
    with open(dest, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as fp:
        np.savez_compressed(fp, **private)
    seal(out, scope='Post hoc HSSD Diverse train-only grouped predictions. No independent test.',
         score=pin, cases=meta['files']['cases.npz'], script=digest(Path(__file__)),
         arms=ARMS, doses=DOSES, levels=LEVELS, threshold=.5, roster=meta['roster'],
         definition='Each arm reports dose minus core. Interaction is bound change minus geometry '
                    'change. Each supported connected component has equal weight. Negative, zero '
                    'and positive count component interactions. Empty cells have null estimates.',
         interpretation='Lower Brier and error rates are better. Higher win and both rates are better. '
                        'Original uses dispatch 0. Mean uses seed-averaged probabilities before scoring.',
         limits='Expansion changes event mix and repetition. Rotation and unavailable motion support '
                'coincide in all 33 F1 histories. These contrasts cannot isolate their causal effects.',
         private_axes='Numerators by arm, dose, level, anonymous component. Counts by component.',
         denominators=denominators, results=table, files={dest.name: digest(dest)})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
