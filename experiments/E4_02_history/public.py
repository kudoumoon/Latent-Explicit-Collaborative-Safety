"""Verify public counts and action effects without private features. Optionally plot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .analyze import LAYERS, SEEDS, SHAPES, TARGETS, WORLDS, check


def verify(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    for name in ('events', 'explicit'):
        raw = (folder / (name + '.jsonl')).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == summary['audit'][name + '_sha256'], name)
    with (folder / 'probes.csv').open() as f:
        rows = list(csv.DictReader(f))
    preds = {(int(r['seed']), r['feature']): [r['pred_' + w] for w in WORLDS] for r in rows}
    check(len(preds) == len(rows) == len(SEEDS)*len(SHAPES), 'size')
    for name in SHAPES:
        actual = [preds[i, name] for i in SEEDS]
        truth = summary['probes'][name]
        cm = [[col.count(c) for c in WORLDS] for col in zip(*actual)]
        check(cm == truth['confusion_OLR'] and np.trace(cm) == truth['correct'], name)
        paired = [float(r['paired_LR']) for r in rows if r['feature'] == name]
        check(np.mean(paired) == truth['paired_LR'], name)
    geometry = {(r['seed'], r['world']): r for r in
                map(json.loads, (folder / 'explicit.jsonl').read_text().splitlines())}
    check(len(geometry) == 36, 'geometry')
    for name, expected in summary['risk'].items():
        counts = Counter()
        for (i, w), case in geometry.items():
            for side in ('left', 'right'):
                label = case['truth'][side]['state']
                if name in ('v1', 'v3', 'dense'):
                    flag = case[name][side]['decision']
                else:
                    key = name.replace('query', side)
                    flag = 'FLAG' if preds[i, key][WORLDS.index(w)] == side[0].upper() else 'UNFLAGGED'
                counts[label, flag] += 1
        for label, data in expected.items():
            for flag, n in data.items():
                if flag != 'n':
                    check(counts[label, flag] == n, (name, label, flag))
    queries = {(r['seed'], r['world'], r['side']): r['delta'] for r in
               map(json.loads, (folder / 'events.jsonl').read_text().splitlines()) if r.get('stage') == 'query'}
    check(len(queries) == 72, 'queries')
    effects = {}
    for layer in TARGETS:
        def distance(seed, w, side):
            x = queries[seed, w, side][layer]
            return 2*x['diff']/(x['na']+x['nb'])
        effects[layer] = np.array([sum(sign*(distance(i, w, 'left') - distance(i, w, 'right'))
                                       for w, sign in [('L', 1), ('R', -1)])/2 for i in SEEDS])
    effects['primary'] = (effects['27'] + effects['33'])/2
    draws = np.random.default_rng(402).integers(12, size=(10000, 12))
    for k, values in effects.items():
        logged = summary['effects'][k]
        np.testing.assert_allclose(values, [logged['per_seed_S'][str(i)] for i in SEEDS], atol=1e-14)
        np.testing.assert_allclose(np.mean(values), logged['S']['mean'], atol=1e-14)
        np.testing.assert_allclose(np.percentile(values[draws].mean(1), [2.5, 97.5]),
                                   logged['S']['ci95'], atol=1e-14)
    return summary


def chart(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    check(not output.exists(), 'refuse overwrite')
    blue, gold, ink = '#14607E', '#B6541F', '#192D3C'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'font.size': 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.65), layout='constrained')
    fig.suptitle('E4.02    /    Off-screen partitions in 12 paired rooms', x=.02, ha='left',
                 fontsize=16, weight='bold')
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.grid(axis='y', color='#DBE2E6', linewidth=.7)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6)
    ax.set_title('A    Where is the side readable?', loc='left', pad=13, weight='bold', fontsize=12)
    ax.set_ylabel('Correct out of 36 held-layout predictions')
    ax.set_xticks(range(6), [f'B{i}' for i in LAYERS])
    ax.set_ylim(-1, 39)
    ax.set_yticks([0, 6, 12, 18, 24, 30, 36])
    acc = lambda key: summary['probes'][key]['correct']
    for key, label, color, style in [('rgb', 'History RGB', '#515F69', '--'),
                                     ('vae', 'History VAE', '#768651', ':')]:
        ax.axhline(acc(key), color=color, ls=style, lw=2, label=f'{label} ({acc(key)})')
    for j, (key, label, color, marker) in enumerate([('write', 'Write', blue, 'o'),
                                                      ('left', 'Left query', gold, '^'),
                                                      ('right', 'Right query', '#764C8C', 's')]):
        ax.scatter(np.arange(6)+(j-1)*.16, [acc(f'{key}_{i}') for i in LAYERS],
                   color=color, marker=marker, label=label, zorder=4)
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.12), ncol=3, frameon=False, fontsize=8)
    bx.set_title('B    Does moving toward it matter?', loc='left', pad=13, weight='bold', fontsize=12)
    bx.axhline(0, color=ink, lw=.9)
    bx.set_xticks(range(7), [f'B{i}' for i in LAYERS]+['Out'])
    bx.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    bx.set_ylabel('Same-side change minus opposite-side change')
    for i, k in enumerate(TARGETS):
        s = summary['effects'][k]
        v = list(s['per_seed_S'].values())
        bx.scatter(i+np.linspace(-.15,.15,len(v)), v, s=12, color=blue, alpha=.45,
                   label='Room' if i == 0 else None)
        bx.plot([i,i], s['S']['ci95'], lw=2, color=gold)
        bx.scatter(i, s['S']['mean'], marker='D', color=gold, s=25,
                   label='Mean and 95% bootstrap interval' if i == 0 else None)
    bx.legend(loc='upper center', bbox_to_anchor=(.5,-.12), ncol=2, frameon=False, fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--plot', type=Path)
    args = cli.parse_args()
    result = verify(args.folder)
    if args.plot:
        chart(result, args.plot)
    print('Verified public counts and logged actions. Raw feature extraction requires private inputs.')
