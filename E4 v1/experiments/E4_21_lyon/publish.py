"""Export only anonymous geometric diagnostics and keep rejected denominators."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from . import audit


def publish(root, dest):
    meta = json.loads((root/'sources.json').read_text())
    audit.check(audit.aggregate(root) == json.loads((root/'summary.json').read_text()), 'recount')
    sites = [k for k in audit.MD5 if k.endswith('_trajs.txt')]
    buckets = {True: [], False: []}
    rows = []
    for i, site in enumerate(sites):
        aligned = meta[site]['source']['aligned']
        cases = audit.records(root/f'site_{i:02d}.jsonl')
        buckets[aligned].extend(cases)
        for j, r in enumerate(cases):
            if r['truth'] not in ('PF', 'FP'):
                continue
            risk, joint, angular = audit.margins(r)
            rows.append(dict(site=i, row=j, aligned=aligned, strict=min(r['cone']) > .2,
                             risk_margin=risk, margin=joint, angular_margin=angular, **r))
    by_group = {}
    for ok, items in buckets.items():
        selected = [site for site in sites if meta[site]['source']['aligned'] == ok]
        by_group['aligned' if ok else 'failed'] = dict(
            sites=selected, eligibility=sum((Counter(meta[k]['eligibility']) for k in selected), Counter()),
            people=sum(meta[k]['source']['people'] for k in selected),
            strict_ids=sum((Counter(meta[k]['distinct']['strict']) for k in selected), Counter()),
            stats=audit.summary(items))
    with (dest/'mixed.jsonl').open('x') as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False, separators=(',', ':')), file=f)
    with (dest/'direction_check.json').open('x') as f:
        print(json.dumps(by_group, allow_nan=False, indent=2), file=f)


def plot(root):
    import matplotlib.pyplot as plt
    groups = json.loads((root/'direction_check.json').read_text())
    rows = audit.records(root/'mixed.jsonl')
    s = groups['aligned']['stats']
    eligible = [r for r in rows if r['aligned']]
    strict = [r for r in eligible if r['strict']]
    audit.check(len(strict) == s['strict'] and len(eligible) == s['mixed'], 'counts')
    ink, teal, rust, faded = '#18304a', '#00797f', '#bb522c', '#7b90a2'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 14})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.2), layout='constrained',
                                gridspec_kw={'width_ratios': [.91, 1.25]})
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=5)
    ax.set_title('A   Does the target stay out of view?', weight='bold', loc='left')
    ax.set_xlabel('Pairs with opposite outcomes')
    ax.grid(axis='x', color='#e0e9ee')
    ax.set_yticks([])
    for j, (key, label) in enumerate([('current', 'At decision time'), ('endpoints', 'At both endpoints'),
                                     ('to_contact', 'Through first touch'), ('strict', 'Across both full paths')]):
        y = 3-j
        n = s[key]
        ax.barh(y, n, color=teal if key == 'strict' else faded, height=.43)
        ax.text(0, y+.30, label, va='bottom')
        ax.text(n-1, y, str(n), ha='right', va='center', weight='bold', color='white')
    ax.set_ylim(-.4, 3.85)
    bx.set_title('B   Joint position tolerance', weight='bold', loc='left')
    x = np.sort([r['margin']*100 for r in strict])
    t = np.arange(1, len(x)+1)
    bx.grid(axis='y', color='#e0e9ee')
    bx.scatter(t, x, s=20, color=teal, zorder=3)
    bx.axhline(9.95, color=rust, ls='--', lw=1.2)
    bx.axhline(np.median(x), color=ink, ls=':', lw=1.2)
    bx.text(1., 10.26, 'Geometric ceiling   9.95 cm', color=rust)
    bx.text(1., np.median(x)+.55, f'Median   {np.median(x):.2f} cm', color=ink)
    bx.set_ylim(-.3, 11.6)
    bx.set_xlim(-.4, len(x)+1.35)
    bx.set_ylabel('Supremum (cm)')
    bx.set_xlabel('Full-path pairs ranked by tolerance')
    with (root/'tolerance.png').open('xb') as handle:
        fig.savefig(handle, format='png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    source, folder = map(Path, sys.argv[1:])
    publish(source, folder)
    plot(folder)
