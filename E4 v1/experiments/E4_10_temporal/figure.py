"""The paired contrasts use common layout resamples throughout."""
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    s = json.loads((root/'summary.json').read_text())['effects']['primary']
    with (root/'contrasts.csv').open() as f:
        pairs = [r for r in csv.DictReader(f) if r['layer'] == 'primary' and r['wall'] == 'both']
    if len(pairs) != 12:
        raise ValueError('expected all layouts')
    ink = '#182f48'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 14})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1), layout='constrained')
    for ax in (a, b):
        ax.set_xticks(range(4), ['Neither', 'K/V', 'Latent', 'Both'])
        ax.set_xlim(-.4, 3.4)
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel('Final position replaced with empty-room values', labelpad=12)
        ax.grid(axis='y', color='#e5ebee')
        ax.set_axisbelow(True)
        ax.axhline(0, color='#8495a1', lw=1)
    a.set_title('A    Response along the natural direction', loc='left', weight='bold')
    a.set_ylabel('Same-side contrast × 1,000')
    for r in pairs:
        a.plot([float(r['H_'+c])*1000 for c in 'WKZB'], color='#c4cfd8', lw=1.1, marker='o', ms=3)
    a.plot([s['both']['H_'+c]['mean']*1000 for c in 'WKZB'], color=ink, lw=2.2,
           marker='D', label='Mean of all 12 layouts')
    a.legend(loc='best', frameon=False)
    b.set_title('B    Directional and unsigned contrasts', loc='left', weight='bold')
    for pref, label, color, dx in [('H_', 'Directional', '#007f83', -.08),
                                   ('D_', 'Unsigned distance', '#bb522c', .08)]:
        series = [s['both'][pref+c] for c in 'WKZB']
        y = np.array([v['mean'] for v in series])*1000
        ci = np.array([v['ci95'] for v in series]).T*1000
        b.errorbar(np.arange(4)+dx, y, yerr=[y-ci[0], ci[1]-y], color=color, marker='o',
                   capsize=4, ls='none', label=label)
    b.legend(loc='best', frameon=False)
    with (root/'temporal.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
