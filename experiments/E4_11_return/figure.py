"""Visualize prespecified excursions and signed within-layout contrasts."""
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from .protocol import GRID, positions
from .scoring import NAMES


def plot(root):
    with (root/'contrasts.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['scope'] == 'final'
                and r['layer'] == 'primary' and r['metric'] == 'delta']
    if len(rows) != 48:
        raise ValueError('incomplete plot inputs')
    stats = json.loads((root/'summary.json').read_text())['effects']['final']['delta']['primary']
    ink, teal, rust = '#182f48', '#007f83', '#bb522c'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 14})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4), layout='constrained')
    for ax in (a, b):
        ax.grid(axis='y', color='#e5ebee')
        ax.set_axisbelow(True)
        ax.axhline(0, lw=1, color='#8095a4')
        ax.tick_params(length=0, pad=6)
    a.set_title('A    Same codes and return pose', loc='left', weight='bold')
    for cm, c in zip(GRID, [teal, rust]):
        a.plot(np.arange(5), np.r_[0, positions('left', cm)]*100, lw=2.1,
               marker='o', label=f'{cm} cm first', color=c)
    a.set_xticks(range(5), ['Start', 'Left', 'Right', 'Left', 'Hold'])
    a.set_ylabel('Camera position (cm)')
    a.set_xlabel('Proposed motion, left first', labelpad=12)
    a.set_ylim(-77, 90)
    a.legend(loc='upper right', frameon=False, ncol=2)
    b.set_title('B    Last time slice, blocks 27 and 33', loc='left', weight='bold')
    for i, key in enumerate(NAMES):
        vals = np.array([float(r['contrast']) for r in rows
                         if r['wall']+'_'+r['side'] == key])*1000
        b.scatter(i+np.linspace(-.16, .16, len(vals)), vals, color='#a6b9c8', s=16)
        mean = stats[key]['mean']*1000
        lo, hi = np.array(stats[key]['ci95'])*1000
        b.errorbar(i, mean, yerr=[[mean-lo], [hi-mean]], color=ink, marker='D', capsize=5)
    b.set_xticks(range(4), ['L / L', 'L / R', 'R / L', 'R / R'])
    b.set_ylabel('Long minus short response × 1,000')
    b.set_xlabel('Wall side / first direction', labelpad=12)
    with (root/'return.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
