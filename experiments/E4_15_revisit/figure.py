"""Plot all room-level estimates from the public contrast file."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from experiments.E4_02_history.analyze import check, records
from .metrics import aggregate
from .scene import SEEDS, positions


def plot(root):
    summary = aggregate(records(root/'contrasts.jsonl'))
    check(summary == json.loads((root/'summary.json').read_text()), 'data mismatch')
    ink, teal, rust, grid = '#182f48', '#00797f', '#bb522c', '#e2eaef'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 14})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained',
                             gridspec_kw={'width_ratios': [1, 1.15, 1.15]})
    a, b, c = axes
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis='x' if i else 'y', color=grid)
        ax.tick_params(length=0, pad=5)
        if i:
            ax.axvline(0, color='#8e9faf', lw=1.)
            ax.set_ylim(13.4, .25)
            ax.set_yticks(range(1, 14), [str(s) for s in SEEDS]+['Mean'] if i == 1 else ['']*13)
            ax.axhline(12.5, color=grid, lw=.8)
            ax.locator_params(axis='x', nbins=5)
        else:
            ax.axhline(0, color='#8e9faf', lw=1.)
    a.set_title('A   Two safe returns', loc='left', weight='bold')
    a.set_xlabel('Frame of proposed revisit')
    a.set_ylabel('Camera displacement (cm)')
    a.set_xticks(range(0, 17, 4))
    a.set_ylim(-56, 67)
    for side, color in [('left', teal), ('right', rust)]:
        loc = positions(side)*100
        a.plot(loc, lw=2, color=color, label=side.title())
        a.scatter(np.arange(4, 17, 4), loc[4::4], color=color, s=23)
    a.legend(ncol=2, frameon=False, loc='upper center')
    b.set_title('B   Prediction vs. reference', loc='left', weight='bold')
    b.set_xlabel('Signed projection × 1,000')
    c.set_title('C   Interaction by room', loc='left', weight='bold')
    c.set_xlabel('Matching minus opposite × 1,000')
    rows = [*summary['layouts'].values(), summary['total']]
    for i, r in enumerate(rows, 1):
        x, y = r['match']*1000, r['away']*1000
        b.plot([x, y], [i, i], color='#acbdc8', lw=1.3, zorder=2)
        for u, label, col, marker in [(x, 'Matching', teal, 'o'), (y, 'Opposite', rust, 'x')]:
            b.scatter(u, i, c=col, s=32 if i < 13 else 56, marker=marker,
                      label=label if i == 1 else None, zorder=3)
        if i < 13:
            c.scatter(r['interaction']*1000, i, c=ink, s=24)
    lo, hi = np.array(summary['ci95'])*1000
    mean = summary['total']['interaction']*1000
    c.errorbar(mean, 13, xerr=[[mean-lo], [hi-mean]], fmt='D', capsize=4, color=ink)
    b.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, fontsize=9)
    c.text(.5, -.19, 'Mean with 95% room bootstrap interval', ha='center',
           va='center', transform=c.transAxes, fontsize=9)
    with (root/'revisit.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
