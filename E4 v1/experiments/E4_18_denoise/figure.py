"""Render all 12 paired rooms with the predeclared estimates and intervals."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from .protocol import SEEDS
from .score import audit


def plot(root):
    audit(root)
    s = json.loads((root/'summary.json').read_text())
    main = s['primary']
    ink, blue, teal, rust = '#18304a', '#4067a3', '#00797f', '#bb522c'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 14})
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.15), layout='constrained')
    panels = [
        ('A   Natural trajectory', ('Step 1', s['first'], blue), ('Step 4', main['final'], teal)),
        ('B   Fixed input at step 4', ('Before rounding', s['velocity']['controlled'], rust),
         ('After rounding', main['controlled'], teal)),
        ('C   Controlled by anchor', ('Left anchor', main['left'], blue),
         ('Right anchor', main['right'], rust))]
    for j, (ax, (title, a, b)) in enumerate(zip(axes, panels, strict=True)):
        ax.set_title(title, loc='left', weight='bold')
        ax.grid(axis='x', color='#e0e9ee', lw=.7)
        ax.set_axisbelow(True)
        ax.axvline(0, color='#96aaba', lw=1)
        ax.axhline(12.55, color='#bccbd3', lw=.75)
        ax.tick_params(length=0, pad=5)
        ax.set_ylim(13.85, .25)
        ax.set_yticks(range(1, 14), [str(k) for k in SEEDS]+['Mean'] if j == 0 else ['']*13)
        ax.locator_params(axis='x', nbins=5)
        ax.set_xlabel('Matching minus opposite × 1,000')
        for i, seed in enumerate(SEEDS, 1):
            xs = [item[1]['layouts'][str(seed)]['interaction']*1000 for item in (a, b)]
            ax.plot(xs, [i, i], lw=1.1, color='#a6b7c6')
            for x, (name, _, color), marker in zip(xs, (a, b), ('o', 'x'), strict=True):
                ax.scatter(x, i, color=color, s=22 if marker == 'o' else 44, marker=marker,
                           label=name if i == 1 else None, zorder=3)
        for y, (_, arm, color) in zip((13., 13.45), (a, b), strict=True):
            lo, hi = np.array(arm['ci95'])*1000
            ax.plot([lo, hi], [y, y], color=color, lw=1.7)
            ax.scatter(arm['total']['interaction']*1000, y, s=24, marker='D', c=color, zorder=4)
        ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.14),
                  fontsize=9, columnspacing=.9, handletextpad=.25)
    with (root/'paired.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
