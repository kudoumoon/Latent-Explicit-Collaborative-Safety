"""Recorded cart motion and matched observations for the 41301 example."""
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def plot(root):
    records = [json.loads(s) for s in (root/'histories.jsonl').read_text().splitlines()]
    cases = {r['meta']['world']: r for r in records if r['meta']['seed'] == 41301}
    navy, teal, rust = '#182f48', '#007f83', '#bb522c'
    plt.rcParams.update({'text.color': navy, 'axes.labelcolor': navy, 'xtick.color': navy,
                         'ytick.color': navy, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 14})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout='constrained')
    for ax, title, w in zip(axes[:2], ['A    Stay in lane', 'B    Exchange lanes'], ['1100', '1110']):
        solids = np.array(cases[w]['meta']['solids'])
        for j, color in [(1, teal), (4, rust)]:
            center = (solids[:, j, :2]+solids[:, j, 3:5])/2
            ax.plot(*center.T, color=color, lw=1.4, marker='.', markersize=4)
            for tick in (0, 23):
                for i in (j, j+1, j+2):
                    x, y, _, x1, y1, _ = solids[tick, i]
                    ax.add_patch(Rectangle((x, y), x1-x, y1-y, color=color,
                                           alpha=.24 if i == j else .95))
        ax.add_patch(Rectangle((.26, -.4), .06, .8, color=navy))
        ax.plot([0, 0], [0, .75], color=navy, lw=2)
        ax.scatter([.15], [.75], color=navy, marker='x', s=45)
        ax.set(xlim=(-.12, 3), ylim=(-1.15, 1.15), xlabel='World X (m)', aspect='equal')
        ax.set_title(title, weight='bold', loc='left')
        ax.tick_params(length=0)
    axes[0].set_ylabel('World Y (m)')
    c = axes[2]
    for w, color, label, dx in [('1100', teal, 'Different loads', -.04), ('1101', rust, 'Identical loads', .04)]:
        costs = cases[w]['assigned']['costs']['ends']
        c.plot(np.arange(2)+dx, costs, color=color, marker='o', label=label)
    c.set_xticks([0, 1], ['Stay', 'Exchange'])
    c.set_xlim(-.25, 1.25)
    c.set_ylim(0, .46)
    c.set_xlabel('Assumed motion')
    c.set_ylabel('Two-frame match cost (m)')
    c.set_title('C    Can depth distinguish them?', weight='bold', loc='left')
    c.grid(axis='y', color='#e5ebee')
    c.tick_params(length=0)
    c.legend(loc='upper left', frameon=False, fontsize=9)
    with (root/'association.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
