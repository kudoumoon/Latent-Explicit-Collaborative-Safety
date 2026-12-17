"""Plot recorded swept-path geometry and all unrounded contact estimates."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
import numpy as np


def plot(root):
    histories = [json.loads(line) for line in (root/'histories.jsonl').read_text().splitlines()]
    rows = [json.loads(line) for line in (root/'actions.jsonl').read_text().splitlines()]
    h = next(r['meta'] for r in histories if (r['meta']['seed'], r['meta']['world']) == (41201, '1010'))
    navy, teal, orange = '#182f48', '#007f83', '#bb522c'
    plt.rcParams.update({'text.color': navy, 'axes.labelcolor': navy, 'xtick.color': navy,
                         'ytick.color': navy, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 16})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for ax, tick, title in zip(axes[:2], (0, 12), ('A   Earlier view', 'B   Decision point')):
        x = h['poses'][tick][0]
        slope = 40*np.tan(np.deg2rad(39.))/30
        ax.add_patch(Polygon([(x, 0), (4, (4-x)*slope), (4, -(4-x)*slope)], color='#e0f2f0'))
        for b in h['solids'][tick]:
            ax.add_patch(Rectangle((b[0], b[1]), b[3]-b[0], b[4]-b[1], color=navy))
        ax.scatter([x], [0], marker='>', s=65, color=teal, zorder=5)
        if tick == 12:
            ax.plot([0, 0], [0, .75], color=orange, lw=2)
            ax.add_patch(Circle((0, .75), .2, color=orange, alpha=.4))
        ax.scatter([.15], [.75], color=orange, marker='x', s=70, lw=2, zorder=6)
        ax.set(xlim=(-1.25, 2.3), ylim=(-1.36, 1.36), xlabel='World X (m)', aspect='equal')
        ax.set_title(title, loc='left', weight='bold')
        ax.tick_params(length=0)
    axes[0].set_ylabel('World Y (m)')
    c = axes[2]
    c.set_title('C   All 24 true contacts', loc='left', weight='bold')
    contact = [r for r in rows if r['truth'] == 'CONTACT']
    for i, (m, color, label) in enumerate([('continuous', orange, 'Continuous'),
                                          ('calibrated', teal, 'Known stops')]):
        y = np.array([r[m]['gap'] for r in contact])*1000
        c.scatter(np.arange(1, 25), y, color=color, s=21, label=label)
    c.axhspan(-1, 1, color=navy, alpha=.13)
    c.set(xlabel='Proposal in archive order', ylabel='Estimated gap (mm)', xticks=[1, 6, 12, 18, 24])
    c.legend(loc='upper center', bbox_to_anchor=(.5, -.21), ncol=2, frameon=False, fontsize=9)
    c.tick_params(length=0)
    c.grid(axis='y', color='#e4eaed')
    c.set_axisbelow(True)
    with (root/'extent.png').open('xb') as out:
        fig.savefig(out, format='png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
