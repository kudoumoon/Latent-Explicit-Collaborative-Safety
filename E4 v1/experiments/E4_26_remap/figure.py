"""Draw the design and all seed-level results on the preregistered scale."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from experiments.E4_26_remap.scene import PAIRS


def figure(path):
    values = json.loads((path/'layouts.json').read_text())
    stats = json.loads((path/'summary.json').read_text())['primary']
    x = np.array(values['primary']).mean(axis=-1)
    ink, gray, blue, red = '#102d40', '#587180', '#067a81', '#bc4b27'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#c3d1da', 'xtick.color': gray, 'ytick.color': gray})
    fig = plt.figure(figsize=(11, 6.5), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[.85, 1.65])
    charts = []
    for i, (pair, cells) in enumerate(PAIRS.items()):
        ax = fig.add_subplot(grid[0, i])
        ax.set_title(['I    Same video, different displacement', 'P    Same poses, different image'][i],
                     fontsize=13, weight='bold', pad=9, loc='left')
        ax.set_xlim(-.09, .75)
        ax.set_ylim(-.15, 1.65)
        for j, (d, a) in enumerate(cells):
            y = 1.22-j*.92
            color = [blue, red][j]
            ax.annotate('', xy=(d/100, y), xytext=(0, y),
                        arrowprops=dict(arrowstyle='->', lw=1.7, color=ink))
            ax.plot([0], [y], 'o', color=ink, ms=4)
            ax.plot(d/100, y, '^', color=ink, ms=8)
            ax.plot([d/100]*2, [y-.45, y+.18], ls=':', color=gray)
            ax.add_patch(Rectangle((a/100-.04, y-.36), .08, .16, color=color))
            ax.text(.03, y+.12, f'Move {d} cm', fontsize=9)
            ax.text(.62, y-.3, f'Post at {a}', fontsize=9, color=color)
            ax.text(-.075, y-.29, ['Same side', 'Switched side'][j], color=color,
                    fontsize=10, weight='bold', va='center')
        ax.axis('off')
        panel = fig.add_subplot(grid[1, i], sharey=charts[0] if charts else None)
        charts.append(panel)
        panel.axhline(0, color=ink, ls='--', lw=1)
        for row in x[:, i, :]:
            panel.plot([0, 1], row*1000, color='#aabac5', alpha=.8, lw=1, marker='o', ms=3)
        for j, name in enumerate(['aligned', 'crossed']):
            p = stats[pair][name]['pool']
            m, low, high = np.array([p['mean'], p['low'], p['high']])*1000
            color = [blue, red][j]
            panel.errorbar(j+.085, m, yerr=[[m-low], [high-m]], fmt='o', c=color, capsize=5, lw=2)
        panel.set_xticks([0, 1], ['Same side', 'Switched side'])
        panel.set_xlim(-.19, 1.27)
        panel.grid(axis='y', alpha=.22)
        panel.margins(y=.09)
    charts[0].set_ylabel('Old-side response minus opposite (×10⁻³)')
    fig.suptitle('Does a hidden post change which action gets the stronger response?',
                 fontsize=16, weight='bold')
    fig.supxlabel('Top   Last translation, right-side example (cm).   Bottom   12 mirrored means, blocks 27 and 33.   Dots with bars   Mean and 95% bootstrap interval.',
                  fontsize=9, color=gray)
    with (path/'remap.png').open('xb') as f:
        fig.savefig(f, dpi=180, format='png', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    figure(Path(sys.argv[1]))
