"""Paired counts, never independent treatment cohorts."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    results = json.loads((folder/'summary.json').read_text())['results']

    def count(cut, arm):
        return results[cut][arm]['valid']['FREE']['new']

    ink, teal, gray = '#163556', '#007671', '#7192aa'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#b1c3cd', 'axes.titlepad': 14})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.1, 3.9), layout='constrained')
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e2ebef')
        ax.tick_params(length=0, pad=7)
        ax.set_xlabel('Additional passes, conditional on prior clearance')
    for ax, title, labels, values, highlight in [
        (a, 'A   Which observations matter?',
         ['Current body', 'Last segment', 'Best single segment', '13 positions', '49 positions', '48 segments'],
         [count('main', k) for k in ('start', 'last', 'best', 'frames', 'samples', 'full')], 5),
        (b, 'B   How much margin is available?',
         ['Point only', '10 mm', '20 mm', '60 mm'],
         [count(k, 'full') for k in ('point', 'main', 'err10', 'err50')], 1)
    ]:
        y = np.arange(len(labels))[::-1]
        ax.barh(y, values, height=.54, color=[teal if j == highlight else gray for j in range(len(y))])
        ax.set_yticks(y, labels)
        ax.set_title(title, loc='left', weight='bold')
        for j, n in zip(y, values):
            ax.text(n+.023*max(values), j, str(n), va='center', weight='bold')
        ax.set_xlim(0, 1.16*max(values))
    with (folder/'support.png').open('xb') as handle:
        fig.savefig(handle, format='png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
