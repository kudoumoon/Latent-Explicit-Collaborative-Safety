"""Plot the frozen pathway contrasts. All uncertainty intervals use paired layouts."""
import csv
import json
from pathlib import Path
import sys

from matplotlib import pyplot as plt
import numpy as np


def plot(folder):
    summary = json.loads((folder/'summary.json').read_text())
    primary = summary['effects']['primary']
    with (folder/'contrasts.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['layer'] == 'primary' and r['wall'] == 'both']
    navy, teal, orange = '#182f48', '#007f83', '#bb522c'
    plt.rcParams.update({'text.color': navy, 'axes.labelcolor': navy, 'xtick.color': navy,
                         'ytick.color': navy, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 20})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained', gridspec_kw={'wspace': .10})
    a, b = axes
    for ax in axes:
        ax.tick_params(axis='both', length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e4eaed')
        ax.axhline(0, color='#8398aa', lw=1)
        ax.set_xlabel('Wall history supplied to', labelpad=12)
        ax.set_xticks(range(3), ['Both paths', 'Regular only', 'ProPE only'])
        ax.set_xlim(-.36, 2.36)
    labels = ['H_WW', 'H_WO', 'H_OW']
    a.set_title('A    Same-side response by layout', loc='left', weight='bold')
    for row in rows:
        a.plot(range(3), [1000*float(row[k]) for k in labels], color='#bfced8',
               marker='o', markersize=4, lw=1)
    a.plot(range(3), [1000*primary['both'][k]['mean'] for k in labels],
           color=navy, marker='D', lw=2.1, label='Mean of 12 layouts')
    a.set_ylabel('Response contrast H × 1,000')
    a.legend(loc='upper right', frameon=False)
    b.set_title('B    Left and right walls behave differently', loc='left', weight='bold')
    for w, name, color, dx in [('L', 'Left wall', teal, -.08), ('R', 'Right wall', orange, .08)]:
        ms = np.array([primary[w][k]['mean'] for k in labels])*1000
        cis = np.array([primary[w][k]['ci95'] for k in labels]).T*1000
        b.errorbar(np.arange(3)+dx, ms, np.abs(cis-ms), color=color, fmt='o',
                   lw=2, markersize=7, capsize=5, label=name)
    b.set_ylabel('Mean H × 1,000 with 95% intervals')
    b.legend(loc='upper right', frameon=False)
    for ax in axes:
        ax.set_ylim(-1.6, 10.8)
    fig.savefig(folder/'paths.png', dpi=160, bbox_inches='tight')


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
