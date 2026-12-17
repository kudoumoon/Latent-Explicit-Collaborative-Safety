"""Plot paired effects without treating layers or queries as replicates."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    report = json.loads((folder/'summary.json').read_text())
    mid = report['layers']['mid']
    rows = [r for r in json.loads((folder/'layouts.json').read_text()) if r['layer'] == 'mid']
    if len(rows) != 12 or any(r[c+'_'+k] is None for r in rows for c in 'JKV' for k in ('p', 'e')):
        raise ValueError('undefined direction or missing layout, no figure')
    ink, teal, orange, blue = '#19354b', '#007875', '#ba4923', '#506da6'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': ink, 'ytick.color': ink, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#b1c3cd', 'axes.titlepad': 12})
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.65), layout='constrained',
                             gridspec_kw={'width_ratios': [1.1, 1.12, .9]})
    for ax in axes:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis='x', color='#dfebee')
        ax.axvline(0, lw=1, color='#8297a9')
    for ax, keys, title, xlabel, labels, colors, mult in [
        (axes[0], ('S', 'T'), 'A   Response to the old wall', 'Toward minus away (×1,000)',
         ('Matching code', 'Swapped code'), (teal, orange), 1000),
        (axes[1], ('p', 'e'), 'B   Effect of swapping the code', 'Relative to full history',
         ('Aligned component', 'Orthogonal length'), (teal, blue), 1)
    ]:
        ax.set_title(title, loc='left', weight='bold')
        ax.set_yticks([3, 2, 1, 0], ['Full', 'Joint', 'Key only', 'Value only'])
        for i, c in enumerate('WJKV'):
            for j, key in enumerate(keys):
                item = mid[c+'_'+key]
                y = 3-i + (.13 if j == 0 else -.13)
                low, high = np.array(item['ci'])*mult
                ax.plot([low, high], [y, y], lw=2.2, color=colors[j])
                ax.scatter(item['mean']*mult, y, color=colors[j], marker=('o', 's')[j],
                           label=labels[j] if not i else None, s=39, zorder=3)
        ax.set_ylim(-.42, 3.42)
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.18), fontsize=9)
    ax = axes[2]
    ax.set_title('C   Value minus key', loc='left', weight='bold')
    for i, r in enumerate(rows):
        x = r['V-K_p']
        ax.plot([0, x], [12-i, 12-i], lw=1.3, color='#bbced4')
        ax.scatter(x, 12-i, s=21, color=ink)
    low, high = mid['V-K_p']['ci']
    ax.plot([low, high], [-.55, -.55], color=ink, lw=2.2)
    ax.scatter(mid['V-K_p']['mean'], -.55, marker='D', color=ink, s=45)
    ax.set_yticks([12-i for i in range(12)]+[-.55], [str(r['seed']) for r in rows]+['Mean'])
    ax.set_xlabel('Aligned component difference')
    with (folder/'interaction.png').open('xb') as out:
        fig.savefig(out, format='png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
