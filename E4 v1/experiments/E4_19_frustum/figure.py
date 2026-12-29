"""Summarize the frozen rows and show every eligible proposal."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .audit import check, records, total


def plot(root):
    cases = records(root/'cases.jsonl')
    summary = total(cases)
    check(summary == json.loads((root/'summary.json').read_text()), 'summary')
    past = [r for r in cases if r.get('past_only') and r['truth'] == 'PENETRATION']
    keep = [r for r in past if r['group'] == 'outside_supported']
    ink, teal, rust, gray = '#182f48', '#00797f', '#bc512b', '#7b90a2'
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                         'ytick.color': ink, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 15})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.9, 4.55), layout='constrained',
                                gridspec_kw={'width_ratios': [1, 1.35]})
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=5)
        a.grid(axis='x', color='#e3eaf0')
    ax.set_title('A   Past-only penetrations', loc='left', weight='bold')
    ax.set_xlabel('Number of proposals')
    ax.set_xticks([0, 7, 14, 21, 28])
    ax.set_yticks([])
    ax.set_xlim(0, 29)
    ax.set_ylim(-.5, 4.45)
    counts = [('No current witness', len(past), ink),
              ('Outside at both endpoints', sum(not x['endpoints'] for x in past), gray),
              ('Outside on the entire path', sum(not x['along'] for x in past), teal),
              ('Also observed within original FOV', len(keep), teal)]
    for j, (label, n, color) in enumerate(counts):
        y = 3.35-j*1.08
        ax.barh(y, n, height=.43, color=color)
        ax.text(0, y+.36, label, va='bottom')
        ax.text(n-.45, y, str(n), color='white', weight='bold', ha='right', va='center')
    bx.set_title('B   Qualifying paths by camera-relative direction', loc='left', weight='bold')
    bx.set_xticks(range(0, 360, 45), [f'{x}°' for x in range(0, 360, 45)])
    bx.set_xlim(-12, 335)
    bx.set_ylim(len(keep)-.4, -.6)
    bx.set_yticks(range(len(keep)), [f"{x['key']}   {x['length']:.2f} m" for x in keep])
    for j, x in enumerate(keep):
        bx.plot([x['angle'], (x['angle']+180) % 360], [j, j], color='#c0ccd5', lw=1.2)
        bx.scatter(x['angle'], j, color=teal if x['decision'] == 'REJECT' else rust, s=41, zorder=3)
        bx.scatter((x['angle']+180) % 360, j, edgecolors=gray, facecolors='white', s=42, zorder=3)
    handles = [Line2D([], [], color=c, marker='o', lw=0, markerfacecolor=f, label=t)
               for c, f, t in [(teal, teal, 'Hit · rejected'), (rust, rust, 'Hit · unresolved'),
                               (gray, 'white', 'Free · unresolved')]]
    bx.legend(handles=handles, frameon=False, ncol=3, loc='upper center',
              bbox_to_anchor=(.5, -.10), columnspacing=.7, handletextpad=.3, fontsize=9)
    with (root/'visibility.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
