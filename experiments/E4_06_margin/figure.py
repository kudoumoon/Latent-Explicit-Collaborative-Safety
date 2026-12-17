"""Plot the public range and single-candidate summaries without model tensors."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt


def plot(r, m):
    x = json.loads((r/'summary.json').read_text())
    y = json.loads((m/'summary.json').read_text())
    assert x['audit']['events_sha256'] == y['sources']['events_sha256']
    navy, teal, red, gray = '#182f48', '#087e83', '#bc5134', '#5d7489'
    plt.rcParams.update({'text.color': navy, 'axes.labelcolor': navy, 'xtick.color': gray,
                         'ytick.color': navy, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.left': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#bccbd3', 'axes.titlepad': 16})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained', gridspec_kw={'wspace': .13})
    for ax in a, b:
        ax.tick_params(axis='both', length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e1e9ed')
    a.set_title('A    Is the response larger at first penetration?', loc='left', weight='bold')
    with (r/'contrasts.csv').open() as f:
        data = list(csv.DictReader(f))
    points = [float(t['B'])*1e3 for t in data if t['metric'] == 'H'
              and t['layer'] == 'primary' and t['side'] == 'both']
    bs = x['H']['primary']['both']['B']
    a.axvline(0, color=navy, lw=1)
    a.hlines(range(12), 0, points, color='#c7d3da')
    a.scatter(points, range(12), c=[teal if p > 0 else red for p in points], s=42, zorder=4)
    a.hlines(12.6, *np.array(bs['ci95'])*1e3, color=navy, lw=2.6)
    a.scatter(bs['mean']*1e3, 12.6, color=navy, marker='D', zorder=4)
    a.set_yticks([*range(12), 12.6], [*x['seeds'], 'Mean · 95% CI'])
    a.set_xlabel('Local contrast B × 1,000   /   blocks 27 and 33', labelpad=10)
    a.invert_yaxis()
    b.set_title('B    Can one proposal recover clearance?', loc='left', weight='bold')
    names = {'query27': 'Query 27', 'plus_query27': 'RGB + VAE + query 27',
             'rgb_vae': 'RGB + VAE', 'plus_write27': 'RGB + VAE + write 27',
             'write27': 'Write 27', 'oracle_mean': 'Known-side mean*',
             'v3': 'V3 depth memory', 'parallax': 'RGB parallax*', 'rays': 'Two depth rays'}
    for i, name in enumerate(names):
        val = y['arms'][name]['same']['mae_mm']
        b.barh(i, val, color=red if name == 'plus_query27' else
               teal if name in ('v3', 'rays', 'parallax') else gray, height=.60)
        b.text(val+1.7, i, f'{val:.1f}' if val > .01 else '<0.01', va='center')
    b.set_yticks(range(len(names)), names.values())
    b.set_xlim(0, 117)
    b.invert_yaxis()
    b.set_xlabel('MAE in mm   /   168 same-side proposals   /   *conditional', labelpad=10)
    fig.savefig(m/'clearance.png', dpi=180, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ranges', type=Path)
    parser.add_argument('margins', type=Path)
    args = parser.parse_args()
    plot(args.ranges, args.margins)
