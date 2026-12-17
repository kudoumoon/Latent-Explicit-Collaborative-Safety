"""Render both recorded readouts without interpolating unobserved layers."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

events = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
if not events[-1]['complete']:
    raise ValueError('Incomplete acquisition')
layers = events[0]['layers']
values = events[-2]['relative_change']
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, kind, title, color in zip(axes, ['write', 'query'],
                                 ['History write   /   t = 14', 'Candidate query   /   t = 1000'],
                                 ['#087971', '#A14622']):
    y = np.array([values[f'{kind}_{i}'] for i in layers])
    x = np.arange(len(y))
    ax.bar(x, y, color=color, width=.68)
    ax.set_xticks(x, layers)
    ax.set_xlabel('DiT block index (zero-based)')
    ax.set_title(title, loc='left', weight='bold', size=12, pad=10, color=color)
    ax.set_ylim(0, max(y)*1.26 if max(y)>0 else 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9)
    for i, value in enumerate(y):
        ax.annotate(f'{value:.2%}', (i, value), xytext=(0, 4),
                    textcoords='offset points', ha='center', size=8)
fig.subplots_adjust(left=.08, right=.99, top=.79, bottom=.23, wspace=.24)
fig.text(.02, .93, 'LECS    /    E4.01       Relative feature change after swapping two history slots',
         fontsize=13, weight='bold', color='#182A38')
fig.text(.02, .035, 'One replay, one decision. Separate vertical scales. Values are relative L2 changes, not error rates.',
         fontsize=10, color='#42576B')
fig.savefig(sys.argv[2], dpi=180)
