"""Rebuild the development overview from the published records."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


def main():
    root = Path('docs/evidence/e4_v2')
    a = root/'E4_28_read/run_20261217_174121_243078'
    b = root/'E4_29_increment/run_20261217_173917_892474'
    stats = json.loads((a/'summary.json').read_text())['models']
    rows = list(map(json.loads, (b/'pairs.jsonl').read_text().splitlines()))
    z = np.array([r['delta'] for r in rows]).reshape(12, 8)
    assert len(rows) == 96 and rows[0]['seed'] == 41501 and rows[-1]['seed'] == 41512
    teal, violet, ink = '#007D75', '#7D56A4', '#1A2D40'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'axes.edgecolor': '#D6DEE4', 'xtick.color': ink, 'ytick.color': ink})
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(13.1, 4.4),
                                              gridspec_kw=dict(width_ratios=[1, .9, 1.08]))
    fig.subplots_adjust(left=.08, bottom=.19, top=.80, right=.94, wspace=.53)
    for ax, heading, sub in zip((left, middle, right),
                                ('a    Direction ranking', 'b    Three-state recall', 'c    Paired generation error'),
                                ('E4.28 A   /   24 action pairs', 'E4.28 A   /   7,416 probes',
                                 'E4.29   /   96 pairs, 12 noise draws per arm')):
        ax.text(0, 1.18, heading, transform=ax.transAxes, weight='bold', size=13)
        ax.text(0, 1.075, sub, transform=ax.transAxes, size=9, color='#506679')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(length=0, pad=5)
    arms = ['early', 'late', 'rgb', 'vae', 'address', 'geometry', 'combined', 'current']
    scores = [stats[k]['wins']+.5*stats[k]['ties'] for k in arms]
    left.barh(range(8), scores, color=[teal, violet]+['#94AABA']*6, height=.57)
    left.set_yticks(range(8), ['B33 early', 'B33 late', 'RGB', 'VAE', 'Address', 'XYZ', 'Token + XYZ', 'Current'])
    left.invert_yaxis()
    for y, v in enumerate(scores):
        left.text(v-.45, y, f'{v:g}', ha='right', va='center', color='white', weight='bold')
    left.set(xticks=[0, 6, 12, 18, 24], xlim=(0, 24), xlabel='Correct pairs')
    left.axvline(12, color=ink, ls=':', lw=.9)
    for offset, arm, color in [(-.16, 'early', teal), (.16, 'late', violet)]:
        m = np.array(stats[arm]['confusion'])
        values = np.diag(m)/m.sum(1)
        middle.barh(np.arange(3)+offset, values, height=.28, color=color, label='B33 '+arm)
        for i, val in enumerate(values):
            middle.text(val+.02, i+offset, f'{val:.1%}', va='center', fontsize=9)
    middle.set_yticks(np.arange(3), ['Free\n6,512', 'Contact\n48', 'Penetration\n856'])
    middle.set(xticks=[0, .5, 1.], xlim=(0, 1.21), ylim=(2.55, -.55), xlabel='Recall')
    middle.legend(frameon=False, loc='center right', fontsize=9)
    im = right.imshow(z, aspect='auto', cmap='RdBu_r', norm=TwoSlopeNorm(vcenter=0))
    right.set_xticks(range(8), ['L', 'R']*4)
    right.set_yticks(range(12), range(41501, 41513), fontsize=8)
    for j, label in enumerate(['None', 'Left', 'Right', 'Both']):
        right.text(j*2+.5, 12.95, label, ha='center', fontsize=9)
    for j in (1.5, 3.5, 5.5):
        right.axvline(j, color='white', lw=.8)
    bar = fig.colorbar(im, ax=right, fraction=.06, pad=.055, ticks=[z.min(), 0, z.max()])
    bar.ax.set_yticklabels([f'{z.min():+.3f}', '0', f'{z.max():+.3f}'], fontsize=8)
    bar.set_label('Latent MSE (noise 1 − noise 0)', fontsize=9)
    fig.savefig(root/'development.png', dpi=170)


if __name__ == '__main__':
    main()
