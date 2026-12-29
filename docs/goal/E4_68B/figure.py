"""Draw from the published C5 ledgers. Run with matplotlib 3.7 and NumPy."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/f'b68{name}1.json').read_text())


def main():
    base, sensor, memory = read('score'), read('sensor'), read('bridge')['policies']
    ink, sub, blue, green, red = '#192c40', '#556678', '#2458a6', '#007967', '#ab4718'
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': ink,
                         'axes.labelcolor': sub, 'xtick.color': sub, 'ytick.color': ink})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    fig.subplots_adjust(left=.135, right=.974, bottom=.219, top=.735, wspace=.28)
    fig.text(.024, .90, 'LECS   /   E4.68-B       Risk ranking, warnings and memory serve different goals',
             fontsize=15, weight='bold')
    fig.text(.025, .813, 'C5 development     ·     168 histories     ·     1,008 candidate motions     ·     28 unsafe passes under V3',
             fontsize=10, color=sub)
    arms = ['A', 'set', 'survival', 'split', 'pixels', 'geometry', 'wrong']
    names = ['A baseline', 'Set (primary)', 'Survival', 'Split', 'Split / RGB', 'Split / geometry', 'Split / wrong side']
    for j, (ax, title, ticks) in enumerate(zip(axes, [
            'Brier score  ↓', 'Missed alarms  ↓', 'Corrected passes  ↑'],
            [[0, .01, .02, .03, .04], [0, 10, 20, 30, 40], [0, 7, 14, 21, 28]])):
        ax.set_title(title, fontsize=11, loc='left', pad=9, weight='bold')
        ax.set_yticks(range(len(names)), names if j == 0 else ['']*len(names))
        ax.set_ylim(len(names)-.5, -.5)
        ax.set_xlim(-.045*ticks[-1], ticks[-1]*(1.17 if j == 1 else 1.065))
        ax.set_xticks(ticks)
        ax.tick_params(length=0, labelsize=9.5)
        ax.grid(axis='x', color='#e3e8ed', lw=.8, zorder=-5)
        ax.spines[:].set_visible(False)
        for i, arm in enumerate(arms):
            report = base if i < 4 else sensor
            color = red if i == 1 else green if i == 3 else blue
            for idx, marker in enumerate(['o', 's', '^'], 1):
                key = arm+str(6800+idx)
                data = report['error'][key]['total']
                offset = (idx-2)*.19
                if j == 2:
                    start = memory[key+'__raw']['28']['fixed']
                    end = memory[key+'__gap']['28']['fixed']
                    ax.plot([start, end], [i+offset]*2, color='#bac7d2', lw=1.2)
                    ax.scatter(start, i+offset, s=17, marker=marker, fc='white', ec=color, lw=.9, zorder=3)
                else:
                    end = data['brier' if j == 0 else 'miss']
                ax.scatter(end, i+offset, marker=marker, s=22, fc=color, ec='white', lw=.3, zorder=4)
    fig.text(.025, .072, 'Seeds    ● 6801     ■ 6802     ▲ 6803', fontsize=10)
    fig.text(.35, .072, 'Memory only     ○ raw     ● V3 gap     /     28 tile reads, same-pose extensions', fontsize=10, color=sub)
    fig.savefig(ROOT/'results.png', dpi=170, facecolor='white')


if __name__ == '__main__':
    main()
