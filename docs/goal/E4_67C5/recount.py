"""Audit C5 public results without loading model inputs or simulator observations."""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LABELS = ('FREE', 'CONTACT', 'PENETRATION')
OUTCOMES = ('REJECT', 'PASS', 'UNKNOWN')
METHODS = ('original', 'first', 'second', 'random', 'sparse', 'wide', 'conflict',
           'low', 'rgb', 'joint', 'E', 'R', 'RV', 'H', 'EH', 'R_within', 'R_update', 'R_direct',
           'RH', 'wrong', 'oracle', 'both')


def get(row, key):
    return row.get(key, 0)


def fixed(row):
    return get(row, 'fixed')


def total(row, labels, decisions=OUTCOMES):
    return sum(get(row, label+'_'+decision) for label in labels for decision in decisions)


def verify(m):
    panel = m['total']
    for key, outcomes in m.items():
        assert set(outcomes) == set(METHODS)
        n = {'total': 168, 'mixed': 84, 'equal': 84, 'static': 24,
             'move': 48, 'color': 48, 'remove': 48}.get(key, 28)
        for method, row in outcomes.items():
            assert total(row, LABELS) == n*6
            assert row['tiles'] == n*(0 if method == 'original' else 2 if method == 'both' else 1)
            assert fixed(row)+get(row, 'PENETRATION_PASS') == get(outcomes['original'], 'PENETRATION_PASS')
            for label in LABELS:
                assert total(row, [label]) == total(outcomes['original'], [label])
            assert fixed(row) <= fixed(outcomes['both' if method == 'both' else 'oracle'])
    for method, row in panel.items():
        for k in row:
            for keys in (['fold'+str(i) for i in range(6)], ['mixed', 'equal'],
                         ['static', 'remove', 'move', 'color']):
                assert sum(get(m[g][method], k) for g in keys) == row[k]


def contrast(m, other):
    diff = [fixed(m['fold'+str(i)]['RH'])-fixed(m['fold'+str(i)][other]) for i in range(6)]
    leave = [sum(diff)-v for v in diff]
    return dict(difference=sum(diff), folds=diff, excluding_one=[min(leave), max(leave)])


def plot(m, t):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=.16, right=.97, top=.78, bottom=.16, wspace=.48)
    fig.text(.03, .90, 'LECS   /   E4.67-C5      Which review changes a decision?',
             fontsize=16, weight='bold', color='#183449')
    keys = ['sparse', 'conflict', 'E', 'R', 'RV', 'RH', 'wrong', 'oracle']
    labels = ['Sparse first', 'Conflict first', 'Explicit', '+ RGB', '+ RGB + VAE',
              '+ RGB + H', 'Swapped H', 'One-patch oracle']
    vals = [fixed(m['total'][k]) for k in keys]
    ax = axes[0]
    for i, v in enumerate(vals):
        ax.barh(-i, v, height=.56, color='#0a7569' if keys[i] == 'RH' else '#8fa9c2')
        ax.text(v+.02*max(1, max(vals)), -i, str(v), va='center')
    ax.set_yticks(list(range(0, -len(keys), -1)), labels)
    ax.set_xlim(0, max(1, max(vals))*1.25)
    ax.set_title('Dangerous passes corrected', loc='left', weight='bold')
    ax = axes[1]
    for i, name in enumerate(['within_raw', 'within_joint', 'update_raw', 'update_joint']):
        for j, kind in enumerate(['remove', 'move']):
            cell = t['local'][name][kind]['color']
            value = cell['wins']+.5*cell['ties']
            y = -i+.15-.30*j
            ax.barh(y, value, height=.26, label=kind.title() if i == 0 else None,
                    color=['#0a7569', '#8fa9c2'][j])
            ax.text(value+1, y, f'{value:g}', va='center', size=9)
    ax.set_xlim(0, 56)
    ax.set_yticks([0, -1, -2, -3], ['Within H', 'Within joint', 'Update H', 'Update joint'])
    ax.set_title('Physical change > recolor  /  48', loc='left', weight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(0, .02), ncol=2, frameon=False)
    for ax in axes:
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.text(.03, .03, '24 layouts   /   6 held-out families   /   168 histories   /   1,008 simulated actions      •      All change scores use the observed history only.', fontsize=9)
    fig.savefig(ROOT/'value.png', dpi=175)


if __name__ == '__main__':
    runs = {r['task']: r for r in csv.DictReader((ROOT/'runs.csv').open())}
    for name in ('value', 'time', 'address'):
        data = (ROOT/(name+'.json')).read_bytes()
        run = runs['s67c5'+name+'1']
        assert run['exit'] == '0' and hashlib.sha256(data).hexdigest() == run['evidence_sha256']
    metrics = json.loads((ROOT/'value.json').read_bytes())['metrics']
    temporal = json.loads((ROOT/'time.json').read_bytes())
    verify(metrics)
    for name in ('E', 'R', 'RV', 'wrong', 'sparse'):
        print('RH minus', name, contrast(metrics, name))
    if '--plot' in sys.argv:
        plot(metrics, temporal)
