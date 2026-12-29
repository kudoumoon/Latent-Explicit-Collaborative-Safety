"""Check public digests and accounting. Optionally plot with --plot."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
runs = {r['task']: r for p in (here, here.parent/'E4_67C4A')
        for r in csv.DictReader((p/'runs.csv').open())}
assert len(runs) == 10 and all(r['exit'] == '0' for r in runs.values())


def get(tag, filename):
    data = (here/(filename+'.json')).read_bytes()
    assert sha256(data).hexdigest() == runs['s67c4'+tag+'1']['evidence_sha256']
    return json.loads(data)


a = get('aaudit', '../E4_67C4A/summary')['dev']
b = get('score', 'B')['metrics']
c = get('inter', 'C')['cases']
d = get('delta', 'D')['metrics']
e = get('decision', 'E')['metrics']['visible']
w = get('witness', 'E_witness')
v = w['metrics']['visible']
assert a['BLOCK']['n'] == b['top']['n'] == 139
assert len(c) == a['F1_mirror']['eligible']['n'] == 3
for row in c:
    for x in row['methods'].values():
        (p, q), (r, s) = x['drops']
        assert abs((p-q)-(r-s)-x['delta']) < 1e-12
for table in (e, v):
    for m, z in table.items():
        for k, expected in zip(('PENETRATION', 'CONTACT', 'FREE'), (192, 48, 300)):
            assert sum(z.get(k+'_'+j, 0) for j in ('PASS', 'REJECT', 'UNKNOWN')) == expected
for m, vals in w['corrections'].items():
    assert len(vals) == 18 and sum(vals) == v[m].get('PENETRATION_PASS_to_REJECT', 0)
print('Verified 10 exit codes, six summary hashes and outcome accounting.')
if '--plot' in sys.argv:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.75))
    fig.subplots_adjust(left=.105, right=.975, top=.76, bottom=.19, wspace=.62)
    fig.text(.02, .91, 'LECS    /    E4.67-C4       Evidence selection and decision outcomes',
             weight='bold', size=15, color='#202f45')
    labels = {'joint': 'Joint', 'risk': 'Risk only', 'full': 'Full target', 'CG': 'Frozen CG',
              'rgb': 'RGB', 'HH': 'HH residual', 'high': 'Depth', 'H': 'Raw H', 'conflict': 'Conflict',
              'wide_gap': 'Large gap', 'sparse': 'Sparse', 'uniform': 'Random*'}
    for ax, title, n, fields, f in zip(axes, ['B   Evidence hits', 'D   Removal > recolor',
            'E   False passes corrected'], [139, 36, 32],
            [['joint', 'risk', 'full', 'CG', 'H'], ['joint', 'full', 'H', 'HH', 'high'],
             ['joint', 'uniform', 'conflict', 'wide_gap', 'sparse']],
            [lambda k: b['top']['methods'][k]['total'], lambda k: d[k]['color']['wins'],
             lambda k: v[k]['PENETRATION_PASS_to_REJECT']], strict=True):
        for j, k in enumerate(fields):
            val = int(f(k))
            ax.barh(-j, val, height=.57, color='#087b73' if not j else '#91a9c3')
            ax.text(val+n*.025, -j, f'{val}/{n}', va='center', size=9)
        ax.set_yticks(list(range(0, -len(fields), -1)), [labels[k] for k in fields])
        ax.set_xlim(0, n*1.3)
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc='left', size=11, weight='bold', color='#202f45')
    fig.text(.02, .055, 'B   V11 development set       D/E   18 controlled layouts, repeated actions'
             '       E   One fresh patch per history, exploratory       * Expected count', size=9)
    fig.savefig(here/'evidence.png', dpi=175)
