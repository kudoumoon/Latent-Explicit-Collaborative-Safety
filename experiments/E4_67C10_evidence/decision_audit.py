"""C10-H retrospective alert accounting. Never authorizes or rejects movement."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.metrics import LENGTH
from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from .corridor import PREP


ROOT = Path('docs/goal/E4_67C10')
P, H = 12, 3
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1
FIXED = {'P_switch_H': (9, P), 'H_switch_P': (6, H),
         'P_add_H': (13, P), 'H_add_P': (7, H),
         'both_union_vs_P': (15, P), 'both_union_vs_H': (15, H)}
FAMILIES = {
    'all': np.arange(16),
    'keep_P_without_hit': np.flatnonzero((np.arange(16) & 10) == 8),
    'ignore_hit': np.array([0, H, P, 15])
}
COLUMNS = [label + '_' + value for label in ('free', 'block', 'contact')
           for value in ('added', 'dropped', 'net')]


def contingency(y, gate, h, p, support, hit, scene):
    """Table axes are scene, original alarms, evidence availability, outcome."""
    valid = (LENGTH > 0) & gate
    require(not (hit & ~support).any(), 'hit without D support')
    groups = np.broadcast_to(scene[:, None, None], y.shape)
    origin = h.astype(int) + 2*p
    available = support.astype(int) + hit
    shape = (len(np.unique(scene)), 4, 3, 3)
    idx = np.ravel_multi_index((groups[valid], origin[valid], available[valid], y[valid]), shape)
    return np.bincount(idx, minlength=np.prod(shape)).reshape(shape)


def cells(table):
    """Only disagreement cells can be changed by the enumerated policies."""
    return np.stack([v for arm in (1, 2) for v in
                     (table[:, arm, 2], table[:, arm, :2].sum(1))], axis=1)


def changes(grid, reference):
    """Return [scene, rule, class, added/dropped/net] relative to one head."""
    diff = BITS-BITS[reference]
    movement = np.stack([diff > 0, diff < 0, diff], axis=-1)
    return np.einsum('skc,rkm->srcm', grid, movement)


def choose(total, family):
    """An explicitly label-dependent, optimistic bound restricted to this family."""
    allowed = [int(k) for k in family if total[k, 0, 2] <= 0]
    return min(allowed, key=lambda k: (-total[k, 1, 2], total[k, 0, 2],
                                       total[k, :2, :2].sum(), k))


def summarize(rows):
    return dict(total=rows.sum(0).ravel().tolist(),
                scene_free_increase=int((rows[:, 0, 2] > 0).sum()),
                scene_block_gain=int((rows[:, 1, 2] > 0).sum()),
                scene_block_loss=int((rows[:, 1, 2] < 0).sum()),
                by_scene=rows.reshape(len(rows), -1).tolist())


def optimistic(delta, family):
    total = delta.sum(0)
    rule = choose(total, family)
    # Remove the entire held-out scene, including its FREE cost, before choosing.
    held = [choose(total-row, family) for row in delta]
    transfer = delta[np.arange(len(held)), held]
    return dict(rule=rule, apparent=total[rule].ravel().tolist(),
                leave_scene_rules=held, transfer=summarize(transfer))


def audit(table):
    grid = cells(table)
    delta = {origin: changes(grid, origin) for origin in (P, H)}
    fixed = {name: summarize(delta[origin][:, rule]) for name, (rule, origin) in FIXED.items()}
    bound = {name: optimistic(delta[P], family) for name, family in FAMILIES.items()}
    totals = table.sum(0)
    return dict(contingency=totals.tolist(), disagreement_cells=grid.sum(0).tolist(),
                disagreement_unresolved=totals[1:3, :2].sum((0, 1)).tolist(),
                both_quiet=totals[0].sum(0).tolist(),
                fixed=fixed, all_vs_P=delta[P].sum(0).reshape(16, -1).tolist(),
                label_optimistic_vs_P=bound)


def registered(stage, task):
    with (ROOT/stage/'runs.csv').open() as f:
        row, = [row for row in csv.DictReader(f) if row['task'] == task]
    require(row['exit'] == '0' and row['evidence'] == 'done.json', 'registered completion')
    return row['evidence_sha256']


def sealed(folder):
    require((folder/'exit').read_text().strip() == '0', 'upstream exit')
    meta = json.loads((folder/'done.json').read_bytes())
    require(sha(folder/'cases.npz') == meta['cases']
            and sha(folder/'summary.json') == meta['summary'], 'upstream digests')
    return meta, json.loads((folder/'summary.json').read_bytes())


def check_risk(b):
    y, gate = b['y'], b['gate']
    require(y.shape == gate.shape == (30, 3, 34) and gate.dtype == bool
            and y.dtype.kind in 'iu' and np.isin(y, [0, 1, 2]).all(), 'B outcomes')
    live = (LENGTH > 0) & gate
    require((~gate).sum() == 12 and np.bincount(y[live]).tolist() == [2719, 228, 11]
            and (y[..., 1] == 0).all(), 'B denominators')
    h, p = b['H_paired'], b['physical_paired']
    require(all(a.shape == y.shape and a.dtype == np.float64 and np.isfinite(a).all()
                for a in (h, p)), 'B scores')
    h, p = h >= 0, p >= 0
    require([np.bincount(y[live & alarm]).tolist() for alarm in (h, p)]
            == [[138, 143, 8], [138, 146, 6]], 'B alarms')
    return y, gate, h, p


def check_cross(f, summary, y, gate, h, p):
    ix, scene, support = f['ix'], f['scene'], f['support']
    require(ix.shape == y.shape and ix.dtype.kind in 'iu'
            and np.array_equal(np.sort(ix.ravel()), np.arange(y.size))
            and scene.shape == (30,) and scene.dtype.kind in 'iu'
            and np.array_equal(np.unique(scene), np.arange(22)), 'F index')
    require(support.shape == y.shape and support.dtype == bool and support.sum() == 342
            and not support[..., 1].any() and summary['pools']['block'] == 342
            and summary['gross_pixels'] == 2970*144, 'D coverage or F budget')
    ids = np.broadcast_to(scene[:, None, None], y.shape)
    require(np.bincount(ids[support], minlength=22).tolist() == summary['scene_support'],
            'F scene support')
    masks = {arm+'_'+status: group & (LENGTH > 0) & gate & (y == label)
             for arm, group in [('H_only', h & ~p), ('physical_only', p & ~h)]
             for label, status in enumerate(('free', 'block'))}
    require([int(m.sum()) for m in masks.values()] == [68, 19, 68, 22]
            and all(np.array_equal(f[name], m) for name, m in masks.items()), 'F alignment')
    methods = summary['methods']
    require(methods and set(k for k in f.files if k.startswith('counts_'))
            == {'counts_'+k for k in methods}, 'F method list')
    hits = {}
    for name, report in methods.items():
        count = f['counts_'+name]
        require(count.shape == y.shape and count.dtype == np.int32
                and count.min() >= 0 and count.max() <= 144, 'F count bounds')
        hit = count > 0
        require(not (hit & ~support).any() and count.sum() == report['confirmed_points']
                and hit.sum() == report['hits']
                and np.bincount(ids[hit], minlength=22).tolist() == report['by_scene']
                and {k: int(hit[m].sum()) for k, m in masks.items()} == report['strata_hits'],
                'F hit reconciliation')
        hits[name] = hit
    return ix, scene, support, hits


def main(out, risk, cross):
    b_pin = registered('B', 'cx27riskscore')
    parts = [registered('D', f'cx27part{i}') for i in range(3)]
    require(sha(risk/'done.json') == b_pin, 'B identity')
    sealed(risk)
    meta, summary = sealed(cross)
    require(meta['parts'] == parts and meta['risk'] == b_pin and meta['prep'] == PREP,
            'F provenance')
    with np.load(risk/'cases.npz', allow_pickle=False) as b:
        y, gate, h, p = check_risk(b)
    with np.load(cross/'cases.npz', allow_pickle=False) as f:
        ix, scene, support, hits = check_cross(f, summary, y, gate, h, p)
    arrays = dict(y=y, gate=gate, H=h, P=p, ix=ix, scene=scene, support=support)
    arrays.update({'hit_'+name: x for name, x in hits.items()})
    def evaluate(x):
        return audit(contingency(y, gate, h, p, support, x, scene))
    report = dict(scope='retrospective_dev_alarms_only', classes=['free', 'block', 'contact'],
                  origins=['quiet', 'H_only', 'physical_only', 'both'],
                  evidence=['no_D', 'D_missed', 'hit'], columns=COLUMNS,
                  bit_order=['H_hit', 'H_miss', 'P_hit', 'P_miss'], fixed_rules=FIXED,
                  counts=[2719, 228, 11], stop=90, navigation_excluded=12,
                  full_D=evaluate(support), methods={k: evaluate(x) for k, x in hits.items()})
    with (out/'cases.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    save(out/'summary.json', report)
    save(out/'done.json', dict(cases=sha(out/'cases.npz'), summary=sha(out/'summary.json'),
                              risk=b_pin, parts=parts, cross=sha(cross/'done.json')))
    print('audited D and', len(hits), 'F methods on frozen alert disagreements')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
