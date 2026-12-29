"""C9-C paired dev scoring. No learning and no conditioning a rate on predictions."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from .metrics import TOL, _rectangles, _summary, evaluate
from .physical import verify_input
from .prepare import save, sha
from .score import absolute, dispatch, paired, read_scores


METHODS = ('constant', 'kinematics', 'address', 'H_local', 'H_shift', 'H_global',
           'template_local', 'Z_local', 'H_local_replace', 'H_local_roll')


def read_panel(info, folders):
    require(len(folders) == 3, 'need A, B and C forecasts')
    a, b, c = (read_scores(p, info, stage) for p, stage in zip(folders, 'ABC'))
    require(set(c) == set(METHODS), 'source contrasts')
    scores = dict(local=a['local'], B_H_local=b['H_local'], **c)
    for key, s in scores.items():
        require(s.shape == (90, 34) and s.dtype == np.float64 and np.isfinite(s).all(),
                'development logits '+key)
    folder = folders[-1]
    identity = json.loads((folder/'done.json').read_bytes())
    require(identity['inputs'][:2] == [sha(p/'done.json') for p in folders[:2]], 'base files')
    require(sha(folder/'support.npz') == identity['support'], 'support hash')
    with np.load(folder/'support.npz', allow_pickle=False) as f:
        require(set(f.files) == {'counts', 'contrast'}, 'support fields')
        n, distinct = f['counts'], f['contrast']
    require(n.shape == (90,) and n.dtype.kind in 'iu' and np.all(n >= 0)
            and distinct.shape == (90, 34) and distinct.dtype == bool, 'support schema')
    require([int((n == j).sum()) for j in (0, 1)] == [12, 52] and n.sum() == 106,
            'C0 coverage')
    for key in METHODS:
        require(np.array_equal(c[key][n == 0], a['local'][n == 0]), 'no track '+key)
    return scores, n, distinct


def binding(scores, y, gate, scenes, counts, contrast):
    """All arrays already use the evaluator's raw action and history order.

    A structural opportunity needs a physical D spread above 1e-12 in at
    least one of the four cells. Measure the actual frozen roll response
    separately. A change in a prediction never determines eligibility.
    """
    require(counts.shape == y.shape[:2] and contrast.shape == y.shape
            and contrast.dtype == bool and not contrast[counts < 2].any(), 'source alignment')
    h, roll = scores['H_local'], scores['H_local_roll']
    require(np.array_equal(h[counts < 2], roll[counts < 2]), 'single track roll')
    name, rect, opposite = next(_rectangles(y, gate))
    require(name == 'main' and not opposite, 'main panel')
    g, p, i, j, a, b = rect
    ids = {}
    units = np.asarray([ids.setdefault(k, len(ids)) for k in scenes], dtype=int)

    def denominator(mask):
        return dict(rectangles=int(mask.sum()), pairs=len(np.unique((3*g+p)[mask])),
                    groups=len(np.unique(g[mask])), scenes=len(np.unique(units[g[mask]])))

    def any_cell(mask):
        return mask[g, i, a] | mask[g, i, b] | mask[g, j, a] | mask[g, j, b]

    multi = (counts[g, i] >= 2) | (counts[g, j] >= 2)
    possible = any_cell(contrast)
    changed = np.abs(h-roll) > TOL
    alarm_flip = (h >= 0) != (roll >= 0)
    panels = {}
    for key, mask in [('full', np.ones(len(g), dtype=bool)), ('multi', multi),
                      ('distinct', possible)]:
        rows = tuple(v[mask] for v in rect)
        methods = {}
        for method, s in scores.items():
            stats = _summary(s, rows, False, False, units, 3*len(scenes))
            methods[method] = dict(primary=stats['rate']['primary'],
                                   wins=stats['counts']['primary'],
                                   four_correct=stats['rate']['four_correct'])
        delta = {k: methods['H_local']['primary']-r['primary'] if mask.any() else None
                 for k, r in methods.items() if k != 'H_local'}
        panels[key] = dict(n=denominator(mask), methods=methods, primary_delta=delta,
                           roll_changed=denominator(mask & any_cell(changed)),
                           roll_alarm_flip=denominator(mask & any_cell(alarm_flip)))
    return dict(panels=panels, cells_including_stop=int(y.size),
                multi_histories=int((counts >= 2).sum()), contrast_cells=int(contrast.sum()),
                changed_cells=int(changed.sum()), changed_histories=int(changed.any(axis=2).sum()),
                flip_cells=int(alarm_flip.sum()))


def main(data, prep, out, folders):
    scores, counts, contrast = read_panel(verify_input(prep), folders)
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    require(np.all(ix//34 == ix[:, :, :1]//34), 'within history order')
    ordered = {k: s.ravel()[ix] for k, s in scores.items()}
    support = binding(ordered, y, gate, scenes, counts[ix[:, :, 0]//34], contrast.ravel()[ix])
    report = {}
    for name, s in ordered.items():
        r = evaluate(s, y, gate, scenes)
        actual = [r[k]['n']['pairs'] for k in
                  ('main', 'a0', 'reverse', 'reverse_a0_free', 'reverse_mirror', 'a0_reverse')]
        require(actual == [59, 56, 8, 3, 4, 7], 'independent structural census')
        full = support['panels']['full']
        require(all(r['main']['n'][k] == v for k, v in full['n'].items())
                and full['n']['rectangles'] == 415
                and r['main']['rate']['primary'] == full['methods'][name]['primary'],
                'unchanged main panel')
        r['absolute'] = absolute(s, y, gate, False)
        report[name] = r
    pairs = {'H_local-'+k: paired(report['H_local'], r)
             for k, r in report.items() if k != 'H_local'}
    summary = {k: dict(main=r['main']['rate'], n=r['main']['n'], absolute=r['absolute'])
               for k, r in report.items()}
    files = dict(analysis=report, contrasts=pairs, summary=summary, binding=support)
    for name, result in files.items():
        save(out/(name+'.json'), result)
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in folders],
                               **{k: sha(out/(k+'.json')) for k in files}))
    print('verified', len(report), 'methods', len(pairs), 'contrasts')


if __name__ == '__main__':
    data, prep, out, *folders = map(Path, sys.argv[1:])
    main(data, prep, out, folders)
