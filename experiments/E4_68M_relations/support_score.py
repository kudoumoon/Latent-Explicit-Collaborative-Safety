"""M19. OUT FIT PRIOR. Score remote camera-compatible development histories only."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import signature_targets, support_fit as fit, transfer_score as ts
from .curve_fit import pinned

PRIOR = '658e5a8f764fe755801b4f7d6d9fb16154054acb090fe7a378714a71ac0056ec'
OLD = ('hy_pair', 'geometry_pair', 'hy', 'fixed')
KEYS = ('miss', 'false_free', 'false_contact', 'original_miss', 'original_false_free',
        'original_false_contact', 'mixed_exact', 'group_exact', 'stable_error', 'swap_both',
        'alt_both', 'original_exact')
GUARD = ('miss', 'false_free', 'false_contact', 'original_miss', 'mixed_exact')


def inputs(out, model, prior):
    pins = dict(model=pinned(out, model), prior=pinned(out, prior))
    train, ref = [json.loads((p/'done.json').read_bytes()) for p in (model, prior)]
    check(pins['prior'] == PRIOR and train['frozen'] == ref['fit'] == fit.FROZEN and
          train['methods'] == [*fit.METHODS, *fit.CHOICES], 'support dependencies')
    check(all(digest(d/'cases.npz') == m['files']['cases.npz']
              for d, m in ((model, train), (prior, ref))), 'case hashes')
    with np.load(model/'cases.npz') as z, np.load(prior/'cases.npz') as p:
        panel = {k: p[k] for k in (*ts.ws.partition.COLUMNS, 'fold', 'linked', 'eligible',
                                  'surface_available', 'y', 'contact', 'swap', 'alt')}
        fold, linked, _ = ts.ws.partition.design(panel)
        mask = ~linked & panel['eligible']
        check(np.array_equal(panel['fold'], fold) and np.array_equal(panel['linked'], linked)
              and mask.sum() == 89 and not mask[:39].any()
              and not np.isin(panel['component'][mask], panel['component'][:39]).any(),
              'asset exclusion')
        ids = z['ids']
        check(np.array_equal(ids, np.flatnonzero(panel['eligible'])) and
              np.array_equal(panel['surface_available'][ids], z['face']), 'history alignment')
        methods = {'old_'+k: p[k] for k in OLD}
        for k in train['methods']:
            alarm = np.full(mask.shape+(34,), -1, np.int8)
            check(z[k].dtype == np.int8 and np.isin(z[k], (0, 1)).all(), 'prediction')
            alarm[ids] = z[k]
            if k in fit.CHOICES:
                expected = np.where(z['face'][:, None], p['equal_surface'][ids], p[k[7:]][ids])
                check(np.array_equal(expected, alarm[ids]), 'selection control')
            methods[k] = alarm
    return pins, panel, methods, mask, ref['panels']['remote_eligible']


def compare(values, names, mask):
    controls = ['old_hy_pair', 'select_hy', 'select_geometry', 'geometry', 'shifted',
                'mass', 'count', 'add', 'roll']
    changes = {k: {} for k in controls}
    scores = {k: {} for k in names}
    denom = {}
    for k in KEYS:
        anchor, valid, event = values[k]
        use = mask[anchor]
        check(valid[:, use].all(), 'excluded prediction')
        denom[k] = int(use.sum())
        for name, count in zip(names, event[:, use].sum(1), strict=True):
            scores[name][k] = int(count)
        success = event[:, use] if k.endswith(('_exact', '_both')) else ~event[:, use]
        a = success[names.index('hy')]
        for key in controls:
            b = success[names.index(key)]
            changes[key][k] = [int((a & ~b).sum()), int((b & ~a).sum())]
    return dict(methods=scores, denominators=denom, paired=changes)


def gate(delta):
    net = [delta[k][0]-delta[k][1] for k in GUARD[:3]]
    return bool(min(net) >= 0 and max(net) > 0 and delta['original_miss'][1] == 0 and
                delta['mixed_exact'][0] > delta['mixed_exact'][1])


def main(out, model, prior):
    pins, panel, methods, mask, ref = inputs(out, model, prior)
    val = ts.measurements(panel, methods)
    names = list(methods)
    full = compare(val, names, mask)
    check(all(full['denominators'][k] == ref['denominators'][k] and
              all(full['methods']['old_'+m][k] == ref['methods'][m][k] for m in OLD)
              for k in KEYS), 'M18 replay')
    comps = np.unique(panel['component'][mask])
    one_out = {}
    for c in comps:
        row = compare(val, names, mask & (panel['component'] != c))['paired']['old_hy_pair']
        one_out[str(c)] = {k: row[k] for k in GUARD}
    ready = gate(full['paired']['old_hy_pair']) and all(map(gate, one_out.values()))
    examples = {}
    y, contact = panel['y'], panel['contact']
    for k, truth in dict(danger=y, free=~(y | contact), contact=contact).items():
        want = mask[:, None] & truth & (methods['hy'] != methods['old_hy_pair'])
        examples[k] = {kind: np.argwhere(want & which).tolist() for kind, which in
                       [('gain', methods['hy'] == y), ('loss', methods['hy'] != y)]}
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', rows=np.flatnonzero(mask),
                                                **{k: v[mask] for k, v in methods.items()})}
    panels = {'F'+str(f): compare(val, names, mask & (panel['family'] == f))['methods']
              for f in (2, 5, 6)}
    seal(out, **pins, script=digest(Path(__file__)), files=files, result=full,
         families=panels, without_component=one_out, passes=ready, examples=examples,
         scope='Discovery only, 89 histories excluded from F3 components. Each comparison '
               'is proposed hy vs named arm, [gains, losses]. No decision or clearance claim.')
    print('predeclared gate', ready, full['methods']['hy'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
