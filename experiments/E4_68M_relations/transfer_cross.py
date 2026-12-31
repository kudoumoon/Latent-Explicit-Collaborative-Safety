"""M18. Cross frozen point and surface alerts. OUT FIT SCORE. No refitting."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest, SIZE
from . import transfer_score as sc
from .curve_fit import pinned
from .signature_targets import save


POINTS = ('hy', 'geometry', 'shifted')
FACES = (*POINTS, 'equal')
PANELS = ('remote_eligible', 'core', 'F2', 'F5', 'F6')
METRICS = ('miss', 'false_free', 'false_contact', 'original_miss', 'original_false_free',
           'original_false_contact', 'swap_both', 'alt_both', 'group_exact', 'mixed_exact',
           'original_exact', 'stable_error')
# Only one input changes in each of the first two blocks. The joint contrasts
# cannot by themselves attribute the difference to either path.
CONTRASTS = {
    'change_point': [(f'hy_{s}', f'{p}_{s}') for s in FACES for p in POINTS[1:]],
    'change_surface': [(f'{p}_hy', f'{p}_{s}') for p in POINTS for s in FACES[1:]],
    'joint': [('hy_hy', k) for k in ('geometry_geometry', 'geometry_equal', 'shifted_shifted')],
}


def cross(z, methods, eligible):
    """An unresolved surface contributes no new alert. Keep its own -1 separately."""
    surfaces = {}
    crossed = {k: methods[k] for k in POINTS}
    for name in FACES:
        raw, ok = z[name+'__hit'], z[name+'__available']
        check(raw.dtype == ok.dtype == bool and raw.shape == (*methods['fixed'].shape, SIZE)
              and ok.shape == eligible.shape and not ok[~eligible].any(), 'surface arrays '+name)
        hit = raw.any(-1)
        check(not hit[~ok].any(), 'unsupported surface hit '+name)
        surfaces[name] = np.where(ok[:, None], hit, -1).astype(np.int8)
        for point in POINTS:
            # Starting with the saved point state also preserves F1 as -1.
            value = np.where(hit, 1, methods[point]).astype(np.int8)
            if point == name:
                check(np.array_equal(value, methods[point+'_pair']), 'diagonal replay '+point)
            crossed[point+'_'+name] = value
    check(np.array_equal(surfaces['equal'][:, 0] >= 0, z['surface_available'])
          and np.array_equal(np.where(methods['fixed'] == 1, 1, surfaces['equal']),
                             methods['equal_surface']), 'equal-weight replay')
    return crossed, surfaces


def inputs(out, fit, score):
    pins = dict(fit=pinned(out, fit), score=pinned(out, score))
    train, ref = [json.loads((d/'done.json').read_bytes()) for d in (fit, score)]
    check(ref['fit'] == pins['fit'] and train['data'] == ref['data'] == sc.ws.wide.DATA
          and train['group'] == ref['group'] == sc.ws.wide.GROUP and ref['prior'] == sc.PRIOR
          and ref['target'] == sc.ws.TARGET and sorted(train['methods']) == sorted(sc.METHODS),
          'M18 lineage')
    check(all(digest(d/'cases.npz') == m['files']['cases.npz']
              for d, m in ((fit, train), (score, ref))), 'case hashes')
    with np.load(fit/'cases.npz') as z, np.load(score/'cases.npz') as p:
        panel = {k: p[k] for k in (*sc.ws.partition.COLUMNS, 'fold', 'linked', 'eligible',
                                    'surface_available', 'y', 'contact', 'swap', 'alt')}
        y, contact = panel['y'], panel['contact']
        check(y.shape == contact.shape == sc.ws.SHAPE and y.dtype == contact.dtype == bool
              and not (y & contact).any() and panel['linked'].dtype == bool, 'score roster')
        fold, linked, _ = sc.ws.partition.design(panel)
        check(np.array_equal(panel['fold'], fold) and np.array_equal(panel['linked'], linked)
              and np.array_equal(panel['family'] == 3, np.arange(len(y)) < 39), 'fold roster')
        methods, ok, face = sc.validate(z, panel)
        check(np.array_equal(ok, panel['eligible']) and np.array_equal(face, panel['surface_available'])
              and all(np.array_equal(v, p[k]) for k, v in methods.items()), 'FIT/SCORE alignment')
        crossed, surfaces = cross(z, methods, ok)
    masks = sc.ws.panels(panel)
    masks['remote_eligible'] = masks['remote'] & ok
    check([int(masks[k].sum()) for k in PANELS] == [89, 39, 48, 39, 36]
          and int(masks['remote'].sum()) == 104 and int(ok.sum()) == 162
          and all(sc.roster(panel, masks[k]) == ref['panels'][k]['roster'] for k in PANELS),
          'panel roster')
    return pins, panel, crossed, surfaces, {k: masks[k] for k in PANELS}, ref


def summarize(panel, crossed, mask, reference=None):
    """Restrict histories before forming units. A pair or event must remain complete."""
    check(not (mask & ~panel['eligible']).any(), 'ineligible camera')
    rows = {k: np.where(mask[:, None], v, -1) for k, v in crossed.items()}
    values = sc.measurements(panel, rows)
    names = list(rows)
    scores = {k: {} for k in names}
    changes = {k: {a+'_vs_'+b: {} for a, b in pairs} for k, pairs in CONTRASTS.items()}
    counts = {}
    for key in METRICS:
        history, valid, outcome = values[key]
        check((valid == valid[:1]).all(), 'different supports')
        use = valid[0]
        counts[key] = int(use.sum())
        component = panel['component'][history[use]]
        observed = outcome[:, use]
        for k, total in zip(names, observed.sum(1), strict=True):
            scores[k][key] = int(total)
        success = observed if key.endswith(('_exact', '_both')) else ~observed
        for field, pairs in CONTRASTS.items():
            for a, b in pairs:
                first, second = success[names.index(a)], success[names.index(b)]
                gain, loss = first & ~second, ~first & second
                changes[field][a+'_vs_'+b][key] = [
                    int(gain.sum()), int(loss.sum()), len(np.unique(component[gain])),
                    len(np.unique(component[loss]))]
    if reference is not None:
        replay = {p: p for p in POINTS} | {p+'_'+p: p+'_pair' for p in POINTS}
        check(all(reference['denominators'][k] == counts[k] for k in counts)
              and all(reference['methods'][old][k] == scores[new][k]
                      and reference['methods'][old]['missing'][k] == 0
                      for new, old in replay.items() for k in counts), 'panel score replay')
    return dict(histories=int(mask.sum()), denominators=counts, methods=scores, **changes)


def report(panel, crossed, surfaces, mask, reference=None):
    available = {name: x[:, 0] >= 0 for name, x in surfaces.items()}
    common = mask & np.logical_and.reduce(list(available.values()))
    y, contact = panel['y'], panel['contact']
    unresolved = {}
    for name, ok in available.items():
        absent = mask & ~ok
        unresolved[name] = dict(histories=int(absent.sum()), danger=int(y[absent].sum()),
                                free=int((~(y | contact))[absent].sum()),
                                contact=int(contact[absent].sum()))
    return dict(unresolved=unresolved, full=summarize(panel, crossed, mask, reference),
                common=summarize(panel, crossed, common))


def main(out, fit, score):
    pins, panel, crossed, surfaces, masks, ref = inputs(out, fit, score)
    panels = {k: report(panel, crossed, surfaces, mask, ref['panels'][k])
              for k, mask in masks.items()}
    cases = {**panel, **crossed, **{k+'_surface': v for k, v in surfaces.items()}}
    files = {'cases.npz': save(out, 'cases.npz', **cases)}
    result = dict(**pins, script=digest(Path(__file__)), files=files, panels=panels,
                  scope='Frozen M18 training-side screens. No physical proof or permission. '
                        'Name order is point_surface. A single name is point only. '
                        'Unresolved surfaces leave point alarms unchanged. Common requires '
                        'all four surfaces for every history in a unit. Panels overlap.',
                  comparisons='A_vs_B gives [gains, losses, components with gain, components '
                              'with loss]. A gain corrects an error. Components can have both. '
                              'Joint changes confound both paths. All arms retain fixed alerts.')
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, separators=(',', ':'), allow_nan=False)
    print('remote_eligible', panels['remote_eligible']['full']['methods'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
