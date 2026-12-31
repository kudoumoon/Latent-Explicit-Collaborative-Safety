"""M18. Offline train-side screening only. OUT FIT DATA GROUP TARGET PRIOR.

Keep cases.npz and components.json.gz private. No localization or source labels
are available for the extra histories. Never infer them from the alarm state.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import wide_score as ws
from .curve_fit import pinned


PRIOR = '967a56c8a245f323aeda546d0f0b37e9993f661f55e5b42e0d8accd87d5ad517'
METHODS = ('fixed', 'geometry', 'hy', 'shifted', 'geometry_pair', 'hy_pair',
           'shifted_pair', 'equal_surface', 'geometry_zero', 'geometry_recent')
OLD = dict(m3_hy_core='bound_core', m3_hy_all='bound_all', m3_geometry_core='geometry_core')
CONTRASTS = [('hy_pair', k) for k in ('hy', 'geometry_pair', 'shifted_pair', 'fixed',
                                      'equal_surface', *OLD)] + [
    ('hy', 'geometry'), ('hy', 'shifted'), ('geometry_pair', 'geometry'),
    ('geometry', 'geometry_zero'), ('geometry', 'geometry_recent')]


def validate(z, labels):
    """Check coverage independently of the values of the target actions."""
    ok, face = z['eligible'], z['surface_available']
    check(np.array_equal(z['fold'], labels['fold']) and ok.dtype == face.dtype == bool
          and np.array_equal(ok, labels['family'] != 1) and face.shape == ok.shape
          and not face[~ok].any(), 'fold or camera coverage')
    methods = {k: z[k] for k in METHODS}
    for name, pred in methods.items():
        check(pred.shape == labels['y'].shape and pred.dtype == np.int8
              and np.isin(pred, (-1, 0, 1)).all(), 'alert states '+name)
        missing = ~ok[:, None]
        if name == 'equal_surface':
            missing = missing | (~face[:, None] & (methods['fixed'] != 1))
        check(((pred == -1) == missing).all(), 'unavailable alerts '+name)
    for name in ('hy', 'geometry', 'shifted'):
        check((methods[name+'_pair'] >= methods[name]).all(), 'suppressed point alarm')
    check(all((v[methods['fixed'] == 1] == 1).all() for v in methods.values()),
          'suppressed fixed alarm')
    return methods, ok, face


def inputs(out, fit, data, group, target, prior):
    keys = {k: pinned(out, p) for k, p in [('fit', fit), ('prior', prior)]}
    check(keys['prior'] == PRIOR, 'M3 edition')
    train, old = [json.loads((p/'done.json').read_bytes()) for p in (fit, prior)]
    check(train['data'] == ws.wide.DATA and train['group'] == ws.wide.GROUP
          and sorted(train['methods']) == sorted(METHODS), 'transfer edition')
    check(all(digest(path/'cases.npz') == meta['files']['cases.npz']
              for path, meta in ((fit, train), (prior, old))), 'case hashes')
    action, labels, _, _ = ws.inputs(data, group, target)
    pairs = ws.comparisons(action, labels['y'], labels['group'])
    with np.load(fit/'cases.npz') as z:
        methods, eligible, face = validate(z, labels)
    with np.load(prior/'cases.npz') as p:
        check(all(np.array_equal(p[k], v) for k, v in {**labels, **pairs}.items()),
              'M3 history or pair alignment')
        for name, prefix in OLD.items():
            risk = p[prefix+'_mean_risk']
            check(risk.shape == ws.SHAPE and ((risk >= 0) & (risk <= 1)).all(), 'M3 probability')
            methods[name] = (risk >= .5).astype(np.int8)
    return keys, dict(**labels, **pairs, eligible=eligible, surface_available=face), methods, old


def measurements(panel, methods):
    """Each unit has an anchor history, completeness flag and measured outcome per method."""
    y, contact, group = (panel[k] for k in ('y', 'contact', 'group'))
    pred = np.stack(list(methods.values()))
    seen, alarm = pred >= 0, pred == 1
    original = np.arange(y.shape[1]) == 0
    values = {}
    for name, use, flag in [('miss', y, ~alarm), ('false_free', ~(y | contact), alarm),
                            ('false_contact', contact, alarm)]:
        for prefix, mask in [('', use), ('original_', use & original)]:
            values[prefix+name] = np.where(mask)[0], seen[:, mask], flag[:, mask]

    for name in ('swap', 'alt'):
        i, a, j, b = panel[name].T
        check((group[i] == group[j]).all() and (y[i, a] & ~y[j, b]).all(), 'pair alignment')
        valid = seen[:, i, a] & seen[:, j, b]
        both = alarm[:, i, a] & ~alarm[:, j, b]
        values[name+'_both'] = i, valid, both
        if name == 'swap':
            values['original_swap_both'] = i[a == 0], valid[:, a == 0], both[:, a == 0]

    # Every event contributes exactly one unit per action, even with two dangerous
    # histories and two legal histories (which give four correlated swap pairs).
    events = [np.flatnonzero(group == g) for g in np.unique(group)]
    for ids in events:
        check(len(ids) in (3, 4) and all(np.unique(panel[k][ids]).size == 1 for k in
              ('component', 'parent', 'family', 'eligible')), 'split event')
    anchor = np.array([ids[0] for ids in events])
    size = np.array(list(map(len, events)))[:, None]
    mixed = np.stack([y[h].any(0) & ~y[h].all(0) for h in events])
    valid = np.stack([seen[:, h].all(1) for h in events], axis=1)
    exact = np.stack([(alarm[:, h] == y[h]).all(1) for h in events], axis=1)
    split = np.stack([alarm[:, h].any(1) & ~alarm[:, h].all(1) for h in events], axis=1)
    masks = dict(group_exact=True, triple_exact=size == 3, quad_exact=size == 4,
                 mixed_exact=mixed, original_exact=original, original_mixed_exact=mixed & original,
                 stable_error=~mixed, stable_false_alarm=~mixed & ~y[anchor],
                 stable_miss=~mixed & y[anchor], stable_flip=~mixed)
    for name, mask in masks.items():
        use = np.broadcast_to(mask, mixed.shape)
        flag = split if name == 'stable_flip' else exact if name.endswith('_exact') else ~exact
        values[name] = anchor[np.where(use)[0]], valid[:, use], flag[:, use]
    return values


def summarize(values, names, mask):
    """Loss means a previously correct unit became incorrect on common support."""
    denom = {}
    scores = {k: dict(missing={}) for k in names}
    changes = {f'{a}_vs_{b}': {} for a, b in CONTRASTS}
    for key, (history, valid, event) in values.items():
        use = mask[history]
        denom[key] = int(use.sum())
        counted = (valid & event & use).sum(1)
        missing = (~valid & use).sum(1)
        for j, name in enumerate(names):
            scores[name][key] = int(counted[j])
            scores[name]['missing'][key] = int(missing[j])
        success = event if key.endswith(('_exact', '_both')) else ~event
        for a, b in CONTRASTS:
            i, j = names.index(a), names.index(b)
            common = use & valid[i] & valid[j]
            changes[f'{a}_vs_{b}'][key] = [int((common & success[i] & ~success[j]).sum()),
                                            int((common & ~success[i] & success[j]).sum()),
                                            int(common.sum())]
    return dict(denominators=denom, methods=scores, paired=changes)


def roster(panel, mask):
    return dict(histories=int(mask.sum()), candidates=int(mask.sum()*panel['y'].shape[1]),
                eligible=int((mask & panel['eligible']).sum()),
                surface_available=int((mask & panel['surface_available']).sum()),
                **{k: len(np.unique(panel[k][mask])) for k in ('component', 'parent', 'group')})


def examples(panel, methods, mask):
    """First row-major repair and regression per observed truth for the remote panel."""
    y, contact = panel['y'], panel['contact']
    out = {}
    for ref in ('hy', 'geometry_pair', 'shifted_pair'):
        a, b = methods['hy_pair'], methods[ref]
        changed = mask[:, None] & (a >= 0) & (b >= 0) & (a != b)
        out[ref] = {}
        for key, truth in [('danger', y), ('free', ~(y | contact)), ('contact', contact)]:
            for label, direction in [('gain', a == y), ('loss', a != y)]:
                out[ref][key+'_'+label] = np.argwhere(changed & truth & direction)[:1].tolist()
    return out


def main(out, fit, data, group, target, prior):
    keys, panel, methods, old = inputs(out, fit, data, group, target, prior)
    names = list(methods)
    values = measurements(panel, methods)
    masks = ws.panels(panel)
    for k in ('all', 'remote', 'linked'):
        masks[k+'_eligible'] = masks[k] & panel['eligible']
    panels = {k: dict(roster=roster(panel, mask), **summarize(values, names, mask))
              for k, mask in masks.items()}
    check([panels[k]['roster']['histories'] for k in ('all', 'all_eligible', 'remote',
          'remote_eligible', 'core', 'F1')] == [195, 162, 104, 89, 39, 33], 'coverage')
    for k in old['roster']:
        for name, prefix in OLD.items():
            arm, dose = prefix.split('_')
            expected = old['scores'][arm][dose]['mean'][k]['micro']
            check(all(panels[k]['methods'][name][m] == expected[m] and
                      panels[k]['denominators'][m] == old['denominators'][k][m]['n']
                      for m in panels[k]['denominators'] if m in expected), 'M3 replay '+k)
    detail, paired = {}, {}
    for field in ('component', 'parent', 'group'):
        detail[field], paired[field] = {}, {}
        for ident in np.unique(panel[field]):
            mask = panel[field] == ident
            row = summarize(values, names, mask)
            paired[field][int(ident)] = row.pop('paired')
            detail[field][int(ident)] = dict(roster=roster(panel, mask), **row)
    files = ws.save_private(out, detail, paired, {**panel, **methods})
    remote = masks['remote']
    by_component = {int(i): {k: v for k, v in paired['component'][int(i)].items()
                              if k in ('hy_pair_vs_hy', 'hy_pair_vs_geometry_pair',
                                       'hy_pair_vs_shifted_pair', 'hy_vs_geometry')}
                    for i in np.unique(panel['component'][remote])}
    result = dict(**keys, data=ws.wide.DATA, group=ws.wide.GROUP, target=ws.TARGET,
                  script=digest(Path(__file__)), files=files, panels=panels,
                  remote_by_component=by_component, remote_examples=examples(panel, methods, remote),
                  scope='HSSD Diverse train. Frozen grouped predictions. Screening only. '
                        'No physical attribution or action permission. F3 is core.',
                  scoring='Full denominators. Missing counts excluded from outcomes. M3 mean '
                          'risk >= 0.5 includes F1. Eligible panels remove F1 for all methods. '
                          'Surface coverage separate from screening. Group = event and action. '
                          'Exact requires all histories correct. Mixed = both BLOCK and legal. '
                          'Stable error = any mistake on uniform truth, flip = discordant alarms. '
                          'Paired [gain, loss, jointly observed]. Examples [history, action], '
                          'first per truth and direction for hy_pair vs reference.')
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, separators=(',', ':'), allow_nan=False)
    print('remote hy_pair', panels['remote']['methods']['hy_pair'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
