"""Post hoc normalization test. Four fixed G4 tickets, frozen G9 weights and prior.

Use the log mass ratio at full-image and purchased-set scale. Reusing only the
centre rays isolates the update possible without additional depth at those sites.
"""
import json
from pathlib import Path
import sys

import numpy as np

from .feedback import digest, seal
from .links import setup
from .posterior import outcomes
from .surface import view
from .surface_access import replay
from .surface_limit import ACCESS, sigmoid
from .surface_reply import POLICIES
from .surface_risk import (TRAINED, SEEDS, f, load_seals, center, read_service, score,
                           summaries, sensitivity, parent_loss, OBSERVATIONS)

CONTROLS = ('measured', 'center', 'reflected', 'pooled')
COLUMNS = ('brier', 'missed', 'false_free', 'false_contact', 'recovered',
           'new_miss', 'new_false', 'cleared_false')


def logit(p):
    p = np.asarray(p, dtype=float)
    f.check(np.isfinite(p).all() and ((p > 0) & (p < 1.)).all(), 'undefined log odds')
    return np.log(p)-np.log1p(-p)


def shifts(before, after):
    """Exact mass ratios, with the normalization domain as the only change."""
    local = logit(after)-logit(before)
    global_shift = np.log1p(-np.asarray(before, float))-np.log1p(-np.asarray(after, float))
    f.check(np.max(abs(global_shift-np.log1p(before*np.expm1(local)))) < 1.e-9, 'ratio identity')
    return global_shift, local


def predict(raw, proxy):
    p = raw['risk']
    f.check(np.array_equal(p, proxy['risk']) and np.array_equal(raw['q0'], proxy['q0']),
            'initial state mismatch')
    result = dict(risk=p)
    origin = logit(p)
    for domain, actual, base in zip(('global', 'local'), shifts(raw['q0'], raw['q1']),
                                    shifts(proxy['q0'], proxy['q1']), strict=True):
        # Reflect or pool only the innovation over the public centre, in log odds.
        innovation = actual - base
        deltas = (actual, base, base-innovation, base+innovation.mean(1, keepdims=True))
        for kind, delta in zip(CONTROLS, deltas, strict=True):
            result[domain+'_'+kind] = sigmoid(origin+delta)
    for kind, x in [('measured', raw), ('center', proxy)]:
        f.check(abs(result['global_'+kind]-x['measured']).max() < 1.e-5, 'full-image replay')
        result['global_'+kind] = x['measured']
    return result


def subset(p, before, held, mask):
    y, contact = held['y'], held['contact']
    if not mask.any():
        return dict(n=0)
    return outcomes(p[mask], before[mask], y[mask], contact[mask])


def conditional(held):
    free = ~held['y'] & ~held['contact']
    new = ~held['center'] & held['hit']
    none = ~held['center'] & ~held['hit']
    f.check(np.array_equal(held['residual'], none & held['y'])
            and (held['center'].astype(int)+new+none == 1).all(), 'partition')
    return dict(no_hint=none, new_hint=new, old_hint=held['center'],
                no_center=~held['center'], new_free=new & free, new_block=new & held['y'],
                new_contact=new & held['contact'])


def score_table(scores, held, actions):
    base = np.asarray(scores['risk'], float)
    summary = {}
    masks = conditional(held)
    for name, pred in scores.items():
        p = np.asarray(pred, float)
        before = score(p, base, actions, held)
        partial = {k: subset(p, base, held, m) for k, m in masks.items()}
        summary[name] = dict(total=before, conditional=partial)
        if name.endswith('_measured'):
            proxy = np.asarray(scores[name.replace('measured', 'center')], float)
            summary[name].update(
                vs_center=outcomes(p, proxy, held['y'], held['contact']),
                vs_center_no_hint=subset(p, proxy, held, masks['no_hint']),
                shift_vs_center=summaries(abs(p-proxy)),
                vs_center_parent=sensitivity(parent_loss(p, held['y']), parent_loss(proxy, held['y'])),
                vs_prior_parent=sensitivity(before['parents'], parent_loss(base, held['y'])))
    return summary


def treatment(meta, obs, paid, trained, control, device):
    result = {}
    for seed in SEEDS:
        actual = {k: paid[f'surface_{seed}_{k}'] for k in ('measured', 'risk', 'q0', 'q1')}
        public, _ = replay(trained, meta['files'], obs, paid['ids'], control, 'surface', seed, device)
        result[str(seed)] = predict(actual, public)
    avg = {k: np.mean([x[k] for x in result.values()], axis=0, dtype=float).astype(np.float32)
           for k in result[str(SEEDS[0])]}
    return dict(mean=avg, **result)


def main(out, public, trained, observed, access):
    device = setup()
    meta = load_seals(trained, public)
    f.check(digest(access/'done.json') == ACCESS, 'edition of purchased rows')
    archive = json.loads((access/'done.json').read_bytes())
    forecasts, files = {}, {}
    with np.load(public) as data:
        obs = view(data, device)
        actions = data['action']
        for k in POLICIES:
            path = access/f'blind_{k}.npz'
            f.check(digest(path) == archive['files'][path.name], 'purchased forecast')
            ids, reply = read_service(observed, k)
            with np.load(path) as paid:
                f.check(np.array_equal(ids, paid['ids']) and np.array_equal(reply, paid['reply']),
                        'original paid addresses')
                proxy = center(data, ids)
                f.check((proxy[..., 6] == 1).all() and (reply[..., 6] == 1).all(), 'common support')
                forecasts[k] = treatment(meta, obs, paid, trained, proxy, device)
            blind = out/f'blind_{k}.npz'
            flat = {name+'_'+s: value for name, pred in forecasts[k].items() for s, value in pred.items()}
            with blind.open('xb') as fp:
                np.savez_compressed(fp, ids=ids, **flat)
            files[blind.name] = digest(blind)
    print('sealed local forecasts', files, flush=True)

    methods = {}
    for k, tables in forecasts.items():
        path = access/f'score_{k}.npz'
        f.check(digest(path) == archive['files'][path.name], 'scoring input')
        with np.load(path) as paid:
            f.check(np.array_equal(tables['mean']['global_measured'], paid['path'][-1])
                    and np.array_equal(tables['mean']['risk'], paid['path'][0]),
                    'G9 global comparison drift')
            held = {field: paid[field] for field in ('y', 'contact', 'flip', 'hidden', 'residual',
                                                    'located', 'refute', 'center', 'hit')}
        report = score_table(tables['mean'], held, actions)
        seeds = {}
        for seed in SEEDS:
            scores = score_table(tables[str(seed)], held, actions)
            seeds[str(seed)] = {key: [v['total'][m] for m in COLUMNS] for key, v in scores.items()}
        methods[k] = dict(mean=report, seeds=seeds)
    seal(out, trained=TRAINED, service=OBSERVATIONS, access=ACCESS, policies=methods, files=files,
         columns=COLUMNS, scope='Fixed four. Geometry has a cost-free centre control. No permissions.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
