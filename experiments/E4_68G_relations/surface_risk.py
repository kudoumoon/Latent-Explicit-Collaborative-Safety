"""G9 score only. Compare five frozen forecasts against paid historical replies.

No scoring table or contact label is passed into reprocess() or the physical service.
The case table stays in the private run. No score here can license a movement.
"""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook, score as f
from .compare import sensitivity
from .feedback import digest, seal
from .learn import prior
from .posterior import outcomes
from .surface_fit import OBSERVATIONS, read_service
from .surface_points import MODES, SEEDS, verify
from .switches import PRIOR, REPLIES, TARGETS

TRAINED = 'af57a4fd8f36c2bda50433d9866bf32ebf3efe93621bb10d5b44b157dbc4ceed'
G4 = '3376f7290548036a85bfb7da541fb4b36981706682512612a3f6093f4993e135'
STAGES = ('risk', 'measured', 'mirror', 'coverage', 'common')


def load_seals(trained, public):
    f.check(digest(trained/'done.json') == TRAINED, 'frozen G9 training')
    return verify(trained, public)


def take(bank, ids):
    """Apply the same four queries to all actions. Keep overlaps between reply types."""
    f.check(ids.ndim == 2 and len(ids) == len(bank) and bank.ndim == 3
            and ids.dtype.kind in 'iu' and ((ids >= 0) & (ids < bank.shape[-1])).all()
            and (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all(), 'invalid tickets')
    return np.take_along_axis(bank, ids[:, None, :], 2)


def flips(y):
    triple = y.reshape(-1, 3, y.shape[1])
    return np.repeat(triple.any(1) & ~triple.all(1), 3, axis=0)


def labels(target, replies, ids, mapped):
    f.check(digest(target) == TARGETS and digest(replies) == REPLIES
            and digest(mapped/'learned.npz') == G4, 'frozen scoring labels')
    with np.load(target) as t:
        truth = f.labels(t)
        tables = relook.annotations(t)
    with np.load(mapped/'learned.npz') as data:
        rank = f.cases(truth, *f.nominations(data))['full_rank']
    y, contact = truth['y'], truth['contact']
    held = dict(y=y, contact=contact, flip=flips(y), hidden=y & (truth['kind'] == 0),
                active=truth['kind'] == 1, rank=rank)
    held['located'] = held['active'] & (held['rank'] > 0)
    with np.load(replies) as bank:
        held['center'] = bank['center']
        for key in ('hit', 'refute', 'missing', 'border', 'gap'):
            held[key] = take(bank[key], ids).any(-1)
    f.check(np.array_equal(held['gap'], held['missing'] | held['border']), 'gap decomposition')
    held['residual'] = y & ~held['center'] & ~held['hit']
    for key, src in tables.items():
        held[key] = take(src['noncenter'], ids).any(-1)
    f.check([int(v.sum()) for v in (y, contact, held['flip'])] == [345, 4, 135], 'roster')
    return held


def summaries(x):
    v = np.asarray(x, dtype=float)
    f.check(v.size > 0 and np.isfinite(v).all(), 'finite summary')
    return dict(mean=float(v.mean()), maximum=float(v.max()), median=float(np.median(v)),
                p95=float(np.quantile(v, .95)), nonzero=int(np.count_nonzero(v)))


def parent_loss(p, y):
    return np.square(p.astype(float)-y).reshape(13, -1).mean(1).tolist()


def score(p, before, actions, held):
    y, contact = held['y'], held['contact']
    p, before = np.asarray(p, float), np.asarray(before, float)
    f.check(all(v.shape == y.shape and ((v >= 0) & (v <= 1)).all() for v in (p, before)),
            'invalid warnings')
    ranks = f.comparisons(actions, y, contact, p)
    groups = {}
    for k, mask in [('hidden', held['hidden']), ('flip', held['flip']),
                    ('residual', held['residual']), ('refuted_block', held['refute'] & y)]:
        if mask.any():
            groups[k] = dict(n=int(mask.sum()), block=int(y[mask].sum()),
                             brier=float(np.mean((p[mask]-y[mask])**2)),
                             missed=int((y[mask] & (p[mask] < .5)).sum()))
        else:
            groups[k] = dict(n=0)
    return dict(**outcomes(p, before, y, contact), groups=groups, abs_delta=summaries(abs(p-before)),
                joint=int((held['located'] & (p >= .5)).sum()),
                parents=parent_loss(p, y), alt=ranks['alt'], swap=ranks['swap'],
                did=ranks['logit']['did'], saturated=ranks['logit']['saturated'])


def center(data, ids):
    """Public centre-only movement proxy. Missing centres are counted separately."""
    values = []
    for z, k, a, selected in zip(data['z'], data['k'], data['action'], ids, strict=True):
        y, x = np.divmod(selected, 52)
        basis = relook.motion_basis(a)
        rays = relook.rays(12*x+6, 12*y+6, k, basis @ basis.T)
        depths = z[relook.FRAMES].reshape(3, -1)[:, selected].astype(float)
        valid = (depths > 0).all(0)
        flow = (np.diff(depths, axis=0)[..., None] * rays[None]).transpose(1, 0, 2)
        values.append(np.column_stack((flow.reshape(len(rays), 6) * valid[:, None], valid)))
    return np.asarray(values)


def flow_error(pred, reply):
    f.check(pred.shape == reply.shape and pred.shape[-1] == 7 and np.isfinite(pred).all(),
            'flow shape')
    err = (pred[..., :6]-reply[..., :6]).reshape(-1, 2, 3)
    return dict(pair_mm=float(np.linalg.norm(err, axis=-1).mean()*1000.),
                coverage_mae=float(abs(pred[..., 6]-reply[..., 6]).mean()))


def aggregate(rows):
    f.check(len(rows) == len(SEEDS), 'seed count')
    return {k: np.mean([pred[k] for pred in rows], axis=0, dtype=float).astype(np.float32)
            for k in (*STAGES, 'q0', 'q1', 'selected')}


def compact(all_fields, ids):
    small = {k: all_fields[k] for k in (*STAGES, 'q0', 'q1')}
    small['selected'] = all_fields['forecast'][np.arange(len(ids))[:, None], ids]
    return small


def report(rows, actions, held, reply, private, arm):
    """Use identical thresholds for unobserved, measured and negative controls."""
    mean = aggregate(rows)
    result = {}
    for name, pred in zip(('mean', *map(str, SEEDS)), (mean, *rows), strict=True):
        scores = {k: score(pred[k], pred['risk'], actions, held) for k in STAGES}
        shift = sensitivity(scores['measured']['parents'], scores['risk']['parents'])
        result[name] = dict(scores=scores, effect=shift, flow=flow_error(pred['selected'], reply),
                            start_mass=summaries(pred['q0']), end_mass=summaries(pred['q1']))
        private.update({f'{arm}_{name}_{k}': x for k, x in pred.items()})
    return result


def count(held):
    return {k: int(value.sum()) for k, value in held.items() if value.dtype == bool}


def main(out, public, target, trained, observed, mapped, early, replies):
    load_seals(trained, public)
    f.check(digest(early/'early.npz') == PRIOR, 'G2 prior')
    ids, reply = read_service(observed)
    with np.load(public) as data:
        actions = data['action']
        g = prior(data['z'], data['valid'], data['k'], actions).astype(np.float32)
        center_proxy = center(data, ids)
    held = labels(target, replies, ids, mapped)
    private = dict(ids=ids, reply=reply, center_proxy=center_proxy, **held)
    controls = dict(static=np.exp(-np.logaddexp(0., -g.astype(float))))
    for k, path in [('early', early/'early.npz'), ('learned', mapped/'learned.npz')]:
        with np.load(path) as pred:
            controls[k] = pred['risk']
    reference = {k: score(p, p, actions, held) for k, p in controls.items()}
    private.update({'ref_'+k: val for k, val in controls.items()})
    results = {}
    for arm in MODES:
        rows = []
        for seed in SEEDS:
            with np.load(trained/f'{arm}_{seed}.npz') as data:
                rows.append(compact(data, ids))
        results[arm] = report(rows, actions, held, reply, private, arm)
        with np.load(trained/f'{arm}.npz') as ensemble:
            f.check(all(np.array_equal(ensemble[k], private[f'{arm}_mean_{k}']) for k in STAGES),
                    'ensemble order or precision')
    all_base = {**reference, **{k: r['mean']['scores']['risk'] for k, r in results.items()}}
    contrast = {k: sensitivity(all_base['surface']['parents'], r['parents'])
                for k, r in all_base.items() if k != 'surface'}
    path = out/'private.npz'
    with path.open('xb') as fp:
        np.savez_compressed(fp, **private)
    seal(out, trained=TRAINED, service=OBSERVATIONS, targets=TARGETS, replies=REPLIES,
         early=PRIOR, location=G4, methods=results, references=reference, comparisons=contrast,
         counts=count(held), center_missing=int((center_proxy[..., 6] == 0).sum()),
         flow=dict(center=flow_error(center_proxy, reply), still=flow_error(
             np.broadcast_to(np.array([0.]*6+[1.]), reply.shape), reply)),
         files={path.name: digest(path)}, scope='F3 train OOF warnings. No permission labels.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
