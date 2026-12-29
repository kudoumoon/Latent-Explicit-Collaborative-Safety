"""C13-E. Decompose paired effects. Offline, no optimisation."""
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C12_diagnosis.contrast import TOL, transition, signs
from . import scoring
from .oracle import CLOCK


def change(base, step):
    correct = base > TOL
    return dict(direction=signs(step), before=int(correct.sum()),
                after=int((base+step > TOL).sum()), **transition(correct, base+step > TOL))


def contrasts(score, part, baseline, index):
    """Decomposition on the logit scale, not on class labels."""
    x = score.reshape((3060,)+score.shape[2:])[index]
    c = part.reshape((3060,)+part.shape[2:])[index]
    g = baseline.ravel()[index]
    a, b, z = (v[:, 0]-v[:, 1] for v in (x, c, g))
    delta = a-z
    joint = delta-b
    return dict(full=change(z, delta), common=change(z, joint), direct=change(a-b, b),
                direct_on_base=change(z, b), common_last=change(z+b, joint),
                opposed=int(((b*joint < 0) & (abs(b) > TOL) & (abs(joint) > TOL)).sum()),
                net_deviation=float(abs(delta).mean()), direct_size=float(abs(b).mean()),
                common_size=float(abs(joint).mean()))


def matched(x, use, unit, scene):
    if not use.any():
        return dict(n=0)
    v = x[use]
    sid, rates = scoring.by_scene([v > TOL, v < -TOL, v], unit[use], scene)
    return dict(n=len(v), signs=signs(v), mean=float(v.mean()), median=float(np.median(v)),
                scenes=len(sid), macro=rates.mean(0).tolist(),
                leave=([scoring.leave(rates[:, i]).min().item() for i in range(3)],
                 [scoring.leave(rates[:, i]).max().item() for i in range(3)]) if len(sid) > 1 else [])


def clocks(c, masks, unit, scene):
    a = c.sum(2)
    diff = a[:, 0]-a[:, 1]
    early, late = masks
    return dict(early=matched(diff, early, unit, scene), late=matched(-diff, late, unit, scene),
                matching=matched(np.where(early, diff, -diff), early | late, unit, scene),
                first_history=signs(c[:, :, 0].sum(1)), second_history=signs(c[:, :, 1].sum(1)))

def verify_fit(path, pin, result, receipt):
    q = check(result, receipt)
    require(q['fit'] == pin and digest(result/'summary.json') == q['summary'], 'B3 binding')
    scores, parts = scoring.sealed(path, pin)
    meta = check(path, pin)
    require(digest(path/'components.npz') == meta['components'], 'B2 binding')
    with np.load(path/'components.npz', allow_pickle=False) as f:
        time = {key[:-5]: f[key] for key in f if key.endswith('_time')}
    return scores, parts, time


def physical(source, motion, pin):
    import json
    q = check(source, pin)
    require(q['clock'] == CLOCK and digest(source/'private.npz') == q['private']
            and digest(source/'summary.json') == q['summary'], 'D2 binding')
    require(not any(json.loads((source/'summary.json').read_bytes())['conflicts'].values()), 'D2')
    m = check(motion, q['motion'])
    require(digest(motion/'gaps.npz') == m['data'], 'D1 binding')
    with np.load(motion/'gaps.npz', allow_pickle=False) as f:
        laws = f['laws']
    with np.load(source/'private.npz', allow_pickle=False) as f:
        return laws, f['actors'][:, :, 2].transpose(0, 2, 1).reshape(-1, 2), {
            k: f[k][:, 0, 2].ravel() for k in ('starts', 'ends')}


def fractions(flags, unit, scene):
    _, v = scoring.by_scene([flags], unit, scene)
    v = v[:, 0]
    return dict(n=int(flags.sum()), macro=float(v.mean()), scenes=len(v),
                omit=[float(scoring.leave(v).min()), float(scoring.leave(v).max())])


def rectangles(new, old, c, index, unit, scene):
    def margins(z):
        a, b, k, l = z.ravel()[index].T
        return a-b, k-l

    signal, drift = margins(c)
    table = {}
    for name, z in [('motion', old), ('shared', new-c), ('direct_on_motion', old+c),
                    ('full', new)]:
        x, y = margins(z)
        table[name] = fractions(x > abs(y)+TOL, unit, scene)
    table['direct'] = fractions(signal > abs(drift)+TOL, unit, scene)
    table['stable_larger'] = fractions(abs(drift) > abs(signal)+TOL, unit, scene)
    table['same_sign'] = fractions(signal*drift > TOL**2, unit, scene)
    return table


def main(out, fit, pin, score, score_pin, table, clock, source, motion, physical_pin):
    scores, parts, times = verify_fit(fit, pin, score, score_pin)
    data, _, rows, _ = scoring.cohort(table, clock)
    scene = data['scene']
    units = scoring.levels(data['ix'], scene, rows)
    laws, actors, event = physical(source, motion, physical_pin)
    i, j = rows['across'].T
    ok = (actors[i, 0] == 0) & (actors[j, 0] == 1) & (actors[i, 1] == 1) & (actors[j, 1] == 1)
    lo, hi = event['starts'][i], event['ends'][i]
    early = ok & (hi > 0) & (hi <= 60)
    late = ok & (hi >= 0) & (lo >= 60)
    masks = {k: laws[i//34] == k for k in np.unique(laws)}
    require((laws[i//34] == laws[j//34]).all(), 'D pair law')
    summary = dict(early=int(early.sum()), late=int(late.sum()), rest=int((~(early | late)).sum()))
    left = rows['within'][:, 0]
    summary['within_origins'] = {k: int(v.sum()) for k, v in dict(
        primary=actors[left, 0] == 0, secondary=actors[left, 1] == 0,
        both=(actors[left] == 0).all(1), neither=(actors[left] != 0).all(1)).items()}
    reports = {}
    parts_saved = {}
    for key, part in parts.items():
        z = scores[key]
        base = scores[key.split('_')[0]+'_motion']
        if key.endswith('_motion'):
            base = scores[key.split('_')[0]+'_pre']
        result = {k: contrasts(z, part, base, row) for k, row in rows.items() if k != 'main'}
        result['main'] = rectangles(z, base, part, rows['main'], units['main'], scene)
        result['laws'] = {k: contrasts(z, part, base, rows['across'][mask])
                          for k, mask in masks.items()}
        fixed = z-part
        peer = [scores[f'{key}_donor{d}']-fixed for d in (1, 2)]
        summed = (part+peer[0]+peer[1]).ravel()
        require(np.allclose(summed[i], summed[j], rtol=0, atol=1.e-10), 'cyclic dependency')
        if key in times:
            t = times[key].reshape(3060, 2, 2)
            diff = t[i]-t[j]
            result['timing'] = clocks(diff, (early, late), units['across'], scene)
            parts_saved[key+'_time'] = diff
        for name in ('within', 'across'):
            a, b = rows[name].T
            v = np.array([s.ravel()[a]-s.ravel()[b] for s in (base, fixed, part, z)])
            require(np.allclose(v[3]-v[0], v[1]-v[0]+v[2], atol=1.e-10, rtol=0),
                    'paired decomposition')
            parts_saved[key+'_'+name] = v
        reports[key] = result
    with (out/'effects.npz').open('xb') as f:
        np.savez(f, early=early, late=late, **parts_saved)
    dump(out/'done.json', dict(fit=pin, evaluation=score_pin, physical=physical_pin, clock=CLOCK,
                               data=digest(out/'effects.npz'),
                               summary=dump(out/'summary.json', dict(groups=summary, models=reports))))


if __name__ == '__main__':
    args = [s if i in (2, 4, 9) else Path(s) for i, s in enumerate(sys.argv[1:])]
    main(*args)
