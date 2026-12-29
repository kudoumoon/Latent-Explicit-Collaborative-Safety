"""C13-F4. Evaluate only sealed (+ profile minus - profile) contrasts."""
import sys
from pathlib import Path
import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C12_diagnosis.contrast import D3, TOL
from .oracle import CLOCK
from .profiles import RUN
from . import scoring


def grid(a, b, mask):
    return np.bincount((4*a+b)[mask], minlength=16).reshape(4, 4).tolist()


def flip(a, b):
    return ((a == 0) & (b == 1)).astype(int)-((a == 1) & (b == 0))


def n(x):
    return int(x.sum())


def rate(v, mask, units, scene):
    if not mask.any():
        return dict(n=0, scenes=0)
    x = v[mask]
    ids, r = scoring.by_scene([x > TOL, x < -TOL], units[mask], scene)
    out = dict(n=len(x), plus=n(x > TOL), minus=n(x < -TOL), tie=n(abs(x) <= TOL),
               accuracy=float((x > TOL).mean()), macro=float(r[:, 0].mean()), scenes=len(ids),
               groups=len(np.unique(units[mask]//3)), scene_counts=[n(scene[units[mask]//3] == s)
                                                                   for s in ids])
    if len(ids) >= 2:
        v = scoring.leave(r[:, 0])
        out.update(leave=[float(v.min()), float(v.max())])
    return out


def balanced(z, direction, mask, units, scene):
    result = {tag: rate(z*direction, mask & (direction == i), units, scene)
              for i, tag in ((1, 'plus'), (-1, 'minus'))}
    if min(x['n'] for x in result.values()) > 0:
        for k in ('accuracy', 'macro'):
            result['balanced_'+k] = float((result['plus'][k]+result['minus'][k])/2)
    return result


def report(score, direction, index, groups, scene, stable, masks):
    x = score*direction
    result = balanced(score, direction, masks['main'], index, scene)
    for key, m in masks.items():
        result[key] = rate(x, m & (direction != 0), index, scene)
    result['stable'] = dict(n=n(stable), tied=n(stable & (abs(score) <= TOL)),
                            mean_abs=float(abs(score[stable]).mean()))
    # Same endpoint action, different histories, opposite response or one stable.
    code = np.where(stable | (masks['main'] & (direction != 0)), direction, -5)
    i, j = np.triu_indices(3, 1)
    l, r = groups[:, i], groups[:, j]
    ok = (code[l] >= -1) & (code[r] >= -1)
    delta = code[l]-code[r]
    paired = (score[l]-score[r])*np.sign(delta)
    key = np.broadcast_to(np.arange(len(groups)*3).reshape(-1, 3, 1), delta.shape)
    for d, tag in [(2, 'opposite'), (1, 'flip_vs_stable')]:
        result[tag] = rate(paired, ok & (abs(delta) == d), key, scene)
    return result


def main(out, motion, mpin, points, ppin, read, rpin, clock, bridge):
    m, p, r = check(motion, mpin), check(points, ppin), check(read, rpin)
    require(m['physical'] == RUN and m['roster'] == D3 and p['bank'] == r['bank']
            and digest(read/'delta.npz') == r['delta'] and r['uniform_verified'] == 90, 'F seals')
    h = _npz(motion/'profiles.npz', m['data'], ('g', 'error', 'actor', 'states'))
    v = _npz(points/'data.npz', p['data'], ('gap', 'err', 'count', 'missing'))
    require(np.array_equal(v['missing'], v['count'] == 0), 'point availability')
    with np.load(read/'delta.npz', allow_pickle=False) as f:
        scores = dict(f)
    require(len(scores) == 53 and all(x.shape == (90, 34) and np.isfinite(x).all()
                                      for x in scores.values()), 'score population')
    a = check(clock, CLOCK)
    names = _npz(clock/'pairs.npz', a['pairs'], ('names', 'common', 'rows'))['names']
    e = _npz(clock/'intervals.npz', a['edges'], ('edges', 'contacts'))['edges']
    support = np.zeros_like(names, bool)
    support[e[:, 0].astype(int), e[:, 1].astype(int)] = True
    roster = _npz(bridge/'roster.npz', check(bridge, D3)['roster'],
                  ('actions', 'scenes', 'groups', 'donors'))
    groups = roster['groups']
    scene = roster['scenes'][groups[:, 0]]
    require((roster['scenes'][groups] == scene[:, None]).all(), 'scene register')
    units = np.empty(90, int)
    units[groups] = np.arange(90).reshape(30, 3)
    ix = np.broadcast_to(units[:, None], names.shape)
    major = np.isin(names, ['FREE', 'BLOCK'])
    x, y = h['states'][:, 1].transpose(1, 0, 2)
    plus, minus = h['states'][:, 0].transpose(1, 0, 2)
    direction = flip(x, y)
    cv = flip(plus, minus)
    require(n(major) == 2947 and (cv[groups] == cv[groups[:, :1]]).all(), 'initial velocity')
    base = {label: grid(x, y, names == label) for label in np.unique(names)}
    base['main'] = grid(x, y, major)
    actor = h['actor'][:, :, 1]
    active = actor.min(axis=2) == 0
    masks = dict(main=major, hit=major & support, absent=major & ~support,
                 first=major & active[:, 0] & ~active[:, 1],
                 second=major & ~active[:, 0] & active[:, 1],
                 both=major & active.all(1))
    stable = major & (x == y) & (x < 2)
    scores['centre_oracle'] = cv.astype(float)
    details = {}
    for i, k in enumerate(('forward', 'reverse')):
        gap = v['gap'][:, :, i]
        diff = gap[:, :, 1]-gap[:, :, 0]
        scores[k] = np.where((abs(diff) > 2*v['err']) & ~v['missing'][:, None], diff, 0.)
        clear = gap > v['err'][..., None]
        strict = gap < -v['err'][..., None]
        event = (strict[:, :, 0] & clear[:, :, 1]).astype(int)-(strict[:, :, 1] & clear[:, :, 0])
        scores[k+'_strict'] = np.where(v['missing'][:, None], 0., event).astype(float)
    for key, z in scores.items():
        details[key] = report(z, direction, ix, groups, scene, stable, masks)
    flipping = direction != 0
    alt = major & flipping
    vcv = alt & (cv != 0)
    source = {k: dict(n=n(mask & flipping), plus=n(mask & (direction == 1)),
                      minus=n(mask & (direction == -1))) for k, mask in masks.items()}
    counts = dict(population=base, actors=source, groups=len(np.unique(ix[alt]//3)),
                  scenes=len(np.unique(scene[ix[alt]//3])), linear=grid(plus, minus, major),
                  clear_stable=n(major & (x == 1) & (y == 1)), stable=n(stable),
                  cv_agree=n(vcv & (cv == direction)), cv_disagree=n(vcv & (cv != direction)),
                  cv_only=n(stable & (cv != 0)), missing=n(v['missing']))
    with (out/'private.npz').open('xb') as f:
        np.savez(f, major=major, early=x, late=y, direction=direction, units=ix, **scores)
    dump(out/'done.json', dict(profiles=mpin, points=ppin, read=rpin, clock=CLOCK, bridge=D3,
                               private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', dict(counts=counts, models=details))))


if __name__ == '__main__':
    main(*(a if i in (2, 4, 6) else Path(a) for i, a in enumerate(sys.argv[1:])))
