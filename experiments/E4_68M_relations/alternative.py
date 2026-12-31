"""M21. OUT FIT DATA DENSITY SEGMENT. Local alternatives, not a material tracker."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import segment_history as sh, signature_targets
from .segment_stress import SEGMENT
from .curve_fit import pinned

METHODS = ('joint', 'nearest', 'no_mid', 'wrong', 'unknown', 'positive')
MID = (45, 39, 30)
TOL = .02


def neighborhood(points, k, z):
    v = points @ k.T
    xy = (v[:, :2]/np.where(v[:, 2:] > 0., v[:, 2:], 1.)-6.)/12.
    u, t = np.floor(xy).astype(int).T
    valid = (v[:, 2] > 0.) & (u >= 0) & (t >= 0) & (u+1 < z.shape[1]) & (t+1 < z.shape[0])
    cols = np.where(valid, u, 0)[:, None]+np.array([0, 1, 0, 1])
    rows = np.where(valid, t, 0)[:, None]+np.array([0, 0, 1, 1])
    delta = z[rows, cols]
    ok = valid & (delta > 0.).all(1)
    uv = np.stack([cols*12+6, rows*12+6, np.ones_like(cols)], -1)
    return ok, (uv @ np.linalg.inv(k).T)*delta[..., None]


def check_middle(points, k, z):
    ok, obs = neighborhood(points, k, z)
    diff = obs[..., 2]-points[:, 2:3]
    excluded = ok & (diff > TOL).all(-1)
    near = ok & (np.abs(diff) <= TOL).any(-1)
    return near, ~excluded & ~near


def alternatives(site, past, action, k, z, tick):
    """Generate one bank before evaluating all actions. Counts refer to a single segment."""
    n = len(site)
    if tick:
        left_ok, left = neighborhood(past[tick], k, z[sh.ENDPOINT[tick]])
    else:
        left_ok = np.ones(n, bool)
        left = site[:, None]
    right_ok, right = neighborhood(past[tick+1], k, z[sh.ENDPOINT[tick+1]])
    ok = left_ok & right_ok
    best_l = np.linalg.norm(left-past[tick, :, None], axis=-1).argmin(-1)
    best_r = np.linalg.norm(right-past[tick+1, :, None], axis=-1).argmin(-1)
    closest = best_l*4+best_r
    # Only complete banks count as alternate observations. Incomplete locations
    # never contribute positive support and retain the original warning as unknown.
    restored = {name: np.zeros((len(action), n), bool) for name in METHODS}
    for name in METHODS:
        if name != 'positive':
            restored[name][:, ~ok] = True
    combos = left.shape[1]*4
    # available tuples, penetrating tuples, near, indeterminate, off-clock near, off-clock unknown
    counts = np.zeros((len(action), n, 6), np.int16)
    if not ok.any():
        return restored, counts
    p = np.repeat(left[ok], 4, axis=1).reshape(-1, 3)
    q = np.tile(right[ok], (1, left.shape[1], 1)).reshape(-1, 3)
    middle = .5*(p+q)
    near, unknown = check_middle(middle, k, z[MID[tick]])
    alt_near, alt_unknown = check_middle(middle, k, z[MID[(tick-1) % 3]])
    anchor = np.repeat(site[ok], combos, axis=0)
    basis = sh.motion_basis(action)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    start, end = sh.sweep.TIMES[tick:tick+2]
    dist, _ = sh.sweep._piece((2*anchor-p) @ frame, (2*anchor-q) @ frame, action @ basis,
                               start, end, True, False, False)
    hit = np.sqrt(dist.T)-sh.RADIUS < -.001
    best = (np.arange(combos)[None] == closest[ok, None]).reshape(-1)
    keep = dict(joint=near | unknown, nearest=(near | unknown) & best,
                no_mid=np.ones(len(p), bool), wrong=alt_near | alt_unknown,
                unknown=unknown, positive=near)
    for name, valid in keep.items():
        restored[name][:, ok] = (hit & valid).reshape(len(hit), -1, combos).any(-1)
    counts[:, ok, 0] = combos
    for col, valid in enumerate((keep['no_mid'], near, unknown, alt_near, alt_unknown), 1):
        counts[:, ok, col] = (hit & valid).reshape(len(hit), -1, combos).sum(-1)
    check(np.array_equal(restored['joint'], restored['unknown'] | restored['positive'])
          and (restored['nearest'] <= restored['joint']).all()
          and (restored['joint'] <= restored['no_mid']).all(), 'protection ordering')
    return restored, counts


def refine(z, old, public, meta, density):
    ids = old['ids']
    depth, k, action = [public[name][ids].astype(float) for name in ('z', 'k', 'action')]
    y, x = np.divmod(np.arange(1560), 52)
    uv = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
    point = (uv @ np.linalg.inv(k).transpose(0, 2, 1))*depth[:, -1].reshape(len(k), -1, 1)
    fixed = z['fixed_prob'][ids]
    face = z['hy__hit'][ids].any(-1)
    dispute = old['hy_contest']
    probabilities, archive = {}, dict(ids=ids)
    for seed in sh.sf.transfer.st.SEEDS:
        tag = f'hy_{seed}'
        weight, bias = sh.read_law(density, meta, tag, z['fold'])
        prior, delta = z[f'source_{seed}'][ids], z[tag+'_delta'][ids].astype(float)
        hit, raw = z[tag+'_hit'][ids], z[tag+'_prob'][ids]
        marked = old[tag+'_flags'][:, 0]
        records = []
        outputs = {name: raw.copy() for name in (*METHODS, 'base')}
        for h in np.flatnonzero(dispute.any(1)):
            rows = np.flatnonzero(dispute[h])
            sites = np.flatnonzero(hit[h, rows].any(0))
            if not len(sites):
                continue
            current = point[h, sites]
            history = np.concatenate([current[None], current[None]+delta[h, ::-1][:, sites]])
            hits = hit[h][:, sites]
            parts = sh.support(current, history, action[h], hits)
            flags = marked[h][:, sites]
            base = sh.retain(hits, parts, flags)
            saved = {name: base.copy() for name in outputs}
            for tick in range(3):
                positions = np.flatnonzero(flags[tick] & parts[tick, rows].any(0))
                if not len(positions):
                    continue
                possibilities, stats = alternatives(current[positions], history[:, positions],
                                                     action[h], k[h], depth[h], tick)
                affected = parts[tick][:, positions] & dispute[h, :, None]
                for name in METHODS:
                    saved[name][:, positions] |= possibilities[name] & affected
                for a, b in np.argwhere(affected):
                    records.append([ids[h], a, sites[positions[b]], tick, *stats[a, b],
                                    *[int(possibilities[m][a, b]) for m in METHODS]])
            full = (hits*prior[h, sites]).max(-1)
            for name, included in saved.items():
                check((base <= included).all() and (included <= hits).all(), 'site bounds')
                peak = (included*prior[h, sites]).max(-1)
                ix = rows[peak[rows] != full[rows]]
                outputs[name][h, ix] = expit(peak[ix].astype(float)*weight[ids[h]]+bias[ids[h]])
        archive[tag+'_alternatives'] = np.asarray(records, dtype=np.int32).reshape(-1, 16)
        for name, value in outputs.items():
            probabilities.setdefault(name, []).append(value)
    for name, predictions in probabilities.items():
        risk = (fixed[None]+(1.-fixed[None])*np.stack(predictions).astype(float)).mean(0)
        alarm = ((risk >= .5) | face).astype(np.int8)
        check((old['hy_joint'] <= alarm).all() and (alarm <= old['hy_original']).all()
              and np.array_equal(alarm[~dispute], old['hy_original'][~dispute]), 'alarm bounds')
        if name == 'base':
            check(np.array_equal(alarm, old['hy_joint']), 'M20 replay')
        archive[name] = alarm
        archive[name+'_risk'] = risk
    return archive


def main(out, fit, data, density, segment):
    deps = {key: pinned(out, d) for key, d in [('fit', fit), ('density', density),
                                              ('segment', segment)]}
    check(deps == dict(fit=sh.sf.FROZEN, density=sh.sf.transfer.PINS['density'], segment=SEGMENT)
          and digest(data/'done.json') == sh.sf.wide.DATA and digest(data/'public.npz')
          == json.loads((data/'done.json').read_bytes())['public'], 'pins')
    for d in (fit, segment):
        check(digest(d/'cases.npz') == json.loads((d/'done.json').read_bytes())
              ['files']['cases.npz'], 'archive')
    meta = json.loads((density/'done.json').read_bytes())
    with np.load(fit/'cases.npz') as z, np.load(segment/'cases.npz') as old, \
            np.load(data/'public.npz') as public:
        rows = refine(z, old, public, meta, density)
    counts = {}
    for seed in sh.sf.transfer.st.SEEDS:
        a = rows[f'hy_{seed}_alternatives']
        counts[seed] = dict(total=a[:, 4:].sum(0).tolist(), rows=len(a),
                            missing=int((a[:, 4] == 0).sum()),
                            known_failure=a[(a[:, 0] == 13) & (a[:, 1] == 0)].tolist())
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', **rows)}
    seal(out, **deps, data=sh.sf.wide.DATA, files=files, methods=METHODS, counts=counts,
         script=digest(Path(__file__)), columns=['history', 'action', 'site', 'interval',
         'combinations', 'hit', 'near', 'unknown_mid', 'wrong_near', 'wrong_unknown', *METHODS],
         scope='Known failure regression. Local endpoint hypotheses only. A nearby return '
               'does not demonstrate the same material, a complete trajectory or clearance.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
