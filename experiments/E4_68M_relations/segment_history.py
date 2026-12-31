"""M20. OUT FIT DATA DENSITY. Query only historical public sparse depths."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68F_relations.relook import RADIUS, motion_basis
from experiments.E4_68G_relations.feedback import seal
from . import material_sweep as sweep, signature_targets, support_fit as sf
from .curve_fit import pinned

VARIANTS = ('joint', 'mid', 'ends', 'exact', 'permuted')
ENDPOINT = (48, 42, 36, 24)


def visibility(x, k, depth, exact=False):
    """Forward depth discrepancy under a sparse measurement model, not a certificate."""
    y = x @ k.T
    z = y[:, 2]
    uv = y[:, :2]/np.where(z > 0, z, 1.)[:, None]
    u, v = ((uv-6.)/12.).T
    w, h = depth.shape[1], depth.shape[0]
    bad = np.zeros(len(z), bool)
    if exact:
        col, row = np.rint(uv).astype(int).T
        mask = (z > 0) & (col % 12 == 6) & (row % 12 == 6)
        mask &= (col >= 0) & (row >= 0) & (row < h*12) & (col < w*12)
        bad[mask] = depth[row[mask]//12, col[mask]//12] > z[mask]+.02
    else:
        mask = (z > 0) & (u >= 0) & (v >= 0) & (u < w-1) & (v < h-1)
        col, row = np.floor(u[mask]).astype(int), np.floor(v[mask]).astype(int)
        nearest = np.minimum.reduce([depth[row+i, col+j] for i in (0, 1) for j in (0, 1)])
        bad[mask] = nearest > z[mask]+.02
    return bad


def support(point, motion, commands, hit):
    """Only interpret positions with a stored positive. Never add a hit."""
    basis = motion_basis(commands)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    path = (2*point[None]-motion) @ frame
    s = sweep.TIMES
    parts = []
    for t in range(3):
        dist, _ = sweep._piece(path[t], path[t+1], commands @ basis, s[t], s[t+1],
                                True, False, False)
        parts.append((np.sqrt(dist.T)-RADIUS < -.001) & hit)
    return np.stack(parts)


def scramble(bad, parts, prior):
    result = bad.copy()
    any_hit = parts.any(1)
    for i, used in enumerate(any_hit):
        sites = np.flatnonzero(used)
        if not len(sites):
            continue
        order = sites[np.argsort(prior[sites], kind='stable')]
        for half in np.array_split(order, 2):
            result[i, half] = bad[i, np.roll(half, len(half)//2)]
    check(np.array_equal((bad & any_hit).sum(1), (result & any_hit).sum(1)), 'quota')
    return result


def retain(hit, parts, bad):
    check(not (parts & ~hit[None]).any(), 'new segment')
    unassigned = hit & ~parts.any(0)
    return unassigned | (parts & ~bad[:, None, :]).any(0)


def tests(past, depth, k, parts, prior):
    mid = (past[:-1]+past[1:])*.5
    def probes(exact):
        endpoints = np.stack([visibility(x, k, depth[t], exact)
                              for t, x in zip(ENDPOINT[1:], past[1:], strict=True)])
        interior = np.stack([visibility(x, k, depth[t], exact)
                             for t, x in zip((45, 39, 30), mid, strict=True)])
        endpoints[1:] |= endpoints[:-1].copy()
        return endpoints, interior
    end, inner = probes(False)
    united = end | inner
    same, middle = probes(True)
    return dict(joint=united, mid=inner, ends=end, exact=same | middle,
                permuted=scramble(united, parts, prior))


def read_law(density, meta, tag, fold):
    name = tag+'.npz'
    check(digest(density/name) == meta['files'][name], 'law')
    with np.load(density/name) as z:
        values = []
        for key in ('point_weight', 'point_bias'):
            row = [np.unique(z[key][fold[:39] == k]).item() for k in range(4)]
            values.append(np.asarray(row)[fold])
    return values


def refine(index, z, public, density, meta, arm):
    depth, k, actions = public
    y, x = np.divmod(np.arange(1560), 52)
    uv = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
    point = (uv @ np.linalg.inv(k).transpose(0, 2, 1))*depth[:, -1].reshape(len(k), -1, 1)
    fixed = z['fixed_prob'][index]
    face = z[arm+'__hit'][index].any(-1)
    seen = z[arm+'__available'][index]
    base = z[arm+'_pair'][index]
    contest = (base == 1) & seen[:, None] & ~face & (fixed < .5)
    probabilities, evidence = {}, {}
    for seed in sf.transfer.st.SEEDS:
        tag = f'{arm}_{seed}'
        w, b = read_law(density, meta, tag, z['fold'])
        hit = z[tag+'_hit'][index]
        prior = z[f'source_{seed}'][index]
        offset = z[tag+'_delta'][index].astype(float)
        raw = z[tag+'_prob'][index]
        peaks = (hit*prior[:, None]).max(-1)
        check((w >= 0.).all() and np.allclose(
            expit(peaks*w[index, None]+b[index, None]), raw, atol=1.e-6, rtol=0.), 'peak')
        values = {name: raw.copy() for name in VARIANTS}
        flags = np.zeros((len(index), len(VARIANTS), 3, 1560), bool)
        # Counts per history: contested old positive sites by action, unassigned,
        # segments with action hits, flagged such sites, changed flags after scramble.
        counts = np.zeros((len(index), 5), np.int64)
        for h in np.flatnonzero(contest.any(1)):
            rows = np.flatnonzero(contest[h])
            # Use all primitive hits for the spatial permutation, shared by all commands.
            loc = np.flatnonzero(hit[h].any(0))
            if not len(loc):
                continue
            original = hit[h][:, loc]
            coord = point[h, loc]
            past = np.concatenate([coord[None], coord[None]+offset[h, ::-1][:, loc]])
            parts = support(coord, past, actions[h], original)
            gaps = tests(past, depth[h], k[h], parts, prior[h, loc])
            used = parts.any(1)
            counts[h] = (original[rows].sum(), (original & ~parts.any(0))[rows].sum(),
                         used.sum(), (used & gaps['joint']).sum(),
                         (used & (gaps['permuted'] != gaps['joint'])).sum())
            for j, name in enumerate(VARIANTS):
                flags[h, j][:, loc] = gaps[name]
                kept = retain(original, parts, gaps[name])
                peak = (kept*prior[h, loc]).max(-1)
                value = expit(peak.astype(float)*w[index[h]]+b[index[h]]).astype(np.float32)
                change = rows[peak[rows] != peaks[h, rows]]
                values[name][h, change] = value[change]
        evidence[tag+'_stats'] = counts
        evidence[tag+'_flags'] = flags
        for name, value in dict(values, original=raw).items():
            probabilities.setdefault(name, []).append(value)
    results = {arm+'_contest': contest, **evidence}
    for key, pred in probabilities.items():
        score = (fixed[None]+(1.-fixed[None])*np.stack(pred).astype(float)).mean(0)
        flags = ((score >= .5) | face).astype(np.int8)
        check((flags <= base).all() and np.array_equal(flags[~contest], base[~contest]),
              'unrelated screening changed')
        if key == 'original':
            check(np.array_equal(flags, base), 'replay')
        results[arm+'_'+key] = flags
    return results


def main(out, model, data, density):
    deps = dict(fit=pinned(out, model), density=pinned(out, density))
    check(deps == dict(fit=sf.FROZEN, density=sf.transfer.PINS['density'])
          and digest(data/'done.json') == sf.wide.DATA
          and digest(model/'cases.npz') == json.loads((model/'done.json').read_bytes())
          ['files']['cases.npz'] and digest(data/'public.npz') ==
          json.loads((data/'done.json').read_bytes())['public'], 'editions')
    meta = json.loads((density/'done.json').read_bytes())
    with np.load(model/'cases.npz') as z, np.load(data/'public.npz') as v:
        ids = np.flatnonzero(z['eligible'])
        public = [v[k][ids].astype(float) for k in ('z', 'k', 'action')]
        arrays = dict(ids=ids)
        for arm in sf.ARMS:
            arrays.update(refine(ids, z, public, density, meta, arm))
            print('replayed', arm, flush=True)
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', **arrays)}
    seal(out, **deps, files=files, script=digest(Path(__file__)), data=sf.wide.DATA,
         arms=sf.ARMS, variants=VARIANTS, scope='Screen only. Discrepancy in projected '
         'historical depth never implies clear space or physical invalidation.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
