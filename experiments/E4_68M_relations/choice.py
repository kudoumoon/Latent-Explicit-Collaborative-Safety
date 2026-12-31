"""M22. OUT FIT DATA DENSITY SEGMENT ALT CAP B1 B2 B9 B10."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, softmax
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import alternative as alt, transfer as tr, wide_bank as wb
from .curve_fit import pinned

sh = alt.sh
ALT = '1a788d14d66a66b13264ddfc639effe44fde0fcfd8d88eecaa77dfe6fafc334b'
METHODS = ('hy', 'geometry', 'shifted', 'rotate', 'mass')
SEEDS = tr.st.SEEDS


def robust(points, k, z):
    """At a grid line, require all incident cells to exclude the point."""
    p = points @ k.T
    xy = (p[:, :2]/np.where(p[:, 2:] > 0., p[:, 2:], 1.)-6.)/12.
    line = np.rint(xy)
    tie = np.abs(xy-line) <= 64*np.finfo(float).eps*np.maximum(1., np.abs(xy))
    exclude = p[:, 2] > 0.
    for side in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
        u, v = np.where(tie, line+side, np.floor(xy)).astype(int).T
        ok = (u >= 0) & (v >= 0) & (u+1 < z.shape[1]) & (v+1 < z.shape[0])
        x, y = u[ok], v[ok]
        minimum = np.minimum.reduce([z[y+j, x+i] for i in (0, 1) for j in (0, 1)])
        ok[ok] = (minimum-p[ok, 2]) > alt.TOL
        exclude &= ok
    return ~exclude


def recover_points(h, folders, buf):
    folder = folders[h//39]
    key = f'{h:03d}'
    path, meta = (folder/(key+ext) for ext in ('.pt', '.json'))
    check(not path.is_symlink() and not meta.is_symlink() and digest(meta)
          == json.loads((folder/'done.json').read_bytes())['records'][key], 'record '+key)
    m = json.loads(meta.read_bytes())
    check(m['index'] == key and path.stat().st_size == m['bytes'], 'index')
    wb._copy(buf[0], path, m, h < 39)


def logits(obs, path, meta, fold, h, z):
    k = int(fold[h])
    trids, teids = np.flatnonzero(fold[:39] != k), np.flatnonzero(fold[:39] == k)
    values, err = {}, {}
    for arm in tr.rf.ARMS:
        ws = []
        for seed in SEEDS:
            ck = tr.sf.witness_edit.checkpoint(path, meta, f'{arm}_{seed}_{k}', trids, teids)
            check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k), 'parameters')
            ws.append(ck['state']['pair'])
        check(all(torch.equal(ws[0], w) for w in ws[1:]), 'seed invariant correspondence')
        x = tr.density.match_features(obs.geometry, obs.offset,
                                      tr.density.visual(obs, np.arange(1), arm))
        score = x.double() @ ws[0].to(x.device)
        weight = tr.rf.normalise(score, obs.visibility)
        replay = (weight[..., None]*obs.offset).sum(-2).float()[0].cpu().numpy()
        err[arm] = float(np.abs(replay-z[arm+'_delta'][h]).max())
        check(err[arm] <= 1.e-6, 'displacement '+str((h, arm, err)))
        values[arm] = score.masked_fill(~obs.visibility, -torch.inf)[0, :2].cpu().numpy()
    return values, err


def conditional(addr, score, target):
    match = addr[..., None] == target[:, None, :]
    selected = np.where(match, score[..., None], -np.inf).max(1)
    check(np.isfinite(selected.max(1)).all(), 'no address in original window')
    return softmax(selected, axis=1)


def distribution(addr, left, right, k, scores):
    weights = {}
    for arm, score in scores.items():
        ends = []
        for points, loc in ((left, 1), (right, 0)):
            p = points @ k.T
            uv = (p[..., :2]/p[..., 2:]-6.)/12.
            check(np.allclose(uv, np.rint(uv), atol=1.e-9, rtol=0.), 'endpoint address')
            x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
            ends.append(conditional(addr, score[loc], y*52+x))
        weights[arm] = np.stack(ends, 1)
    return weights


def methods(weights, usable):
    values, choice = {}, {}
    for arm in (*tr.rf.ARMS, 'rotate'):
        q = weights['hy' if arm == 'rotate' else arm].argmax(-1)
        if arm == 'rotate':
            q = (q+1)%4
        code = 4*q[:, 0]+q[:, 1]
        choice[arm] = code
        values[arm] = usable[np.arange(len(code)), code].astype(float)
    p = weights['hy']
    joint = (p[:, 0, :, None]*p[:, 1, None, :]).reshape(-1, 16)
    values['mass'] = np.minimum(1., (joint*usable).sum(-1))
    return values, choice


def assess(centre, motion, action, k, z, hit, flags, addr, scores, i, j, records):
    parts = sh.support(centre, motion, action, hit)
    check((parts[2, i, j] & flags[2, j]).all(), 'dispute')
    retained = sh.retain(hit, parts, flags)[i, j]
    lo, left = alt.neighborhood(motion[2], k, z[36])
    ro, right = alt.neighborhood(motion[3], k, z[24])
    check((lo & ro).all(), 'missing endpoints')
    weights = distribution(addr, left, right, k, scores)
    p = np.repeat(left, 4, axis=1).reshape(-1, 3)
    q = np.tile(right, (1, 4, 1)).reshape(-1, 3)
    anchor = np.repeat(centre, 16, axis=0)
    middle = (p+q)*.5
    near, unknown = alt.check_middle(middle, k, z[30])
    ties = robust(middle, k, z[30])
    check(((near | unknown) <= ties).all(), 'tie order')
    basis = sh.motion_basis(action)
    frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
    dist, _ = sh.sweep._piece((2*anchor-p) @ frame, (2*anchor-q) @ frame,
                              action @ basis, .5, 1., True, False, False)
    penetrates = np.sqrt(dist.T)-sh.RADIUS < -.001
    def selected(valid):
        return (penetrates & valid).reshape(34, len(centre), 16)[i, j]
    usable = selected(near | unknown)
    check(np.array_equal(usable.any(-1), records[:, 10])
          and np.array_equal(selected(near).sum(1), records[:, 6])
          and np.array_equal(selected(unknown).sum(1), records[:, 7]), 'M21 path replay')
    local = {key: w[j] for key, w in weights.items()}
    normal, choice = methods(local, usable)
    tied = selected(ties)
    stress, _ = methods(local, tied)
    factors = dict(**normal, **{key+'_ties': v for key, v in stress.items()},
                   union_ties=tied.any(-1), union=usable.any(-1), base=np.zeros(len(j)))
    return {**{'factor_'+key: np.maximum(retained, v) for key, v in factors.items()},
            **{'index_'+key: value for key, value in choice.items()},
            **{'weights_'+key: value for key, value in local.items()},
            'accepted': usable, 'accepted_ties': tied, 'retained': retained}

def aggregate(raw, prior, original, key, factor, w, b):
    local, action, site = key
    check(original[key].all() and ((0. <= factor) & (factor <= 1.)).all(), 'edit bounds')
    value = raw.copy()
    q = original*prior[:, None]
    full = q.max(-1)
    q[key] = prior[local, site]*factor
    peak = q.max(-1)
    change = full != peak
    check((peak <= full).all(), 'new peak')
    value[change] = expit(peak.astype(float)*w[:, None]+b[:, None])[change]
    return value


def replay(model, sg, old, z, density, meta):
    ids, rows = model['ids'], model['records']
    key = np.searchsorted(ids, rows[:, 0]), rows[:, 1], rows[:, 2]
    check(np.array_equal(ids[key[0]], rows[:, 0]), 'history index')
    face = z['hy__hit'][ids].any(-1)
    fixed = z['fixed_prob'][ids]
    original = z['hy_6801_hit'][ids]
    variants = [k[7:] for k in model if k.startswith('factor_')]
    predictions = {k: [] for k in variants}
    for seed in SEEDS:
        tag = f'hy_{seed}'
        w, b = sh.read_law(density, meta, tag, z['fold'])
        prior, raw = z[f'source_{seed}'][ids], z[tag+'_prob'][ids]
        for name in variants:
            factor = model['factor_'+name]
            prob = aggregate(raw, prior, original, key, factor, w[ids], b[ids])
            predictions[name].append(prob)
    for name, values in predictions.items():
        risk = (fixed[None]+(1.-fixed[None])*np.stack(values).astype(float)).mean(0)
        model[name+'_risk'] = risk
        model[name] = ((risk >= .5) | face).astype(np.int8)
    check(np.array_equal(model['base'], sg['hy_joint'])
          and np.array_equal(model['union'], old['joint'])
          and np.array_equal(model['base_risk'], old['base_risk'])
          and np.array_equal(model['union_risk'], old['joint_risk']), 'M20 M21 scores')


@torch.no_grad()
def infer(dev, z, sg, old, data, folders, density, meta):
    ids = sg['ids']
    rows = old['hy_6801_alternatives']
    check(rows.shape == (615, 16) and (rows[:, 3] == 2).all()
          and len(np.unique(rows[:, :3], axis=0)) == len(rows)
          and np.all(np.diff(rows[:, 0]) >= 0) and np.array_equal(ids, old['ids']), 'scope')
    flags = sg['hy_6801_flags'][:, 0]
    hit = z['hy_6801_hit']
    for s in SEEDS[1:]:
        check(np.array_equal(rows, old[f'hy_{s}_alternatives'])
              and np.array_equal(hit, z[f'hy_{s}_hit'])
              and np.array_equal(flags, sg[f'hy_{s}_flags'][:, 0]), 'site replay')
    offsets = {arm+'_delta': z[arm+'_6801_delta'] for arm in tr.rf.ARMS}
    fold = z['fold']
    with np.load(data/'public.npz') as v:
        public = {k: v[k] for k in (*tr.wide.FIELDS, 'rgb')}
    buf = torch.empty(1, len(wb.TAPS), 1560, len(wb.LAYERS)*wb.WIDTH, dtype=wb.DT)
    addr = tr.rf.me.align.window(dev)[0].cpu().numpy()
    selected, errors = {}, {}
    for h in np.unique(rows[:, 0]):
        h = int(h)
        recover_points(h, folders, buf)
        sub = {k: v[[h]] for k, v in public.items()}
        _, obs = tr.model_inputs(sub, buf, np.arange(1), dev)
        scores, errors[h] = logits(obs, density, meta, fold, h, offsets)
        del obs
        records = rows[rows[:, 0] == h]
        sites, j = np.unique(records[:, 2], return_inverse=True)
        y, x = np.divmod(sites, 52)
        uv = np.stack([12*x+6, 12*y+6, np.ones_like(x)], -1)
        k, depths, action = [public[name][h].astype(float) for name in ('k', 'z', 'action')]
        centre = (uv @ np.linalg.inv(k).T)*depths[48, y, x, None]
        history = np.concatenate([centre[None], centre[None]
                                  +offsets['hy_delta'][h, ::-1][:, sites].astype(float)])
        result = assess(centre, history, action, k, depths, hit[h][:, sites],
                        flags[np.searchsorted(ids, h)][:, sites], addr[sites],
                        {key: score[:, sites] for key, score in scores.items()},
                        records[:, 1], j, records)
        for key, value in result.items():
            selected.setdefault(key, []).append(value)
        print('replayed', h, len(records), errors[h], flush=True)
    return dict(ids=ids, records=rows, **{k: np.concatenate(v) for k, v in selected.items()}), errors


def main(out, fit, data, density, segment, previous, cap, *batches):
    dev = tr.base.setup()
    deps = {n: pinned(out, d) for n, d in [('fit', fit), ('density', density),
                                          ('segment', segment), ('alt', previous)]}
    check(deps == dict(fit=sh.sf.FROZEN, density=tr.PINS['density'], segment=alt.SEGMENT,
                       alt=ALT) and digest(data/'done.json') == tr.wide.DATA
          and digest(data/'public.npz') == json.loads((data/'done.json').read_bytes())['public'],
          'pins')
    for folder in (fit, segment, previous):
        check(digest(folder/'cases.npz') == json.loads((folder/'done.json').read_bytes())
              ['files']['cases.npz'], 'sealed archive')
    pins = json.loads((fit/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    meta = json.loads((density/'done.json').read_bytes())
    with np.load(fit/'cases.npz') as z, np.load(segment/'cases.npz') as sg, \
            np.load(previous/'cases.npz') as old:
        model, errors = infer(dev, z, sg, old, data, (cap, *batches), density, meta)
        replay(model, sg, old, z, density, meta)
    conflict = {k: int((model['index_'+k] != model['index_hy']).sum())
                for k in ('shifted', 'geometry', 'rotate')}
    counts = {k: float(v.sum()) for k, v in model.items() if k.startswith('factor_')}
    files = {'cases.npz': tr.signature_targets.save(out, 'cases.npz', **model)}
    seal(out, **deps, files=files, methods=METHODS, captures=pins, data=tr.wide.DATA,
         script=digest(Path(__file__)), replay=errors, conflicts=conflict, totals=counts,
         variants=int((model['accepted_ties'] != model['accepted']).sum()),
         max_allocated=torch.cuda.max_memory_allocated(),
         scope='M21 disputed rows only. Tie stress fixed endpoints. No clearance or identity.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
