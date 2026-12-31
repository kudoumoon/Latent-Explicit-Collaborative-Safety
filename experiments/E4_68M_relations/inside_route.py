"""M41. Within-event hidden-state replacements in the frozen M23 point route.
OUT DATA MODEL TRANSFER DENSITY CAP B1 B2 B9 B10. No outcome access.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import optional_link as op, last_read as lr, choice as ch
from .leverage import check, load, digest, pinned, seal, SEEDS
from .signature_targets import save

MODES = ('old', 'current', 'both')
IDS = np.arange(72, 120)


def exchanges(group):
    for h in group:
        yield h, h, 'native'
        for donor in group:
            if h != donor:
                for mode in MODES:
                    yield h, donor, mode


def replace(bank, i, j, mode):
    check(mode in (*MODES, 'native'), 'method')
    q = bank[i].clone()
    if mode in ('old', 'both'):
        q[1:3] = bank[j][1:3]
    if mode in ('current', 'both'):
        q[4] = bank[j][4]
    return q


def choose(point, past, actions, k, depth, addr, score):
    """Most probable two endpoints in the local 2x2 grids, as in M22/M23."""
    lo, left = ch.alt.neighborhood(past[2], k, depth[36])
    ro, right = ch.alt.neighborhood(past[3], k, depth[24])
    # Every window must include at least one finite score for each endpoint.
    usable = lo & ro
    for pts, t in ((left, 1), (right, 0)):
        v = pts @ k.T
        pix = (v[..., :2]/np.where(v[..., 2:] > 0, v[..., 2:], 1.)-6.)/12.
        u, r = np.rint(pix).astype(int).transpose(2, 0, 1)
        index = r*52+u
        match = addr[:, :, None] == index[:, None, :]
        usable &= (match & np.isfinite(score[t, :, :, None])).any((1, 2))
    hit = np.zeros((len(actions), len(point)), bool)
    code = np.full(len(point), -1, int)
    if usable.any():
        weight = ch.distribution(addr[usable], left[usable], right[usable], k,
                                 {'hy': score[:, usable]})['hy']
        p, q = weight.argmax(-1).T
        code[usable] = 4*p+q
        ii = np.arange(len(p))
        a = left[usable][ii, p]
        b = right[usable][ii, q]
        near, unknown = ch.alt.check_middle(.5*(a+b), k, depth[30])
        basis = ch.sh.motion_basis(actions)
        frame = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
        x = 2*point[usable]
        dist, _ = ch.sh.sweep._piece((x-a) @ frame, (x-b) @ frame, actions @ basis,
                                      .5, 1., True, False, False)
        hit[:, usable] = (np.sqrt(dist.T)-ch.sh.RADIUS < -.001) & (near | unknown)
    return hit, usable, code


def revise(hit, point, delta, depth, k, actions, contested, addr, score, prior):
    keep = hit.copy()
    unknown = np.zeros_like(hit)
    loc = np.flatnonzero(hit[contested].any(0))
    records = np.empty((0, 3), int)
    if not len(loc):
        return keep, unknown, records
    xyz = point[loc]
    past = np.concatenate((xyz[None], xyz[None]+delta[::-1, loc].astype(float)))
    parts = ch.sh.support(xyz, past, actions, hit[:, loc])
    flags = ch.sh.tests(past, depth, k, parts, prior[loc])['joint']
    affected = parts & flags[:, None] & contested[None, :, None]
    unknown[:, loc] = affected[:2].any(0)
    j = np.flatnonzero(affected[2].any(0))
    if len(j):
        ok, ready, codes = choose(xyz[j], past[:, j], actions, k, depth, addr[loc[j]], score[:, loc[j]])
        a, u = np.nonzero(affected[2][:, j])
        records = np.column_stack([a, loc[j[u]], codes[u]])
        policy = ch.sh.retain(hit[:, loc], parts, flags)[:, j] | ok
        unknown[:, loc[j]] |= affected[2][:, j] & ~ready
        keep[:, loc[j]] &= (~affected[2][:, j] | policy)
    return keep & ~unknown, unknown, records


def predict(hit, info):
    weights, laws, fixed, face = info
    risk, alarm = lr.os.sc.cs.estimate([hit[None]]*len(SEEDS), weights[:, None],
                                       laws, fixed[None], face[None])
    pick = lr.os.sc.cs.nomination(hit[None], weights.mean(0)[None])
    return risk[0], alarm[0], pick[0]


@torch.no_grad()
def run(x, folders, density, parent, model, dev):
    meta = json.loads((density/'done.json').read_bytes())
    ref = lr.final_hits(model, parent, model['ids'], 'hy')
    first = parent['hy_6801_hit']
    delta = parent['hy_6801_delta']
    source = np.stack([parent[f'source_{s}'] for s in SEEDS])
    fold = parent['fold']
    fixed = parent['fixed_prob']
    face = parent['hy__hit'].any(-1)
    available = parent['hy__available']
    laws = [ch.sh.read_law(density, meta, f'hy_{s}', fold) for s in SEEDS]
    view = {k: v[IDS] for k, v in x.items()}
    points = op.al.c.ray.estimate(dict(view, valid=view['z'] > 0)).point
    x0 = dict(zip(IDS, points, strict=True))
    addr = op.al.transfer.rf.me.align.window(dev)[0].cpu().numpy()
    rows, arrays = [], {}
    coef = {}
    for k in np.unique(fold[IDS]):
        tr, te = np.flatnonzero(fold[:39] != k), np.flatnonzero(fold[:39] == k)
        ck = op.al.transfer.sf.witness_edit.checkpoint(density, meta, f'hy_6801_{k}', tr, te)
        coef[k] = ck['state']['pair'].to(dev)
    maxerr = 0.
    frozen = model['hy_rows'][:, :3].astype(int)
    code = model['hy_code']
    for group in IDS.reshape(-1, 4):
        check(np.isin(group, model['ids']).all() and len(set(fold[group])) == 1, 'F2 group')
        for key in ('k', 'pose', 'action', 'rgb', 'z'):
            view = x[key][group]
            if key in ('pose', 'z', 'rgb'):
                view = view[:, 48]
            check(np.array_equal(view, np.broadcast_to(view[0], view.shape)), 'last '+key)
        tokens = {h: ch.wb.select(buf, np.arange(1), dev)[0]
                  for h, buf in op.al.c.ir.stream(group, folders)}
        for h, d, mode in exchanges(group):
            row = {k: a[h:h+1] for k, a in x.items()}
            row['valid'] = row['z'] > 0
            bank = op.al.transfer.sf.tb.build(row, dev)
            obs = op.al.transfer.rf.observations(row, replace(tokens, h, d, mode)[None], bank)
            field = op.al.features(obs, 'hy').double()
            logit = field @ coef[fold[h]]
            mask = obs.visibility[0]
            prob = op.al.transfer.rf.normalise(logit, mask)
            flow = (prob[..., None]*obs.offset[0]).sum(-2).float()
            valid = bank.valid[0] & mask.any(-1).all(0)
            gap = op.al.mm.clearance(bank.xyz, flow[None], bank.plane, bank.action)
            hit = ((gap[0] < -.001) & valid[None]).cpu().numpy()
            info = (source[:, h], [(w[h:h+1], b[h:h+1]) for w, b in laws], fixed[h], face[h])
            raw, alarm, pre = predict(hit, info)
            contested = alarm & available[h] & ~face[h] & (fixed[h] < .5)
            z = x['z'][h].astype(float)
            score = logit[:2].masked_fill(~mask[:2], -torch.inf).cpu().numpy()
            disp = flow.cpu().numpy()
            lo, uncertain, local = revise(hit, x0[h], disp, z, x['k'][h], x['action'][h],
                                   contested, addr, score, source[0, h])
            risk, post, pick = predict(lo, info)
            upper, high, _ = predict(lo | uncertain, info)
            check((post <= high).all() and (high <= alarm).all(), 'bounds')
            check(np.allclose(disp[2], delta[h, 2], atol=1.e-6, rtol=0.), 'frame 42')
            if mode == 'native':
                ix = frozen[:, 0] == h
                expected = np.column_stack([frozen[ix, 1:], code[ix]])
                check(np.array_equal(local, expected), 'native path codes '+str(h))
                j = np.searchsorted(model['ids'], h)
                err = float(np.abs(risk-model['hy_risk'][j]).max())
                maxerr = max(err, maxerr)
                check(np.allclose(disp, delta[h], rtol=0., atol=1.e-6) and
                      np.array_equal(hit, first[h]) and not uncertain.any() and
                      np.array_equal(lo, ref[j]) and np.array_equal(post, model['hy'][j])
                      and err <= 1.e-6, 'native '+str(h))
            rows.append([int(h), int(d), mode])
            for key, val in dict(raw=raw, pre=pre, initial=alarm, risk=risk, upper=upper,
                                 low=post, high=high, pick=pick, disp=disp,
                                 before=np.packbits(hit, axis=-1), after=np.packbits(lo, axis=-1),
                                 unknown=np.packbits(uncertain, axis=-1)).items():
                arrays.setdefault(key, []).append(val)
            del bank, obs, field, logit, prob, gap, mask
        del tokens
        print('F2 group', int(group[0]), 'sealed rows', len(rows), flush=True)
    return dict(rows=np.asarray(rows), **{k: np.stack(v) for k, v in arrays.items()}), maxerr


def main(out, data, model, ref, density, cap, *batches):
    ids, x = op.al.c.ir.public_inputs(data)
    check(tuple(ch.wb.TAPS) == (0, 24, 36, 44, 48) and np.isin(IDS, ids).all(), 'taps')
    pins = json.loads((ref/'done.json').read_bytes())['batches'][1:]
    check([digest(cap/'done.json'), *(pinned(out, d) for d in batches)] == pins, 'captures')
    check(pinned(out, density) == op.al.transfer.PINS['density'], 'match law')
    dev = op.al.c.ir.tr.base.setup()
    p = lr.lev.fs.PINS
    with load(out, model, p['model']) as m, load(out, ref, p['fit']) as t:
        replay, drift = run(x, (cap, *batches), density, t, m, dev)
    check(len(replay['rows']) == 480, 'F2 all directed pairs')
    sha = save(out, 'cases.npz', **replay)
    seal(out, files={'cases.npz': sha}, model=p['model'], transfer=p['fit'], captures=pins,
         script=digest(Path(__file__)), density=op.al.transfer.PINS['density'],
         ambiguous=int((replay['low'] != replay['high']).sum()), replay=drift,
         disputed_sites=int(np.unpackbits(replay['unknown'], axis=-1).sum()),
         peak=torch.cuda.max_memory_allocated(), scope='F2 train-side scoring only. '
         'Point-path replacement, recipient geometry, shared surface, prior and law frozen.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
