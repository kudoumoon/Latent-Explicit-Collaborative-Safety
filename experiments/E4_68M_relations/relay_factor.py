"""M39. Conditional replay of M38. OUT FIT SCORE DATA TRANSFER DENSITY OWNER SITE."""
from pathlib import Path
import sys
import json

import numpy as np

from . import optional_score as os
from .leverage import check, load, digest, seal, OWNER, SEEDS
from .signature_targets import save

FIT = 'd7fdf10fde5bba8881948f98cd3051d6b762dcbc1354f56214dc30afa44dcfe0'
SCORE = '3b44991178628b10bc305481ba8e6004818488e6daf2566fd5f4b599cc9f9dc4'
MODES = ('direct', 'rr', 'pr', 'rp', 'pp', 'neighbour', 'prior')
REPLAY = dict(rr='uniform', pp='local', direct='direct')


def mix(edge, valid, delta, prob, rate, prior, member=None):
    """First letter is recipient retention. Second letter governs donors."""
    i, j, k = edge
    n = len(prior)
    check(not (i == j).any() and len(delta) == 3 and delta.shape == (*prob.shape, 3)
          and valid.shape == prob.shape and ((prior >= 0) & (prior <= 1)).all(), 'edges')
    keep = prob if member is None else None
    def pool(q):
        w = k[None]*q
        total = np.stack([np.bincount(i, weights=u, minlength=n) for u in w])
        v = np.stack([np.stack([np.bincount(i, weights=d[:, l]*u, minlength=n)
                                for l in range(3)], axis=-1)
                      for d, u in zip(delta[:, j], w, strict=True)], axis=0)
        ok = valid & (total > 0)
        return np.divide(v, total[..., None], where=ok[..., None], out=delta.copy()), ok

    def blend(w, vals):
        return w[..., None]*delta+(1.-w[..., None])*vals

    if member is not None:
        oracle, ok = pool(prob[:, j]*(member[i] == member[j]))
        return blend(prob, oracle), int((valid & ~ok).sum())
    mean, _ = pool(rate[:, None]*valid[:, j])
    custom, ok = pool(prob[:, j])
    bound, _ = pool(prob[:, j]*prior[j])
    r = rate[:, None]*valid
    return dict(direct=delta, rr=blend(r, mean), pr=blend(keep, mean),
                rp=blend(r, custom), pp=blend(keep, custom), neighbour=custom,
                prior=blend(keep, bound)), int((valid & ~ok).sum())


def fields(xyz, delta, prob, rate, prior, member=None):
    addr = os.op.al.transfer.rf.me.align.window('cpu')[0].numpy()
    i, a = np.where((addr >= 0) & (addr != np.arange(len(addr))[:, None]))
    j = addr[i, a]
    u = xyz.astype(np.float32)
    d = (u[i]-u[j]).astype(float)
    kernel = np.exp(-np.square(d).sum(-1)/(2*(os.op.al.c.R/2)**2))
    return mix((i, j, kernel), prob > 0, delta.astype(float), prob.astype(float),
               rate, prior, member)


def table(d, n, m):
    check(d.shape == n.shape == m.shape and d.dtype == n.dtype == m.dtype == bool, 'binary')
    return np.bincount((4*d+2*n+m).ravel(), minlength=8).tolist()


def compute(v, motion, valid, ctx, size):
    gap = os.sc.sweep(v.point[:size], v.plane[:size], v.action[:size], motion)
    hit = (gap < -.001) & valid[:size, None]
    law = [(w[:size], b[:size]) for w, b in ctx['law']]
    risk, alarm = os.sc.cs.estimate([hit]*len(SEEDS), ctx['source'][:, :size],
                                     law, ctx['fixed'][:size], ctx['face'][:size])
    pick = os.sc.cs.nomination(hit, ctx['source'][:, :size].mean(0))
    return dict(hit=hit, risk=risk, alarm=alarm, pick=pick)


def assemble(ids, z, v, ref, ctx, rates):
    direct = z['hy_direct']
    prob = z['hy_prob']
    check(np.isfinite(prob).all() and (prob >= 0.).all() and (prob <= 1.).all() and
          np.array_equal((prob > 0).all(1), ref['valid_site'][ids]), 'availability')
    mass = ctx['source'].mean(0)
    estimates = {k: np.empty_like(direct) for k in MODES}
    empty = 0
    for i in range(len(ids)):
        paths, count = fields(v.point[i], direct[i], prob[i], rates[i], mass[i])
        empty += count
        for key in MODES:
            estimates[key][i] = paths[key]
    return estimates, empty


def summarize(row, owner, ids, size, direct):
    y, contact = owner['y'][:size], owner['contact'][:size]
    first = np.arange(34) == 0
    base = direct['alarm'][:size]
    after = row['alarm']
    region = dict(all=np.ones_like(y), request=first, remote=~owner['linked'][:size, None],
                  remote_request=~owner['linked'][:size, None] & first)
    report = {k: os.alarms(after, base, y, contact, m) for k, m in region.items()}
    i, j = np.nonzero(after != base)
    report['changes'] = np.column_stack([ids[i], j, after[i, j], y[i, j], contact[i, j]]).tolist()
    return report


def compare(pred, owner, hist):
    d, n, m = [pred[k] for k in ('direct', 'neighbour', 'pp')]
    y, contact = owner['y'], owner['contact']
    tables = {}
    for key, cond in [('danger', y), ('contact', contact), ('free', ~(y | contact))]:
        for part, region in [('all', cond), ('request', cond & (np.arange(34) == 0))]:
            tables[part+'_'+key] = {k: table(d[k][region], n[k][region], m[k][region])
                                     for k in ('hit', 'alarm')}
    examples = []
    for i in np.flatnonzero(d['alarm'][:, 0] & ~m['alarm'][:, 0]):
        s = d['pick'][i, 0]
        check(s >= 0 and d['hit'][i, 0, s], 'direct support')
        columns = [int(hist[i]), int(s), int(y[i, 0]), int(contact[i, 0])]
        for k in MODES:
            columns.extend([int(pred[k]['hit'][i, 0, s]), int(pred[k]['alarm'][i, 0])])
        examples.append(columns)
    return tables, examples


def main(out, fit, score, data, ref, density, owner, site):
    ids, x = os.op.al.c.ir.public_inputs(data)
    public = {k: v[ids] for k, v in x.items()}
    v = os.op.al.c.ray.estimate(dict(public, valid=public['z'] > 0))
    with (load(out, fit, FIT) as z, load(out, score, SCORE) as prev,
          load(out, ref, os.op.al.c.ir.PINS['fit']) as parent):
        check(all(np.array_equal(ids, a['ids']) for a in [z, prev]) and
              np.array_equal(z['fold'], parent['fold'][ids]), 'history order')
        ctx = os.sc.sw.context(out, parent, density, dict(ids=ids))
        meta = json.loads((fit/'done.json').read_bytes())
        check(meta['script'] == digest(Path(os.op.__file__)), 'model')
        coef = []
        for k in range(4):
            name = f'weights_{k}.npz'
            check(digest(fit/name) == meta['files'][name], 'training constants')
            with np.load(fit/name) as w:
                coef.append(w['rate'])
        rates = np.stack(coef)[z['fold']]
        valid = parent['valid_site'][ids]
        est, empty = assemble(ids, z, v, parent, ctx, rates)
        for mode, name in REPLAY.items():
            initial = z['hy_'+name]
            err = np.abs(est[mode]-initial).max(-1)
            i, t, j = np.unravel_index(err.argmax(), err.shape)
            print('max', mode, err.max(), 'n_gt_tol', (err > 1.e-6).sum(),
                  'index', ids[i], t, j, 'replay', est[mode][i, t, j],
                  'stored', initial[i, t, j], flush=True)
        pred, errors, saved = {}, {}, dict(ids=ids)
        for key in MODES:
            row = compute(v, est[key], valid, ctx, len(ids))
            if key in REPLAY:
                tag = 'hy_'+REPLAY[key]
                replay = z[tag]
                drift = float(np.abs(est[key]-replay).max())
                check(drift <= 1.e-6 and np.array_equal(row['hit'], compute(
                    v, replay, valid, ctx, len(ids))['hit']), 'site replay '+key+' '+str(drift))
                check(all(np.array_equal(row[t], prev[tag+'_'+t]) for t in ('pick','alarm','risk')),
                      'alert replay '+key)
                errors[key] = drift
            pred[key] = row
            saved.update({key+'_'+t: val for t, val in row.items()})
            print(key, 'ready', flush=True)
        facts = save(out, 'blind.npz', **saved)
        # Open privileged fields only after the blind computation is complete.
        check(os.pinned(out, site) == os.op.al.c.SITE and
              digest(site/'sites.npz') == json.loads((site/'done.json').read_bytes())
              ['files']['sites.npz'], 'F3 members')
        with np.load(site/'sites.npz') as target:
            member = target['masks_active']
        brain = ctx['source'].mean(0)
        direct, prob = z['hy_direct'], z['hy_prob']
        upper = []
        absent = 0
        for i in range(39):
            value, count = fields(v.point[i], direct[i], prob[i], rates[i], brain[i], member[i])
            upper.append(value)
            absent += count
        oracle = compute(v, np.array(upper, np.float32), valid, ctx, 39)
    with load(out, owner, OWNER) as o:
        check(np.array_equal(ids, o['ids']), 'outcome order')
        reports = {k: summarize(row, o, ids, len(ids), pred['direct']) for k, row in pred.items()}
        reports['same_class_F3'] = summarize(oracle, o, ids, 39, pred['direct'])
        tables, examples = compare(pred, o, ids)
    f3 = save(out, 'class.npz', **oracle)
    seal(out, script=digest(Path(__file__)), fit=FIT, score=SCORE, owner=OWNER,
         files={'blind.npz': facts, 'class.npz': f3}, replay=errors, empty=empty, empty_F3_class=absent,
         reports=reports, tables=tables, cases=examples, methods=MODES,
         scope='Retrospective development only. Direct baseline. Counts danger free contact. '
               'Cases: id, direct pick, danger, contact, then hit and alarm pairs by method. '
               'Eight bins: direct/neighbour/pp. Oracle groups only active vs remaining.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
