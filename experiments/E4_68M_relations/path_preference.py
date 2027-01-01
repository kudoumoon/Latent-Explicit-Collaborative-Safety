"""M58. OUT DATA ADDRESS BANK TRANSFER DENSITY OWNER SITE CHALLENGE.
Learn a single motion law per site from point-specific candidate consequences.
"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from . import historical_challenge as hc
from .leverage import check, digest, load, pinned, seal, OWNER
from .signature_targets import save

CHALLENGE = '795e2f25723eebe2be1142631da373121721d886354a927a565bd445c177cb7e'
SITE = hc.sc.gf.sc.al.c.SITE
LAWS = ('base', 'static', 'six', 'twelve')
MODELS = ('prior', 'echo', 'motion', 'blind', 'full', 'shift', 'clock')
LEFT, RIGHT = np.array(list(itertools.combinations(range(4), 2))).T


def counts(hit, label):
    """Rows are sites, columns are actions. Unknown labels never vote."""
    error = (hit != (label[:, None] == 0)) & (label[:, None] < 2)
    left = (error[:, LEFT] & ~error[:, RIGHT]).sum(-1)
    right = (~error[:, LEFT] & error[:, RIGHT]).sum(-1)
    return left, right, error.sum(-1)


def examples(h, left, right):
    n = left+right
    i, j = np.where(n)
    check(len(i) > 0, 'no preference')
    names, freq = np.unique(h[n.sum(1) > 0], return_counts=True)
    weight = n[i, j]/n.sum(1)[i]/freq[np.searchsorted(names, h[i])]/len(names)
    check(np.isclose(weight.sum(), 1.), 'weights')
    return i, j, weight, right[i, j]/n[i, j]


def choose(score):
    check(np.isfinite(score).all(), 'invalid score')
    tie = (score == score.max(1, keepdims=True)).sum(1) > 1
    return np.where(tie, 0, score.argmax(1))


def fit(x, h, left, right):
    i, j, weight, target = examples(h, left, right)
    used = x[np.unique(i)]
    center, scale = used.mean(0), used.std(0)
    scale[scale < 1e-10] = 1.
    design = np.column_stack([np.ones(len(h)), (x-center)/scale])
    diff = np.eye(4)[LEFT[j]]-np.eye(4)[RIGHT[j]]
    z = (design[i, None]*diff[:, :, None]).reshape(len(i), -1)

    def objective(b):
        v = z@b
        loss = weight@(np.logaddexp(0., v)-target*v)+.0005*(b@b)
        return loss, z.T@(weight*(expit(v)-target))+.001*b

    opt = minimize(objective, np.zeros(z.shape[1]), method='L-BFGS-B', jac=True,
                   options=dict(maxiter=200, maxcor=32, gtol=1e-8, ftol=1e-13))
    grad = float(np.abs(opt.jac).max())
    check(opt.success and grad < 1e-5, str((opt.message, grad, opt.nit)))
    return center, scale, opt.x.reshape(4, -1), [int(opt.nit), float(opt.fun), grad]


def features(mode, echo, motion, app, shifted):
    fields = []
    if mode not in ('blind', 'prior'):
        fields.append(echo[:, int(mode == 'clock')])
    if mode not in ('prior', 'echo'):
        fields.append(motion)
    if mode in ('blind', 'full', 'shift', 'clock'):
        fields.append(shifted if mode == 'shift' else app)
    return np.column_stack(fields) if fields else np.empty((len(motion), 0))


def describe(reply, offset, concentration, app, wrong):
    echo = np.stack([(reply[..., a:b] == r).mean(-1)
                     for a, b in ((0, 4), (4, 8), (8, 18)) for r in (1, -1)], -1)
    velocity = np.diff(np.concatenate([np.zeros_like(offset[:1]), offset[::-1]]),
                       axis=0)/np.array([6., 6., 12.])[:, None, None]
    motion = np.vstack([np.linalg.norm(offset, axis=-1),
                        np.linalg.norm(np.diff(velocity, axis=0), axis=-1), concentration]).T
    return (echo.transpose(2, 0, 1, 3).reshape(len(motion), 2, -1), motion,
            *(a.transpose(1, 0, 2).reshape(len(motion), -1) for a in (app, wrong)))


def samples(cache, view, public, ids, active, ch):
    # Predict every valid F3 site and every frozen M57 site. No test labels used.
    rows, hits, fields = [], [], []
    bank = {k: cache[k] for k in ('index', 'valid', 'fold', 'hy_offset', 'hy_concentration',
                                 'hy_appearance', 'shifted_appearance')}
    fold = bank['fold']
    check(np.array_equal(bank['index'], hc.sc.gf.gb.roster(fold)), 'M50 roster')
    sites, echoes = ch['sites'], ch['replies']
    pointers = np.full(len(sites), -1, int)
    size = 0
    for slot, (i, k) in enumerate(bank['index']):
        test = fold[i] == k
        r = np.flatnonzero(sites[:, 0] == i)
        loc = sites[r, 1]
        if i < 39:
            loc = np.flatnonzero(bank['valid'][i] if test else (bank['valid'][i] & active[i]))
        if not len(loc):
            continue
        check(bank['valid'][i, loc].all(), 'invalid site')
        off = bank['hy_offset'][slot][:, loc].astype(float)
        path = hc.history(view.point[i, loc], off)
        if i < 39:
            reply = hc.measure(path, public['k'][ids[i]].astype(float),
                               public['z'][ids[i]].astype(float))
            hits.append(hc.outcomes(path, view.action[i]).any(1).transpose(2, 0, 1))
        else:
            reply = echoes[:, :, r]
        if test:
            address = np.searchsorted(loc, sites[r, 1])
            check(np.array_equal(loc[address], sites[r, 1]) and
                  np.array_equal(reply[:, :, address], echoes[:, :, r]), 'M57 echo identity')
            pointers[r] = size+address
        fields.append(describe(reply, off, *(bank[key][slot][:, loc].astype(float)
                                             for key in ('hy_concentration', 'hy_appearance',
                                                         'shifted_appearance'))))
        rows.append(np.column_stack([np.full(len(loc), v) for v in (i, k)]+[loc]))
        size += len(loc)
    check((pointers >= 0).all(), 'missing frozen site')
    table, hit = np.concatenate(rows), np.concatenate(hits)
    pairs = ch['pairs']
    subset = pairs[:, 0] < 39
    check((table[:len(hit), 0] < 39).all() and np.array_equal(
        hit[pointers[ch['back'][subset]], :, pairs[subset, 1]],
        ch['segments'].any(1)[:, subset].T), 'M57 reach identity')
    return table, hit, pointers, [np.concatenate(part) for part in zip(*fields)]


def learn(table, hit, fields, fold, truth):
    h, k, p = table.T
    test = k == fold[h]
    bank, info = {}, {}
    check((h[~test] < 39).all(), 'fit scope')
    for mode in MODELS:
        x = features(mode, *fields)
        score = np.full((len(h), 4), np.nan)
        info[mode] = []
        for f in range(4):
            rows, infer = np.where((k == f) & ~test)[0], (k == f) & test
            label = truth[h[rows], :, p[rows]]
            a, b, _ = counts(hit[rows], label)
            c, s, w, log = fit(x[rows], h[rows], a, b)
            score[infer] = np.column_stack([np.ones(infer.sum()), (x[infer]-c)/s])@w.T
            for key, arr in zip(('center', 'scale', 'coef'), (c, s, w)):
                bank[f'{mode}_{f}_{key}'] = arr
            info[mode].append([int(((a+b).sum(1) > 0).sum()), int((a+b).sum()), *log])
        bank[mode+'_scores'] = score[test]
    return bank, info


def remove(pick, back, gates, events):
    j = pick[back]
    row = np.arange(len(j))
    gated = gates[j, row]
    raw = ~events[j, row]
    check((gated <= raw).all(), 'unsupported withdrawal')
    return gated, raw


def replay(ch, old, ctx, out):
    _, kept, locked = hc.retained(old)
    pairs, back = ch['pairs'], ch['back']
    check(np.array_equal(np.argwhere(kept & ~locked), pairs), 'M46 bank')
    gates = ch['withdrawals'][[hc.MODES.index(l) for l in LAWS]]
    events = ch['segments'].any(1)
    check(events[0].all(), 'unassigned')
    pool = gates.any(0)
    out.update(pool=pool, first=ch['segments'][0, 0], pairs=pairs, ids=ch['ids'])
    for mode in (*LAWS, *MODELS, 'union'):
        if mode == 'union':
            variants = [pool]
        else:
            variants = remove(out[mode+'_pick'][out['lookup']], back, gates, events)
        for suffix, withdrawn in zip(('', '_raw'), variants):
            bits = kept.copy()
            bits[tuple(pairs[withdrawn].T)] = False
            risk, alarm = hc.read(bits, ctx)
            name = mode+suffix
            out[name+'_drop'] = withdrawn
            out[name+'_risk'] = risk
            out[name] = alarm | ch['extra']
            check((out[name] <= ch['base']).all(), 'unexpected addition')
            if mode in LAWS and not suffix:
                check(np.array_equal(ch[mode], out[name]), 'M57 control '+mode)
    check(all((out['union'] <= out[m]).all() for m in (*LAWS, *MODELS)), 'envelope')


def score_points(out, truth, component):
    table = out['table']
    ii = np.where(table[:, 0] < 39)[0]
    h, _, p = table[ii].T
    label = truth[h, :, p]
    ids = np.where(label[:, 0] < 3)[0]
    x, y = out['hit'][ids], label[ids]
    check(np.array_equal(ii, np.arange(len(ii))) and len(ids) == 4065, 'evaluation coverage')
    a, b, error = counts(x, y)
    known = y < 2
    result = {}
    for mode in (*LAWS, *MODELS):
        choice = out[mode+'_pick'][ids]
        pred = x[np.arange(len(ids)), choice]
        missed = ((y == 0) & ~pred).sum(1)
        spurious = ((y == 1) & pred).sum(1)
        hist = np.column_stack([np.bincount(h[ids], weights=v, minlength=39)
                                for v in (missed, spurious, known.sum(1))]).astype(int)
        result[mode] = dict(choice=np.bincount(choice, minlength=4).tolist(),
                            totals=hist.sum(0).tolist(), history=hist.tolist(),
                            macro=float(((hist[:, 0]+hist[:, 1])/hist[:, 2]).mean()))
    return dict(models=result, labels=np.bincount(y.ravel(), minlength=3).tolist(),
                component=component.tolist(), informative=int(((a+b).sum(1) > 0).sum()),
                conflict=int(((a*b).sum(1) > 0).sum()),
                site_min=int(error.min(1).sum()),
                action_min=int(((x != (y[:, None] == 0)).all(1) & known).sum()))


def score_panel(out, owner):
    y, touch = owner['y'], owner['contact']
    check(np.array_equal(owner['ids'], out['ids']), 'labels')
    result = {}
    for k in [k[:-5] for k in out if k.endswith('_drop')]:
        alert = out[k]
        i, a = np.where(out['base'] & ~alert)
        result[k] = dict(alerts=hc.sc.counts(alert, y, touch),
                         original=hc.sc.counts(alert[:, :1], y[:, :1], touch[:, :1]),
                         drops=int(out[k+'_drop'].sum()),
                         changes=np.column_stack([out['ids'][i], a, y[i, a], touch[i, a],
                                                  owner['component'][i]]).tolist())
    return result


def artifact(out, folder, expected, key):
    check(pinned(out, folder) == expected and digest(folder/key) ==
          json.loads((folder/'done.json').read_bytes())['files'][key], key)
    return np.load(folder/key, allow_pickle=False)


def main(out, data, address, bank, transfer, density, owner, site, challenge):
    torch.set_num_threads(3)
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    sub = {k: v[ids] for k, v in public.items()}
    view = hc.ae.ct.al.c.ray.estimate(dict(sub, valid=sub['z'] > 0))
    with (load(out, address, hc.ADDRESS) as old, load(out, bank, hc.sc.gf.BANK) as cache,
          load(out, transfer, hc.ae.ct.PINS['fit']) as ref,
          artifact(out, site, SITE, 'sites.npz') as loc,
          artifact(out, challenge, CHALLENGE, 'predictions.npz') as ch):
        fold, component = cache['fold'], loc['component']
        check(all(np.array_equal(ids, z['ids']) for z in (cache, old, ch)) and
              np.array_equal(view.action, ch['action']) and np.array_equal(ids[:39], np.arange(39))
              and np.array_equal(fold[:39], loc['fold']) and np.array_equal(fold, old['fold'])
              and all(len(set(fold[:39][component == g])) == 1 for g in set(component)), 'folds')
        active = loc['masks_active']
        truth = hc.sc.gf.sc.cs.classify(active[:, None], loc['lower_m'], loc['upper_m'])
        table, hit, pointers, inputs = samples(cache, view, public, ids, active, ch)
        z, fits = learn(table, hit, inputs, fold, truth)
        test = table[:, 1] == fold[table[:, 0]]
        check(test[pointers].all(), 'held roster')
        z.update(table=table[test], hit=hit[test[:len(hit)]], fold=fold,
                 lookup=np.cumsum(test)[pointers]-1)
        for j, law in enumerate(LAWS):
            z[law+'_pick'] = np.full(test.sum(), j)
        for name in MODELS:
            z[name+'_pick'] = choose(z[name+'_scores'])
        replay(ch, old, hc.ae.ct.sc.sw.context(out, ref, density, old), z)
    files = {'predictions.npz': save(out, 'predictions.npz', **z)}
    points = score_points(z, truth, component)
    with load(out, owner, OWNER) as o:
        report = score_panel(z, o)
    seal(out, files=files, script=digest(Path(__file__)), address=hc.ADDRESS, bank=hc.sc.gf.BANK,
         owner=OWNER, transfer=hc.ae.ct.PINS['fit'], density=hc.ae.ct.al.transfer.PINS['density'],
         site=SITE, challenge=CHALLENGE, fits=fits, points=points, panel=report,
         first=int(z['first'].sum()), first_pool=int((z['first'] & z['pool']).sum()),
         scope='Development only. Fits: sites, votes, iterations, loss, max abs gradient. '
         'Point counts: missed certified, spurious separated, known. Alert counts: danger, '
         'free, contact. Changes: id, action, danger, contact, component. '
         'Raw is unrestricted removal. Union bounds gated removals. No execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
