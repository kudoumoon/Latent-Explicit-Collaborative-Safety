"""M69. Frozen M68 gate and routing. Fit convex monotone readouts on F3 only."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import event_split as es
from .leverage import check, digest, load, seal, pinned, OWNER
from .signature_targets import save

ig, eh, hc, er = es.ig, es.eh, es.hc, es.er
PIN = '4995212ac7d39cfb0efe33bbf4ebfd18374c8f0670f7ba6430835979116190c5'
ARMS = ('full', 'open', 'motion_route', 'motion', 'geometry')
MODES = {'mass': [0], 'peak': [1], 'both': [0, 1]}


def pooled(points):
    return np.stack([np.log1p(points.sum(-2)), points.max(-2)], axis=-1)


def fit(x, y, mode):
    cols = MODES[mode]
    a = x.reshape(-1, 2)[:, cols]
    mu, std = a.mean(0), a.std(0)
    check((std > 0.).all(), 'constant feature')
    X = np.column_stack([np.ones(y.size), (a-mu)/std])
    def fn(t):
        score = X@t
        grad = X.T@(expit(score)-y.ravel())/y.size
        grad[1:] += .001*t[1:]
        loss = (np.logaddexp(0., score)-y.ravel()*score).mean()+.0005*(t[1:]@t[1:])
        return loss, grad
    opt = minimize(fn, np.zeros(X.shape[1]), method='L-BFGS-B', jac=True,
                   bounds=[(None, None)]+[(0., None)]*len(cols),
                   options=dict(maxiter=600, maxcor=40, gtol=1.e-9, ftol=1.e-14))
    pg = opt.x-opt.jac
    pg[1:] = np.maximum(0., pg[1:])
    err = float(np.abs(opt.x-pg).max())
    check(opt.success and err < 1.e-6, str((opt.message, opt.nit, err)))
    theta = np.zeros(3)
    theta[1:][cols] = opt.x[1:]/std
    theta[0] = opt.x[0]-mu@theta[1:][cols]
    check(np.allclose(theta[0]+x@theta[1:], (X@opt.x).reshape(y.shape),
                      rtol=0., atol=1.e-10), 'scaling')
    return theta, dict(loss=float(opt.fun), error=err, iterations=int(opt.nit),
                       raw=theta.tolist(), norm=[mu.tolist(), std.tolist()])


def summarize(t, valid):
    """Physical nomination uses t. Only positive score reductions count as contributing."""
    check((t >= 0.).all() and (t[~valid] == 0.).all() and valid.sum() >= 4, 'support')
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(-t[idx], axis=0, kind='stable')[:4]].T
    peak = t[order, np.arange(t.shape[1])[:, None]]
    delta = np.zeros((*peak.shape, 2))
    delta[:, :, 0] = -np.log1p(-peak/(1.+t.sum(0)[:, None]))
    delta[:, 0, 1] = peak[:, 0]-peak[:, 1]
    return order, peak, delta


def route(raw, valid, bank, w, ref, name, f, tr=None):
    arm = 'full' if name in ('open', 'roll') else name
    g, r = es.ARMS[arm]
    norm = lambda k: ref[f'{k}_standard_{f}']
    if tr is not None:
        for field in (g, r):
            check(np.array_equal(norm(field), np.array(eh.standardize(raw[field][bank], valid))),
                  'train normalization')
    x = es.normalize(raw[g][bank], norm(g))
    z = es.normalize(raw['shift' if name == 'roll' else r][bank], norm(r))
    theta = ref[f'{arm}_theta_{f}']
    logits, c, _, pi = es.predict(x, z, w, theta)
    gate = c*valid
    mix = pi if name == 'open' else pi*gate[..., None]
    points = np.einsum('ipl,ipla->ipa', mix, w)
    if name != 'open':
        check(np.allclose(logits, theta[0]+theta[1]*pooled(points)[..., 0], atol=1.e-9, rtol=0.),
              'M68 event')
    return points, gate, pi, logits


def train(raw, support, index, valid, o, ref, z):
    rows, fold, y = z['rows'], z['fold'], z['active_block']
    stats = {}
    loc = z['bank_row']
    check(np.array_equal(index[loc], np.column_stack([rows, fold])), 'target model')
    for f in range(4):
        use = np.flatnonzero(fold[:39] != f)
        tr = eh.selection(index, use, o['fold'], f, True)
        te = fold == f
        check(np.array_equal(index[tr], np.column_stack([use, np.full(len(use), f)])) and
              not np.intersect1d(z['family'][use], z['family'][te]).size, 'training scope')
        for src in ('hy', 'geometry'):
            tw, ew = support[src][tr], support[src][loc[te]]
            for arm in ARMS:
                if (arm == 'geometry') != (src == 'geometry'):
                    continue
                features = pooled(route(raw, valid[use], tr, tw, ref, arm, f, True)[0])
                for mode in MODES:
                    key = arm+'_'+mode
                    theta, diag = fit(features, y[use], mode)
                    stats.setdefault(key, []).append(diag)
                    z[f'{key}_coef_{f}'] = theta
                for name in (['full', 'roll'] if arm == 'full' else [arm]):
                    t, c, pi, score = route(raw, valid[rows[te]], loc[te], ew, ref, name, f)
                    if name != 'open':
                        for suffix, value in (('', score), ('_gate', c), ('_pi', pi)):
                            check(np.allclose(value, ref[name+suffix][te], atol=1.e-9, rtol=0.),
                                  'replay '+name+suffix)
                    x = pooled(t)
                    order, peak, delta = map(np.array, zip(*(summarize(a, v)
                                                    for a, v in zip(t, valid[rows[te]]))))
                    def store(field, data):
                        shape = (len(rows), *data.shape[1:])
                        z.setdefault(name+'_'+field, np.zeros(shape, dtype=data.dtype))[te] = data
                    store('top', order)
                    store('peak4', peak)
                    store('pooled', x)
                    for mode in MODES:
                        theta = z[f'{arm}_{mode}_coef_{f}']
                        store(mode, theta[0]+x@theta[1:])
                        store(mode+'_drop', delta@theta[1:])
                    if name == 'full':
                        cap = pooled(ew.max(2)*c[..., None])
                        no_gate = pooled(ew.max(2))
                        for mode in MODES:
                            theta = z[f'full_{mode}_coef_{f}']
                            store(mode+'_caps', theta[0]+np.stack([cap, no_gate], axis=-2)@theta[1:])
            del tw, ew
        print(f, 'models', len(stats), flush=True)
    return stats


def measure(z, truth, o, arm, score, drop):
    hit = np.take_along_axis(truth, z[arm+'_top'][:39], 2) == 0
    peak = z[arm+'_peak4'][:39]
    valid = peak[:, :, 0] > 0.
    tie = peak[:, :, 0] == peak[:, :, 1]
    first = hit[:, :, 0] & valid & ~tie
    yes = score[:39] >= 0.
    joint = yes & first
    active = z['active_block'][:39]
    flip = yes & (score[:39] < drop[:39, :, 0])
    physical = (truth == 0).any(-1)
    check((physical <= active).all() and physical.sum() == 90, 'direct')
    return dict(first=int(first.sum()), four=int((hit & (peak > 0.)).any(2).sum()),
                ties=int((tie & physical).sum()), zero=int((~valid & physical).sum()),
                direct=int((first & (drop[:39, :, 0] > 0.)).sum()),
                effective_four=int((hit & (drop[:39] > 0.)).any(-1).sum()),
                joint=int(joint.sum()), removed=int((joint & flip).sum()),
                no_site=int((yes & active & ~physical).sum()), errors=er.alarm_counts(yes, o))


def changes(z, key, truth):
    src = z['original']
    dst = z[key]
    first = z['full_top'][:39, :, 0]
    tags = np.take_along_axis(truth, first[..., None], 2)[..., 0]
    return [[int(z['ids'][i]), int(a), int(first[i, a]), int(tags[i, a]),
             float(src[i, a]), float(dst[i, a])] for i, a in zip(*np.where(
                 z['active_block'][:39] & ((src[:39] >= 0.) != (dst[:39] >= 0.))))]

def dominance(state, pool):
    """Weak Pareto dominance within the same fitted fold, before any threshold."""
    quiet = ~state['base'] & ~state['pre']
    rows = []
    for i, a in zip(*np.where(quiet & state['active_block'])):
        same = state['fold'] == state['fold'][i]
        dom = quiet & same[:, None] & (pool >= pool[i, a]).all(-1)
        rows.append(dict(key=[int(state['ids'][i]), int(a)], features=pool[i, a].tolist(),
                         free=int((dom & ~state['y'] & ~state['contact']).sum()),
                         contact=int((dom & state['contact']).sum())))
    return rows


def main(out, data, bank, owner, exposure, site, prev, moment):
    check(pinned(out, exposure) == eh.EXPOSURE, 'exposure')
    receipt = json.loads((exposure/'done.json').read_bytes())
    support = {}
    for arm in ('hy', 'geometry'):
        name = arm+'.npy'
        check(digest(exposure/name) == receipt['files'][name], 'weights')
        support[arm] = np.load(exposure/name, mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        o = {k: owners[k] for k in ('ids', 'active_block', 'fold', 'component', 'linked',
                                     'fixed_block', 'contact', 'y')}
        ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']) and np.array_equal(ids[:39], np.arange(39)), 'ids')
        index, valid, raw = src['index'], src['valid'], eh.inputs(src)
    aux = np.flatnonzero(~o['linked'])
    rows = np.r_[np.arange(39), aux]
    check(len(aux) == 89 and not np.intersect1d(o['component'][aux], o['component'][:39]).size,
          'transfer isolation')
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
        for k in ('fold', 'component', 'contact'):
            check(np.array_equal(o[k][:39], sites[k]), k)
        truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None], sites['lower_m'], sites['upper_m'])
    with ig.pp.artifact(out, prev, PIN, 'physical.npz') as ref:
        z = {k: ref[k] for k in ('bank_row', 'rows', 'ids', 'fold', 'active_block', 'family')}
        check(np.array_equal(z['rows'], rows) and np.array_equal(z['ids'], ids[rows]) and
              np.array_equal(z['family'], o['component'][rows]) and
              np.array_equal(z['fold'], o['fold'][rows]) and
              np.array_equal(z['active_block'], o['active_block'][rows]), 'scope')
        z['original'] = ref['full']
        fits = train(raw, support, index, valid, o, ref, z)
        check(np.array_equal(z['full_top'][:39], ref['full_top']), 'physical ordering')
        original_drop = -np.log1p(-z['full_peak4'][:39] / np.exp(z['full_pooled'][:39, :, 0, None]))
        original_drop *= np.array([ref[f'full_theta_{i}'][1] for i in range(4)])[z['fold'][:39], None, None]
        check(np.allclose(original_drop[:, :, 0], ref['full_drop'], atol=1.e-9, rtol=0.), 'original deletion')
        paths = {'original': measure(z, truth, o, 'full', z['original'], original_drop)}
    keys = [arm+'_'+mode for arm in (*ARMS, 'roll') for mode in MODES]
    for k in keys:
        paths[k] = measure(z, truth, o, k.rsplit('_', 1)[0], z[k], z[k+'_drop'])
    # Preserve the original transfer evaluator's full and roll keys for the primary pair.
    z['full'], z['roll'] = z['full_both'], z['roll_both']
    with ig.pp.artifact(out, moment, eh.M64, 'predictions.npz') as m64:
        state = {k: m64[k] for k in (*o, 'group', 'base', 'pre', 'coverage')}
        check(all(np.array_equal(state[k], o[k][aux]) for k in o), 'transfer rows')
        scores = {k: z[k][39:] for k in (*keys, 'original', 'full', 'roll')}
        scores.update({'m64_'+k: m64[k] for k in ('gate', 'motion', 'geometry')})
    action = public['action'][ids[aux]]
    transfer = ig.evaluate(state, scores, action)
    for k in scores:
        z['quota_'+k] = state['quota_'+k]
    transfer['micron'] = es.equal_length(state, action, scores)
    curves = dict(f3=er.by_component(dict(family=z['family'][:39], active_block=z['active_block'][:39]),
                                     {k: z[k][:39] for k in paths}),
                  transfer=er.by_component(dict(family=z['family'][39:], active_block=z['active_block'][39:]),
                                           scores))
    cap = {}
    for mode in MODES:
        k = 'full_'+mode
        ch, cg = z[k+'_caps'].transpose(2, 0, 1)
        check((ch+1.e-10 >= z[k]).all() and (cg+1.e-10 >= ch).all(), 'bounds')
        cap[k] = {}
        for panel, mask in [('f3', rows < 39), ('transfer', rows >= 39)]:
            active = z['active_block'] & mask[:, None]
            cap[k][panel] = [int((active & (v < 0.)).sum()) for v in (z[k], ch, cg)]
    changed = {k: changes(z, k, truth) for k in ('full_mass', 'full_peak', 'full_both')}
    dom = {k: dominance(state, z[k+'_pooled'][39:]) for k in (*ARMS, 'roll')}
    files = {'physical.npz': save(out, 'physical.npz', **z)}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, prev=PIN, exposure=eh.EXPOSURE,
         moment=eh.M64, fits=fits, paths=paths, curves=curves, changes=changed,
         transfer=transfer, cap=cap, dominance=dom,
         scope='F3 only fitting. Full/roll aliases refer to both. Transfer active only, fixed only, '
               'both, free, contact. F3 errors reverse fixed only and both. No physical clearance.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
