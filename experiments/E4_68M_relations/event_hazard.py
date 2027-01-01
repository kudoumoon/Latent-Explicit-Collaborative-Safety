"""M65. OUT DATA BANK OWNER EXPOSURE SITE M64. Separate event fits on two panels."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import event_integral as ig, event_exposure as ee
from .leverage import check, digest, load, seal, pinned, OWNER
from .signature_targets import save

hc = ig.hc
M64 = '1c0b99a958e56e769a0c280462870ab27478d8745a62c45b5899a0fef1e123b2'
EXPOSURE = '91660e0a562ba85c6b99a54eaad654b98ae93cd22c40b55bc3391ca7c1258db3'
FIT = ('constant', 'geometry', 'motion', 'full', 'global_mean', 'shift')
ALL = (*FIT, 'roll')


def predict(theta, x, support):
    rate = np.logaddexp(0., theta[:5])
    gate = expit(x@theta[5:])
    total = np.einsum('hp,hpla->hla', gate, support)
    hazard = rate[0]+rate[1:]@np.log1p(total)
    return hazard, gate, total, rate


def objective(theta, x, support, label):
    hazard, gate, total, rate = predict(theta, x, support)
    prob = -np.expm1(-hazard)
    loss = np.where(label, -np.log(prob), hazard).mean()
    der = (1.-label/prob)/label.size
    factor = np.r_[der.sum(), np.einsum('ha,hla->l', der, np.log1p(total))]*expit(theta[:5])
    dtotal = (rate[1:, None]*der[:, None])/(1.+total)
    dgate = np.einsum('hla,hpla->hp', dtotal, support)
    slope = np.einsum('hp,hpd->d', dgate*gate*(1.-gate), x)+.001*theta[5:]
    return loss+.0005*(theta[5:]@theta[5:]), np.r_[factor, slope]


def fit(x, support, y):
    start = np.r_[-5., np.full(4, -2.), np.zeros(x.shape[-1])]
    bounds = [(-30., 30.)]*5+[(None, None)]*x.shape[-1]
    result = minimize(objective, start, args=(x, support, y), method='L-BFGS-B',
                      jac=True, bounds=bounds, options=dict(maxiter=400, maxcor=32,
                                                           ftol=1.e-13, gtol=1.e-8))
    step = result.x-result.jac
    step[:5] = np.clip(step[:5], -30., 30.)
    g = float(abs(result.x-step).max())
    check(result.success and g < 1.e-5, str((result.message, result.nit, g)))
    return result.x, [int(result.nit), g, float(result.fun), int((abs(result.x[:5]) == 30).sum())]


def standardize(raw, mask):
    v = raw[mask]
    mean, std = v.mean(0), v.std(0)
    scale = np.divide(1., std, out=np.zeros_like(std), where=std > 1.e-10)
    return mean, scale


def inputs(src):
    valid = src['valid'][src['index'][:, 0]]
    app = src['hy_appearance'].transpose(0, 2, 1, 3).reshape(*valid.shape, 6)
    shift = np.zeros_like(app)
    shared = np.zeros_like(app)
    for i, mask in enumerate(valid):
        shift[i, mask] = np.roll(app[i, mask], mask.sum()//2, axis=0)
        shared[i, mask] = app[i, mask].mean(0)
    def motion(arm):
        delta = np.linalg.norm(src[arm+'_offset'].astype(float), axis=-1)
        return np.concatenate([delta, src[arm+'_concentration']], axis=1).transpose(0, 2, 1)
    move = motion('hy')
    def join(value):
        return np.concatenate([move, value], axis=-1)
    return dict(geometry=motion('geometry'), motion=move, constant=move[..., :0],
                full=join(app), global_mean=join(shared), shift=join(shift))


def selection(index, rows, fold, f, f3):
    bank = np.flatnonzero(index[:, 1] == (f if f3 else fold[index[:, 0]]))
    take = bank[np.searchsorted(index[bank, 0], rows)]
    check(np.array_equal(index[take, 0], rows), 'alignment')
    return take


def train(raw, support, index, valid, rows, o, f3):
    y, fold, comp = o['active_block'][rows], o['fold'][rows], o['component'][rows]
    z = dict(ids=o['ids'][rows], rows=rows, fold=fold, component=comp,
             valid=valid[rows], bank_row=np.full(len(rows), -1))
    history = {name: [] for name in FIT}
    for name in ALL:
        z[name] = np.full(y.shape, np.nan)
        z[name+'_gate'] = np.full(z['valid'].shape, np.nan)
        z[name+'_rate'] = np.full((len(rows), 5), np.nan)
    for f in range(4):
        te = fold == f
        tr = ~te
        check(not np.intersect1d(comp[tr], comp[te]).size, 'asset split')
        take = selection(index, rows, o['fold'], f, f3)
        z['bank_row'][te] = take[te]
        for arm in ('geometry', 'hy'):
            train_w = support[arm][take[tr]]
            test_w = support[arm][take[te]]
            for name in FIT:
                if (name == 'geometry') != (arm == 'geometry'):
                    continue
                mean, scale = standardize(raw[name][take[tr]], z['valid'][tr])
                def features(k, pos):
                    v = np.tanh((raw[k][take[pos]]-mean)*scale)
                    return np.concatenate([np.ones((*v.shape[:2], 1)), v], axis=-1)
                theta, stat = fit(features(name, tr), train_w, y[tr])
                history[name].append(stat)
                z[f'{name}_coef_{f}'] = np.r_[theta, mean, scale]
                for key in ([name, 'roll'] if name == 'full' else [name]):
                    x = features('shift' if key == 'roll' else name, te)
                    h, g, _, r = predict(theta, x, test_w)
                    z[key][te] = h+np.log(-np.expm1(-h))
                    z[key+'_gate'][te] = g*z['valid'][te]
                    z[key+'_rate'][te] = r
                print('F3' if f3 else 'expanded', f, name, stat, flush=True)
            del train_w, test_w
    check(all(np.isfinite(v).all() for v in z.values()) and (z['bank_row'] >= 0).all(),
          'incomplete model')
    return z, history


def drops(w, c, rate):
    """Exact log survival change when one site disappears from all four paths."""
    mass = w*c[:, None, None]
    total = mass.sum(0)
    delta = -np.log1p(-mass/(1.+total))
    return np.einsum('pla,l->pa', delta, rate[1:]), rate[0]+rate[1:]@np.log1p(total)


def attributable(z, support):
    rng = np.random.default_rng(6501)
    random = np.stack([rng.choice(np.flatnonzero(v), 34) for v in z['valid']])
    z['random'] = random
    keep = {}
    for name in ALL:
        top, effect, reference, base, altered = [], [], [], [], []
        for i, j in enumerate(z['bank_row']):
            w = support['geometry' if name == 'geometry' else 'hy'][j]
            delta, h = drops(w, z[name+'_gate'][i], z[name+'_rate'][i])
            check(np.allclose(h, np.logaddexp(0., z[name][i]), atol=1.e-10, rtol=0.), 'replay')
            valid = np.flatnonzero(z['valid'][i])
            idx = valid[np.argsort(-delta[valid], axis=0, kind='stable')[:4]].T
            top.append(idx)
            ref = valid[w[valid].sum(1).argmax(0)]
            reference.append(ref)
            take = np.stack([idx[:, 0], ref, random[i]], axis=1)
            diff = delta[take, np.arange(34)[:, None]]
            check((diff >= 0.).all() and (diff <= h[:, None]+1.e-10).all(), 'contribution')
            effect.append(diff)
            base.append(h)
            altered.append(h[:, None]-diff)
        z[name+'_top'] = np.array(top)
        z[name+'_effect'] = np.array(effect)
        z[name+'_support_top'] = np.array(reference)
        lost = (np.array(base)[:, :, None] >= np.log(2.)) & (np.array(altered) < np.log(2.))
        keep[name] = dict(mean_drop=np.mean(effect, axis=(0, 1)).tolist(),
                          withdrawn=lost.sum((0, 1)).tolist())
    return keep

def physical(z, y, truth, support):
    proven = (truth == 0).any(-1)
    check((proven <= y).all() and proven.sum() == 90 and y.sum() == 96, 'truth set')
    def rank(k):
        return [int((k > 0).sum()), int((k == 0).sum()), int((k < 0).sum())]
    def match(rows):
        a = np.array(rows).reshape(-1, 3)
        close = a[:, 0] <= .1
        return dict(n=len(a), near=int(close.sum()), wins=rank(a[:, 1]),
                    near_wins=rank(a[close, 1]), weight_order=rank(a[close, 2]),
                    relative_gap=float(a[:, 0].mean()) if len(a) else None)
    table = {}
    for name in ALL:
        logits = z[name]
        top = z[name+'_top']
        tag = np.take_along_axis(truth, top, axis=2)
        yes = logits >= 0.
        y1 = tag[:, :, 0] == 0
        matching = {1: [], 3: []}
        records = []
        for i, j in enumerate(z['bank_row']):
            w = support['geometry' if name == 'geometry' else 'hy'][j]
            weight = w.sum(1)
            drop, _ = drops(w, z[name+'_gate'][i], z[name+'_rate'][i])
            for a in np.flatnonzero(proven[i]):
                v = weight[:, a]
                pos = np.flatnonzero((truth[i, a] == 0) & z['valid'][i])
                p = pos[v[pos].argmax()]
                for cat, rows in matching.items():
                    other = np.flatnonzero((truth[i, a] == cat) & z['valid'][i])
                    if not len(other):
                        continue
                    q = other[abs(v[other]-v[p]).argmin()]
                    scale = max(v[p], v[q])
                    gap = abs(v[p]-v[q])/scale if scale else 0.
                    rows.append((gap, drop[p, a]-drop[q, a], v[p]-v[q]))
                    records.append([i, a, cat, p, q, v[p], v[q], drop[p, a], drop[q, a]])
        z[name+'_match'] = np.asarray(records)
        table[name] = dict(brier=float(np.mean((expit(logits)-y)**2)),
                           nll=float(np.mean(np.logaddexp(0., logits)-y*logits)),
                           tp=int((yes & y).sum()), fp=int((yes & ~y).sum()),
                           absent=int((yes & y & ~proven).sum()),
                           first=np.bincount(tag[proven][:, 0], minlength=4).tolist(),
                           four=int((tag == 0).any(-1).sum()), joint=int((yes & y1).sum()),
                           sep=match(matching[1]), background=match(matching[3]))
    return table


def expanded(z, prev, action, support):
    check(np.array_equal(z['ids'], prev['ids']), 'expanded order')
    mass = np.log1p(support['hy'][z['bank_row']].sum(1).transpose(0, 2, 1))
    err = float(np.max(abs(-np.expm1(-mass)-prev['raw_gate'])))
    check(err < 1.e-10, 'M64 exposure')
    state = {k: prev[k] for k in ('ids', 'component', 'group', 'fold', 'linked', 'active_block',
                                  'fixed_block', 'contact', 'y', 'base', 'pre', 'coverage')}
    scores = {k: z[k] for k in ALL}
    scores.update({'m64_'+k: prev[k] for k in ['motion', 'geometry', 'gate', 'original']})
    report = ig.evaluate(state, scores, action)
    y = state['active_block']
    length = np.linalg.norm(action, axis=-1)
    h, a, b = np.where((y & ~state['fixed_block'])[:, :, None] & ~state['y'][:, None, :] &
                       (np.abs(length[:, :, None]-length[:, None, :]) <= 1.e-6))
    sel = (a >= 2) & (b >= 2)
    for key, score in scores.items():
        diff = (score[h, a]-score[h, b])[sel]
        report['panel'][key]['near'] = [int((diff > 0).sum()), int((diff == 0).sum()),
                                        int((diff < 0).sum())]
        z['quota_'+key] = state['quota_'+key]
    z['active_block'] = y
    report['replay'] = err
    return report


def main(out, data, bank, owner, exposure, site, prev):
    epin = pinned(out, exposure)
    receipt = json.loads((exposure/'done.json').read_bytes())
    check(epin == EXPOSURE and receipt['bank'] == hc.sc.gf.BANK and
          receipt['script'] == digest(Path(ee.__file__)) and
          receipt['inputs'] == digest(data/'done.json'), 'frozen input')
    support = {}
    for arm in ('hy', 'geometry'):
        name = arm+'.npy'
        check(digest(exposure/name) == receipt['files'][name], 'exposure hash')
        support[arm] = np.load(exposure/name, mmap_mode='r')
    with load(out, bank, hc.sc.gf.BANK) as src, load(out, owner, OWNER) as owners:
        index, valid = src['index'], src['valid']
        o = {k: owners[k] for k in ('ids', 'linked', 'active_block', 'fold', 'component')}
        ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
        check(np.array_equal(ids, o['ids']) and np.array_equal(ids, src['ids']) and
              np.array_equal(o['fold'], src['fold']) and np.array_equal(ids[:39], np.arange(39)),
              'input order')
        raw = inputs(src)
    remote, f3 = np.flatnonzero(~o['linked']), np.arange(39)
    check(len(remote) == 89 and not set(o['component'][remote]) & set(o['component'][f3]),
          'panel isolation')
    first, diag = train(raw, support, index, valid, remote, o, False)
    second, aux = train(raw, support, index, valid, f3, o, True)
    removals = [attributable(z, support) for z in (first, second)]
    with ig.pp.artifact(out, prev, M64, 'predictions.npz') as prior:
        report = expanded(first, prior, public['action'][ids[remote]], support)
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as sites:
        truth = hc.sc.gf.sc.cs.classify(sites['masks_active'][:, None],
                                       sites['lower_m'], sites['upper_m'])
        verification = physical(second, o['active_block'][f3], truth, support)
    files = {name: save(out, name, **array) for name, array in
             [('predictions.npz', first), ('physical.npz', second)]}
    seal(out, files=files, script=digest(Path(__file__)), inputs=digest(data/'done.json'),
         bank=hc.sc.gf.BANK, owner=OWNER, site=ig.pp.SITE, prev=M64, exposure=epin,
         diagnostics=diag, f3_fit=aux, removals=removals, physical=verification, **report,
         scope='Development only. Counts active-only, fixed-only, both, free, contact. '
         'F3 first: penetrating, separated, uncertain, background. '
         'Withdrawals: largest influence, largest raw support, random. No execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
