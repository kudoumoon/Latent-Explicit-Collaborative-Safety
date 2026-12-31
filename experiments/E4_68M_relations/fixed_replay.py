"""M15c. OUT PREP TARGET OWNERS GROUP DATA BASE SCORE TRACE. F3 development."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import claim_score as cs, curve_score, persistent_field as pf, wide, witness_score
from .train import truth, TARGET, OWNERS

SCORE = '0640d9d69aef3468607fe3b2b8d659ac0546aa50998fa83d87e9f165d847dc37'
TRACE = '073055ad36f846c82cb01ab7afae00c143d1e4f1ca322cfc5a6210520af106dd'
KEYS = ('miss','fixed_miss','active_miss','dual_miss','false_free','false_contact',
        'original_miss','original_false_free','swap_both','alt_both','swap_win',
        'release_keep','release_lose','brier')


def designs(x):
    a, c = x['action'], x['coverage']
    def join(*fields):
        return np.concatenate(fields, axis=-1)
    return dict(action=a, layout=join(a, c[..., pf.LAYOUT]),
                single=join(a, c, x['single']), stable=join(a, c, x['stable']),
                both=join(a, c, x['single'], x['stable']))


def objective(w, x, y):
    score = x @ w[1:] + w[0]
    diff = (expit(score)-y)/3.
    reg = x.shape[1]
    value = np.logaddexp(0., (1.-2.*y)*score).sum()/3. + .5*reg*w[1:].dot(w[1:])
    return value, np.r_[diff.sum(), x.T @ diff + reg*w[1:]]


def fit(x, y, test):
    mean, scale = x.mean(0), x.std(0)
    keep = np.ptp(x, axis=0) > 0.
    def transform(row):
        return np.divide(row-mean, scale, out=np.zeros_like(row), where=keep)
    x = transform(x)
    model = minimize(objective, np.zeros(x.shape[1]+1), args=(x,y), jac=True,
                     method='L-BFGS-B', options=dict(maxiter=500, ftol=1.e-12, gtol=1.e-8))
    check(model.success and np.isfinite(model.x).all(), 'fit failed '+str(model.message))
    out = expit(transform(test) @ model.x[1:] + model.x[0])
    return out, dict(weight=model.x, mean=mean, scale=scale, keep=keep)


def stationary(public):
    point, _, action, _, _, _, stable = pf.observations(public)
    sphere = []
    for p, a, keep in zip(point, action, stable):
        length = np.square(a).sum(-1, keepdims=True)
        t = np.divide(a @ p.T, length, out=np.zeros((len(a),len(p))), where=length > 0)
        dist = np.linalg.norm(p[None]-np.clip(t,0.,1.)[...,None]*a[:,None], axis=-1)
        sphere.append(((dist < pf.RADIUS-pf.TOL) & keep).any(-1))
    return np.stack(sphere)


def learn(public, masks, code, cases):
    inputs = designs(pf.features(public))
    sphere = stationary(public)
    fold = np.full(len(code), -1)
    output = {name:np.full(code.shape, np.nan) for name in inputs}
    for k, mask in enumerate(masks):
        tr, te = [np.flatnonzero(mask[m]) for m in ('core','test_core')]
        check((fold[te] == -1).all() and np.array_equal(np.sort(np.r_[tr,te]), np.arange(len(code))),
              'partition')
        fold[te] = k
        for name, x in inputs.items():
            d = x.shape[-1]
            prob, fields = fit(x[tr].reshape(-1,d), (code[tr]%2).ravel(), x[te])
            output[name][te] = prob
            cases.update({f'{name}_{k}_{key}': value for key,value in fields.items()})
    check((fold >= 0).all() and np.array_equal(fold,fold[::3].repeat(3)), 'triple isolation')
    for name, x in inputs.items():
        check(np.isfinite(output[name]).all(), 'complete predictions')
        cases['input_'+name] = x
    return output, sphere, fold


def loads(base, score):
    parent = json.loads((base/'done.json').read_bytes())
    review = json.loads((score/'done.json').read_bytes())
    check(review['base'] == cs.BASE and digest(score/'cases.npz') == review['files']['cases.npz'],
          'archived scores')
    with np.load(score/'cases.npz') as z:
        fields = ('code','component','fold','contact','swap','alt','release','same','reverse')
        panel = {k:z[k] for k in fields}
        f = cs.ms.probability(z['hy_fixed'])
        readings = {'alone':np.zeros_like(f)}
        for arm in cs.ARMS:
            p = []
            for i, seed in enumerate(cs.ms.SEEDS):
                name = f'{arm}_rank_{seed}.npz'
                check(parent['files'][name] == digest(base/name), 'rank hash')
                with np.load(base/name) as bank:
                    check(np.array_equal(bank['fixed'], z['hy_fixed'][i]), 'shared fixed score')
                    p.append(expit(bank['bias'][:,None] +
                                   bank['weight'][:,None]*bank['support'].max(-1)))
            readings[arm+'_rank'] = np.stack(p)
        for mode in ('compact','content','binary'):
            readings['hy_'+mode] = 1.-z['hy_'+mode+'_prob'][...,0].astype(float)
        for name, a in readings.items():
            if name == 'alone':
                continue
            given = z[name+'_mean_risk']
            fresh = (f+(1.-f)*a).mean(0)
            check(np.allclose(fresh,given,rtol=0,atol=1.e-6)
                  and np.array_equal(fresh >= .5,given >= .5),'reference score '+name)
    return panel, f, readings


def focus(path, code):
    check(digest(path) == TRACE, 'I archive hash')
    with path.open() as fp:
        records = list(csv.DictReader(fp))
    mask = np.zeros_like(code,bool)
    for r in records:
        check(r['penetrating']=='static' and not int(r['support_other']), 'trace source')
        mask[int(r['h']), int(r['a'])] = True
    check(len(records)==mask.sum()==143 and np.all(code[mask]==1), 'I trace')
    return mask


def balance(was, now, mask, component):
    gains = mask & ~was & now
    losses = mask & was & ~now
    net = gains.astype(int)-losses
    by = [int(net[component == i].sum()) for i in np.unique(component)]
    return dict(gain=int(gains.sum()), loss=int(losses.sum()), by=by,
                without_best=int(net.sum())-max(by))


def fixed_report(f, code, old, component, unseen):
    alarm, truth = f>=.5, (code%2)>0
    grouping = f.reshape(-1,3,f.shape[-1])
    delta = np.ptp(grouping,axis=1)
    return dict(source_brier=float(np.mean((f-truth)**2)), miss=int((truth & ~alarm).sum()),
                false=int((~truth & alarm).sum()), original_false=int((~truth & alarm)[:,0].sum()),
                flips=int(((grouping.max(1)>=.5) & (grouping.min(1)<.5)).sum()),
                drift=float(delta.mean()), max_drift=float(delta.max()),
                net=balance(old>=.5,alarm,truth,component), blind_hit=int((unseen&alarm).sum()))


def summarize(risk, reference, panel, unseen):
    v = cs.action_values(panel, panel, risk)
    code = panel['code']
    a, b = risk>=.5, reference>=.5
    h = panel['component']
    row = {}
    for key in KEYS:
        value = v[key][1]
        row[key] = float(value.mean()) if key == 'brier' else int(value.sum())
    row['blind_alarm'] = int(a[unseen].sum())
    for label, mask in [('danger',code>0), ('fixed_only',code==1), ('active_only',code==2),
                        ('legal',code==0)]:
        row[label] = balance(b,a,mask,h)
    return row


def main(out, prep, target, owners, group, data, base, score, trace):
    check(cs.pinned(out,base)==cs.BASE and cs.pinned(out,score)==SCORE
          and digest(prep/'public.npz') == witness_score.PUBLIC, 'inputs')
    code = truth(target, owners)
    check(np.array_equal(code%2,(code[::3]%2).repeat(3,axis=0)), 'fixed invariance')
    public, _, masks, _ = wide.read(data, group)
    cases = {}
    with np.load(prep/'public.npz') as src:
        check(np.array_equal(src['action'], public['action'][:39]), 'candidate order')
        fits, sphere, fold = learn(src, masks, code, cases)
    # No old predictions, I labels, or scoring masks enter training.
    panel, f, readings = loads(base, score)
    check(np.array_equal(panel['fold'],fold) and np.array_equal(panel['code'],code),'alignment')
    unseen = focus(trace, code)
    cases.update(panel, unseen=unseen, sphere=sphere)
    surfaces = dict(m4=f, protected=np.where(sphere[None],1.,f))
    surfaces.update({name:np.broadcast_to(value, f.shape) for name,value in fits.items()})
    static, result, seeds = {}, {}, {}
    for name, fixed in surfaces.items():
        cases[name+'_fixed'] = fixed
        static[name] = fixed_report(fixed.mean(0), code, f.mean(0), panel['component'], unseen)
        result[name], seeds[name] = {}, {}
        for method, active in readings.items():
            reference = f+(1.-f)*active
            probs = fixed+(1.-fixed)*active
            check(np.isfinite(probs).all() and (probs>=fixed).all(), 'protected lower bound')
            cases[name+'_'+method] = probs
            row = summarize(probs.mean(0), reference.mean(0), panel, unseen)
            result[name][method] = row
            if method == 'hy_rank':
                seeds[name] = [{k:v for k,v in summarize(x,y,panel,unseen).items() if k in KEYS}
                               for x,y in zip(probs,reference)]
                print(name,row,flush=True)
    files = {'cases.npz':cs.ws.signature_targets.save(out, 'cases.npz', **cases)}
    seal(out, base=cs.BASE, score=SCORE, trace=TRACE, public=witness_score.PUBLIC,
         target=TARGET, owners=OWNERS, group=wide.GROUP, data=wide.DATA, names=pf.NAMES,
         script=digest(Path(__file__)), field=digest(Path(pf.__file__)), files=files,
         fixed=static, combined=result, seeds=seeds,
         scope='F3 OOF offline warnings. Predicted fixed support, not a permission to execute. '
               'Protected is an alarm union; do not treat its score as a forecast. '
               'Balance reports gains and losses of alarms, including extra alarms on legal actions. '
               'Blind labels are offline only. Active-only gains from fixed updates are not activity attribution.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
