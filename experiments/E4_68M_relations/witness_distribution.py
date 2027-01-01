"""M75 score. Intervene on the actual content address at a matched endpoint."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import logsumexp, expit

from . import event_witness as w
from .event_witness import ap, ig, hc, field, save, scale, s, PARENT
from .leverage import check, digest, pinned, seal

PINS = {
    "joint": "7afea13bc3a1609dddb11a6944699292ab37d33a35c24cd106f67611b218fc51",
    "split": "021c2858dc24101394c3ba9d64f9101b15ce4f1732a7a7a7231c9dcb1dc4abfd",
    "shift": "a521e68a249a3ac75e49808a06ebde9e97468d694e401efb67109887e33a80b2",
    "fake": "13c0d688d629faee8ad34227010fb6782c98689beea91a27fd872d26c65dbf86"
}
METHODS = (*w.ARMS, 'roll')


def mass(addr, u):
    return np.logaddexp(logsumexp(addr, axis=-1), u)


def contrast(z, name, h, a, k, masks):
    """Two-sided replacement at each specified set of source locations."""
    score = z[name]
    before = np.stack([score[h, a], score[k, a]], -1)
    if name == 'split':
        # Only the conditional nominator receives the exchange here.
        return np.repeat(before[:, None], masks.shape[1], 1)
    addr, u, base = (z[name+'_'+j] for j in ('addr', 'u', 'base'))
    check(np.array_equal(u[h], u[k]), 'different fitted fold')
    x = addr[h, a, None]
    y = addr[k, a, None]
    if name in ('shifted', 'roll'):
        masks = np.roll(masks, masks.shape[-1]//2, axis=-1)
    return np.stack([base[h, a, None]+mass(np.where(masks, y, x), u[h, None]),
                     base[k, a, None]+mass(np.where(masks, x, y), u[k, None])], -1)


def swaps(z, name, truth, good, mask):
    h, a, k, _ = z['swaps'].T
    score = z[name]
    before = np.stack([score[h,a], score[k,a]], -1)
    two = field.region_masks(truth[h,a], truth[k,a], z['swaps'])[:, :2]
    after = contrast(z, name, h, a, k, two)
    r = z['family'][h[good]]
    eligible = mask.any(-1).all(-1)
    effects, clean = [], []
    for actions in (a[good], z['alt'][good]):
        prior = score[h[good],actions]-score[k[good],actions]
        post = contrast(z, name, h[good], actions, k[good], mask)
        effects.append((prior[:, None]-post[...,0]+post[...,1])*.5)
        clean.append(np.stack([score[h[good],actions], score[k[good],actions]], -1))
    effects = np.stack(effects, 1)
    (p,n), (b,c) = effects.transpose(1, 2, 0)
    strict = p-np.maximum.reduce([abs(b), abs(c), abs(n)])
    check(eligible.sum() == 55, 'N coverage')
    ga, gb = clean
    natural = (ga[:,0] > ga[:,1]) & (ga[:,0] > gb[:,0])
    exact = (ga[:,0] >= 0.) & (ga[:,1] < 0.) & (gb < 0.).all(-1)
    report = dict(before=before.tolist(), after=after.tolist(), effects=effects.tolist(),
                  history=int((before[:,0] > before[:,1]).sum()),
                  action=int((ga[:,0] > gb[:,0]).sum()), natural=int(natural.sum()),
                  exact=int(exact.sum()), strict=s.stats(strict[eligible], r[eligible]),
                  negative_present=eligible.tolist())
    return report


def categories(z, mask):
    return ap.er.alarm_counts(mask, z)


def support_audit(z, truth, name, source_mass):
    """Upper bound on a logit drop when replacing only the certified cells."""
    x = z[name]
    actual = np.roll(source_mass, -(source_mass.shape[-1]//2), axis=2) if name in ('roll', 'shifted') else source_mass
    p = truth == 0
    n = truth == 1
    h, a, k, _ = z['swaps'].T
    both = field.region_masks(truth[h,a], truth[k,a], z['swaps'])[:, :2]
    # Fraction of the odds, including the U category in the denominator.
    frac = np.einsum('hai,hai->ha', actual, p)
    sep = np.einsum('hai,hai->ha', actual, n)
    hh, aa = np.where(p.any(-1))
    out = dict(values=[[int(i),int(j),float(x[i,j]),float(frac[i,j]),float(sep[i,j])]
                       for i,j in zip(hh,aa)])
    if name == 'split':
        return out
    check((frac < 1.).all(), 'loss of U mass')
    after = contrast(z, name, h, a, k, both)
    pair_frac = np.einsum('ri,rki->rk', actual[h,a], both)
    check((pair_frac < 1.).all(), 'saturated odds')
    lower = x[h,a,None]+np.log1p(-pair_frac)
    check((after[...,0] >= lower-1.e-9).all(), 'logit bound')
    out['fractions'] = pair_frac.tolist()
    out['possible'] = int(((x>=0.) & (x+np.log1p(-frac)<0.) & p.any(-1)).sum())
    out['possible_pairs'] = ((x[h,a,None]>=0.) & (lower<0.)).sum(0).tolist()
    return out


def problem(z, truth, name, good, mask):
    y = z['active_block']
    pos, neg = truth == 0, truth == 1
    direct = pos.any(-1)
    u_only = y & ~direct
    addr = z[name+'_addr']
    u = z[name+'_u'][:,None]
    norm = mass(addr, u)
    logit = z[name]
    event = z[name+'_base']+norm
    check(np.array_equal(logit, z['plain']) if name == 'split' else
          np.allclose(event, logit, rtol=0., atol=1.e-10), 'event replay')
    ru = np.exp(u-norm)
    prob = expit(logit)
    address = np.exp(addr-norm[...,None])
    check(np.max(abs((address.sum(-1)+ru)*prob-prob)) < 1.e-10, 'joint mass')
    entropy = np.zeros_like(logit)
    entropy[u_only] = (norm-u)[u_only]
    entropy[direct] = (norm[direct]-(addr*pos).sum(-1)[direct]/pos.sum(-1)[direct])
    nll = np.logaddexp(0., logit)-y*logit
    emit = ru < .5
    top = addr.argmax(-1)
    actual = (top-addr.shape[-1]//2)%addr.shape[-1] if name in ('shifted','roll') else top
    def hit(where):
        return np.take_along_axis(pos, where[..., None], 2)[...,0]
    yes = logit >= 0.
    query_hit, source_hit = hit(top), hit(actual)
    # The alignment of the deployed nomination is the query index. Count both.
    for tag, array in [('top',top), ('actual',actual), ('emit',emit), ('ru',ru)]:
        z[name+'_'+tag] = array
    within = []
    for i, a in zip(*np.where(direct & neg.any(-1))):
        delta = addr[i,a,pos[i,a],None]-addr[i,a,neg[i,a]][None,:]
        within.append([int(i), int(a), float((delta>0.).mean()+.5*(delta==0.).mean())])
    check(len(within) == 84, 'within-part coverage')
    report = dict(support=support_audit(z, truth, name, address), swaps=swaps(z, name, truth, good, mask), within=within,
                  query=int(query_hit.sum()), actual=int(source_hit.sum()),
                  emitted=int((source_hit & emit).sum()), query_emitted=int((query_hit & emit).sum()),
                  joint=int((source_hit & emit & yes).sum()), joint_query=int((query_hit & emit & yes).sum()),
                  alarm=categories(z,yes), extra=categories(z,yes & ~z['baseline']),
                  pending=categories(z,~z['baseline'] & ~z['reference'] & yes),
                  request=categories(z,yes & (np.arange(34)==0)),
                  extra_request=categories(z,yes & ~z['baseline'] & (np.arange(34)==0)),
                  brier=float(np.mean((prob-y)**2)), nll=float(nll.mean()),
                  conditional=float(entropy[y].mean()), joint_loss=float((nll+entropy).mean()),
                  covers=float((address*pos).sum(-1)[direct].mean()),
                  unlocated=[[int(i),int(a),float(prob[i,a]),float(ru[i,a])] for i,a in zip(*np.where(u_only))],
                  groups=[])
    for group in np.unique(z['family']):
        sel = z['family'] == group
        report['groups'].append([int(group), int(sel.sum()), int(y[sel].sum()),
                                 int(direct[sel].sum()), int((yes & y)[sel].sum()),
                                 int((emit & source_hit)[sel].sum()), int((emit & source_hit & yes)[sel].sum()),
                                 float(entropy[sel].sum()), float(nll[sel].sum()),
                                 float(((prob-y)[sel]**2).sum())])
    for key, sub in [('located', direct), ('absent', u_only)]:
        report[key] = [int(sub.sum()), int(yes[sub].sum()), int(emit[sub].sum()),
                       float(ru[sub].mean()), float(entropy[sub].mean())]
    return report

def main(out, core, site, *jobs):
    check(len(jobs) == len(PINS) == len(w.BLOCKS), 'job count')
    with ig.pp.artifact(out, core, PARENT, 'physical.npz') as base:
        z = {k:base[k][:39] for k in ('family', 'fold', 'active_block', 'fixed_block', 'contact',
                                       'plain', 'baseline', 'reference')}
        z.update(swaps=base['swaps'], alt=base['alt'])
    with ig.pp.artifact(out, site, ig.pp.SITE, 'sites.npz') as ref:
        check(np.array_equal(ref['swap'], z['swaps']) and
              np.array_equal(ref['code'], z['fixed_block'].astype(int)+2*z['active_block']), 'match')
        truth = hc.sc.gf.sc.cs.classify(ref['masks_active'][:, None], ref['lower_m'], ref['upper_m'])
    good = np.flatnonzero(z['alt'] >= 0)
    _, mask = field.labels(truth, np.ones((39,1560),bool), z['swaps'], z['alt'], good)
    methods = {}
    keys = tuple(z)
    for job, (block, names) in zip(jobs, w.BLOCKS.items()):
        meta = json.loads((job/'done.json').read_bytes())
        check(meta['block'] == block and meta['script'] == digest(Path(w.__file__)) and
              meta['core'] == PARENT and meta['site'] == ig.pp.SITE, 'fit hash')
        with ig.pp.artifact(out, job, PINS[block], 'distribution.npz') as ref:
            check(all(np.array_equal(z[k],ref[k]) for k in keys), 'roster')
            for name in ((*names,'roll') if block == 'joint' else names):
                for k in ('', '_u', '_base', '_addr'):
                    z[name+k] = ref[name+k]
                methods[name] = problem(z, truth, name, good, mask)
                del z[name+'_addr']
                print(name, methods[name]['alarm'], methods[name]['joint'], flush=True)
    check(set(methods) == set(METHODS), 'complete')
    y = z['active_block']
    h, a, k, _ = z['swaps'].T
    fields = {}
    for name in METHODS:
        fields[name] = [[int(i),int(j),float(z[name][i,j]),float(z[name+'_ru'][i,j]),
                         int(z[name+'_top'][i,j]), int(z[name+'_actual'][i,j]),
                         int(truth[i,j,z[name+'_actual'][i,j]])]
                        for i,j in zip(*np.where(y))]
    truth_rows = [[int(i), int(j), int(z['family'][i]), int(z['fold'][i]),
                   int(z['fixed_block'][i,j]), int((truth[i,j] == 0).sum()),
                   int(z['baseline'][i,j]), int(z['reference'][i,j]), float(z['plain'][i,j])]
                  for i,j in zip(*np.where(y))]
    outcomes = {key:categories(z, z[key]) for key in ('baseline', 'reference')}
    outcomes['plain'] = categories(z,z['plain'] >= 0.)
    outcomes['total'] = categories(z,np.ones_like(y))
    check(all(np.isfinite(v).all() for v in z.values()), 'summary')
    roster = []
    for i, a in np.ndindex(y.shape):
        # All actions retained. Array layout follows the explicit published method order.
        roster.append([i, a, int(z['family'][i]), int(z['fold'][i]), int(y[i,a]),
                       int(z['fixed_block'][i,a]), int(z['contact'][i,a]), int(z['baseline'][i,a]),
                       int(z['reference'][i,a]), float(z['plain'][i,a]),
                       *[float(z[k][i,a]) for k in METHODS]])
    sha = save(out, 'witness.npz', **z)
    seal(out, files={'witness.npz':sha}, core=PARENT, pins=PINS, site=ig.pp.SITE, script=digest(Path(__file__)),
         order_methods=list(METHODS), roster=roster, methods=methods, outcomes=outcomes, fields=fields, cases=truth_rows,
         group=z['family'][h].tolist(), pairs=z['swaps'].tolist(), alt=z['alt'].tolist(),
         scope='F3 development. Offline nominations and warnings only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
