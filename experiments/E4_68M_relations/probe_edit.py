"""M10b CPU. OUT PROBE PARENT SITE PREP. Only done.json is shareable."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import probe_score as ps, site_edit as se
from .curve_fit import pinned

SITE = 'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812'
EFFECT = '2095ee8b25669b33c619715e3bb72af9fa824df4e169b1ecbe320421d8b4a9c2'
GROUPS = ('physical', 'separated', 'other_active', 'outside')
BITS = np.arange(16)[:, None] & (1 << np.arange(4))


def classify(active, lower, upper):
    check(np.array_equal(np.isfinite(lower), np.isfinite(upper))
          and np.array_equal(np.isfinite(lower), np.broadcast_to(active, lower.shape))
          and (lower[np.isfinite(lower)] <= upper[np.isfinite(upper)]).all(), 'bounds coverage')
    return np.select([upper < -.001, lower > .001, active], [0, 1, 2], default=3)


def paired_groups(x, y):
    check(np.array_equal(x == 3, y == 3), 'different material at identical endpoint')
    return np.select([(x == 0) & (y == 1), (x == 1) & (y == 1), x != 3],
                     [0, 1, 2], default=3)


def combinations(old, new, groups):
    """All substitutions under one max. Empty categories are inert."""
    check(old.shape == new.shape == groups.shape and np.isin(groups, np.arange(4)).all(),
          'group coordinates')
    def maxima(data):
        return np.stack([np.max(data, axis=-1, where=groups == k, initial=-np.inf)
                         for k in range(4)], -1)
    peaks = np.where(BITS, maxima(new)[..., None, :], maxima(old)[..., None, :]).max(-1)
    check(np.array_equal(peaks[..., 0], old.max(-1))
          and np.array_equal(peaks[..., -1], new.max(-1)), 'support composition')
    return peaks


def swap_rows(swap):
    h, a, k, b = swap.T
    return np.stack([h, k], -1), np.stack([a, b], -1)


def inputs(out, model, parent, site, prep):
    check(pinned(out, site) == SITE and pinned(out, parent) == EFFECT, 'sealed upstreams')
    origin = json.loads((parent/'done.json').read_bytes())
    pin, meta = ps.checks(out, model, origin, EFFECT)
    score = json.loads((site/'done.json').read_bytes())
    check(digest(site/'sites.npz') == score['files']['sites.npz']
          and digest(prep/'public.npz') == meta['public'], 'archive content')
    with np.load(site/'sites.npz') as src:
        panel = {k:src[k] for k in ('component','fold','code','swap','contact')}
        group = classify(src['masks_active'][:, None], src['lower_m'], src['upper_m'])
    h, a = swap_rows(panel['swap'])
    with np.load(prep/'public.npz') as obs:
        for v in (obs['k'][h], obs['z'][h,48], obs['action'][h,a],
                  panel['component'][h], panel['fold'][h]):
            check(np.array_equal(v[:, 0], v[:, 1]), 'different endpoint data')
    check(h.shape == (90, 2) and (a[:, 0] == a[:, 1]).all() and
          (h[:, 0]//3 == h[:, 1]//3).all() and np.array_equal(
          panel['code'][h,a], np.tile([2, 0], (90,1))), 'swap pairs')
    pair = paired_groups(group[h[:,0],a[:,0]], group[h[:,1],a[:,1]])
    return pin, meta, origin, panel, group, np.broadcast_to(pair[:,None], (*h.shape,pair.shape[-1]))


def fields(folder, meta, name, seed, probe):
    path = folder/f'{name}_{seed}.npz'
    check(digest(path) == meta['files'][path.name], 'field digest')
    with np.load(path) as z:
        row = {k:z[k] for k in ['support','source','fixed','risk']}
        if probe:
            row['old_law'] = z['fixed_law_risk']
    check(all(np.isfinite(x).all() for x in row.values()), 'nonfinite predictions')
    return row


def verify(p, y):
    check(np.allclose(p,y,rtol=0,atol=1.e-6) and np.array_equal(p >= .5, y >= .5),
          'probability drift')
    return float(abs(p-y).max())


def compute(model, parent, meta, origin, name, panel, group, pair):
    prior = name if name in ps.ARMS[3:] else 'effect'
    h, a = swap_rows(panel['swap'])
    fold = panel['fold']
    data, drift = {}, []
    for seed in ps.ms.SEEDS:
        before = fields(parent, origin, prior, seed, False)
        after = fields(model, meta, name, seed, True)
        check(all(np.array_equal(before[k], after[k]) for k in ('source','fixed')),
              'frozen field changed')
        x, y, fixed = before['support'], after['support'], after['fixed']
        peaks = combinations(x, y, group)
        paired = combinations(x[h,a], y[h,a], pair)
        check(np.array_equal(peaks[h,a][..., [0,15]], paired[..., [0,15]]), 'pair peaks')
        result = dict(peaks=peaks, paired=paired, parent=before['risk'],
                      new=after['risk'], cross=after['old_law'], fixed=ps.ms.probability(fixed))
        for key, root, receipt, arm in [('old',parent,origin,prior), ('fit',model,meta,name)]:
            law = se.mx.laws(root,receipt,arm,seed,fold)
            p = se.risk(peaks,fixed,fold,law)
            result[key] = p
            result[key+'_pair'] = se.risk(paired,fixed[h,a],fold[h[:,0]],law)
            if key == 'old':
                drift.extend([verify(p[...,0], before['risk']), verify(p[...,15], after['old_law'])])
            else:
                drift.append(verify(p[...,15], after['risk']))
        for k, v in result.items():
            data.setdefault(k, []).append(v)
    raw = {k:np.stack(v) for k,v in data.items()}
    avg = {k:v.mean(0,dtype=float) for k,v in raw.items()}
    drift.extend([verify(avg[k][...,i], avg[control]) for k,i,control in
                  [('old',0,'parent'), ('fit',15,'new'), ('old',15,'cross')]])
    return raw, avg, max(drift)


def success(x):
    return (x[:, 0] >= .5) & (x[:, 1] < .5)


def pair_evidence(s, base):
    r = success(s)
    gain = ~r[:,0] & r[:,15]
    loss = r[:,0] & ~r[:,15]
    return dict(both=int(r[:,15].sum()), before=int(r[:,0].sum()), gain=int(gain.sum()),
                loss=int(loss.sum()), fixed_floor=int(base.sum()),
                by_group=credit(r,gain)), gain


def credit(outcome, gain):
    # Conditional on an improvement under all four changes. Substitutes can overlap.
    return {label:dict(alone=int((gain & outcome[...,1<<i]).sum()),
                       necessary=int((gain & ~outcome[...,15^(1<<i)]).sum()),
                       both=int((gain & outcome[...,1<<i] & ~outcome[...,15^(1<<i)]).sum()))
            for i,label in enumerate(GROUPS)}


def ordering(x):
    high, low = x[:,0], x[:,1]
    win = high > low
    new = win[:,15] & ~win[:,0]
    lost = win[:,0] & ~win[:,15]
    up = high[:,15] > high[:,0]
    down = low[:,15] < low[:,0]
    return dict(before=int(win[:,0].sum()), after=int(win[:,15].sum()),
                gained=int(new.sum()), lost=int(lost.sum()),
                only_danger_up=int((new & up & ~down).sum()),
                only_legal_down=int((new & ~up & down).sum()),
                both_help=int((new & up & down).sum()), by_group=credit(win, new))


def report(p, panel):
    code, contact = panel['code'], panel['contact']
    h, a = swap_rows(panel['swap'])
    floor = p['fixed'][h[:,1],a[:,1]] >= .5
    report = dict(peak=ordering(p['paired']))
    gains, restores = [], []
    for version in ('old','fit'):
        alarm = p[version] >= .5
        improved = ~alarm[...,0] & alarm[...,15] & (code > 0)
        pairs = p[version+'_pair']
        check(np.array_equal(alarm[h,a][..., [0,15]], (pairs >= .5)[..., [0,15]]),
              'pair threshold mismatch')
        test, gain = pair_evidence(pairs, floor)
        test.update(order=ordering(pairs), recover=credit(alarm,improved))
        for label, mask in [('fixed',code==1), ('active',code==2), ('dual',code==3),
                            ('free',(code==0) & ~contact), ('contact',contact)]:
            b, e = alarm[...,0][mask], alarm[...,15][mask]
            test[label] = dict(n=int(mask.sum()), before=int(b.sum()), after=int(e.sum()),
                               add=int((~b&e).sum()), drop=int((b&~e).sum()))
        gains.append(gain)
        restores.append(improved)
        report[version] = test
    common = gains[0] & gains[1]
    recovered = restores[0] & restores[1]
    report['stable_gains'] = dict(pairs=int(common.sum()), recovered=int(recovered.sum()),
                                  components=int(len(np.unique(panel['component'][h[common,0]]))),
                                  physical_alone=int((recovered & (p['fit'][...,1]>=.5)
                                                     & (p['old'][...,1]>=.5)).sum()),
                                  physical_necessary=int((recovered & (p['fit'][...,14]<.5)
                                                         & (p['old'][...,14]<.5)).sum()))
    return report


def main(out, model, parent, site, prep):
    pin, meta, origin, panel, group, pair = inputs(out,model,parent,site,prep)
    methods, files = {}, {}
    path = out/'groups.npz'
    with path.open('xb') as fp:
        np.savez_compressed(fp, **panel, group=group, pair=pair)
    files[path.name] = digest(path)
    for arm in ps.ARMS:
        data, p, drift = compute(model,parent,meta,origin,arm,panel,group,pair)
        methods[arm] = dict(average=report(p,panel), drift=drift,
                            seeds=[report({k:v[i] for k,v in data.items()},panel)
                                   for i in range(len(ps.ms.SEEDS))])
        path = out/(arm+'.npz')
        with path.open('xb') as fp:
            np.savez_compressed(fp, **data)
        files[path.name] = digest(path)
        print(arm, methods[arm]['average']['stable_gains'], flush=True)
    seal(out, model=pin, parent=EFFECT, site=SITE, files=files, script=digest(Path(__file__)),
         methods=methods, seeds=ps.ms.SEEDS, groups=GROUPS,
         scope='Training-side M10b attribution. Groups use scoring truth only. All 16 subsets '
         'of motion changes tested under parent and refitted calibrations. Swap masks use '
         'the same centres at both ends. Physical requires upper below -1 mm at the danger '
         'endpoint and lower above +1 mm at the legal one for swaps. No execution.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
