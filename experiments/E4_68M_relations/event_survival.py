"""M62. OUT DATA ADDRESS TRANSFER DENSITY OWNER SITE CHALLENGE M60 M61.
Separate surviving source proposals from retained event-level warnings.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from . import group_model as gm, marginal_gap as mg
from .leverage import check, digest, load, seal, OWNER
from .signature_targets import save

pp, hc, es = mg.pp, mg.hc, mg.es
M61 = 'ad16766e32d7168197535e91c9dff37590d3ab077c6f0a7756e04e98b1241652'
ARMS = ('full', 'motion', 'shift', 'clock', 'prior', 'uniform', 'binary', 'rank_echo')


def cluster(pairs, xyz):
    code = pairs[:, 0]*34+pairs[:, 1]
    names, inverse = np.unique(code, return_inverse=True)
    group = np.full(len(code), -1)
    n = 0
    for a in names:
        idx = np.flatnonzero(code == a)
        sites = pairs[idx, 2]
        check((np.diff(sites) > 0).all(), 'panel order')
        bits = np.zeros(xyz.shape[1], bool)
        bits[sites] = True
        for loc, _ in gm.groups(bits, xyz[a//34]):
            group[idx[np.searchsorted(sites, loc)]] = n
            n += 1
    check((group >= 0).all() and (np.bincount(group) > 0).all(), 'coverage')
    return group, inverse.ravel(), names


def maximum(x, g):
    z = np.zeros((g.max()+1, *x.shape[1:]), dtype=x.dtype)
    np.maximum.at(z, g, x)
    return z


def aggregate(w, response, g, action):
    check(np.allclose(w.sum(1), 1.) and w.shape == response.shape and
          (w >= 0).all() and np.isfinite(response).all(), 'scores')
    local = np.einsum('ij,ij->i', w, response)
    count = np.bincount(g)
    mean = np.zeros((len(count), w.shape[1]))
    np.add.at(mean, g, w)
    mean /= count[:, None]
    shared = np.einsum('ij,ij->i', mean[g], response)
    joint = np.einsum('ij,ij->i', mean, maximum(response, g))
    scores = dict(point=local, group=maximum(local, g)[g],
                  action=maximum(local, action)[action], shared=maximum(shared, g)[g],
                  joint=joint[g])
    masks = {k: v < .5 for k, v in scores.items()}
    check((masks['group'] <= masks['point']).all() and
          (masks['action'] <= masks['group']).all() and
          (masks['joint'] <= masks['shared']).all(), 'set inclusion')
    return masks, scores


def shuffled(g, action, local, read, reference):
    rng = np.random.default_rng(6201)
    sizes = np.bincount(g)
    multiplicity = np.bincount(action)
    groups = np.bincount(maximum(action, g))
    eligible = (groups > 1) & (groups < multiplicity)
    changed, trials = [], []
    base_mask = maximum(local, g)[g] < .5
    check((np.diff(action) >= 0).all(), 'order')
    for _ in range(199):
        pos = np.lexsort((rng.random(len(g)), action))
        perm = g[pos]
        check(np.array_equal(action[pos], action) and np.array_equal(sizes, np.bincount(perm)),
              'permutation')
        erase = maximum(local, perm)[perm] < .5
        changed.append(maximum(erase != base_mask, action))
        trials.append(read(erase)[1])
    altered = np.stack(changed)
    check((altered.any(0) <= eligible).all(), 'permutable')
    return dict(trials=np.stack(trials), eligible=eligible, altered=altered,
                flips=(np.stack(trials) != reference))


def evidence(data, ch, m60, m61):
    ids, public = hc.ae.ct.al.c.ir.public_inputs(data)
    x = {k: v[ids] for k, v in public.items()}
    view = hc.ae.ct.al.c.ray.estimate(dict(x, valid=x['z'] > 0))
    pairs, back = ch['pairs'], ch['back']
    check(all(np.array_equal(v['ids'], ids) and np.array_equal(v['pairs'], pairs)
              for v in (m60, m61)) and np.array_equal(view.action, ch['action'])
          and np.array_equal(m60['table'], m61['table'])
          and np.array_equal(m60['lookup'], m61['lookup']), 'alignment')
    group, action, names = cluster(pairs, view.point)
    idx = m61['lookup'][back]
    table = m61['table'][idx]
    check(np.array_equal(table[:, [0, 2]], pairs[:, [0, 2]]), 'addresses')
    margin = m61['margin'][idx, :, pairs[:, 1]]
    hit = ch['segments'].any(1).T
    check(np.array_equal(hit, margin > 0), 'reach')
    relation = expit(margin/m61['scales'][table[:, 1], None])
    return dict(ids=ids, pairs=pairs, group=group, action=action, names=names,
                margin=margin, index=idx, binary=hit.astype(float), continuous=relation)


def simulate(data, old, ch, m60, m61, ctx):
    z = evidence(data, ch, m60, m61)
    z['base'] = ch['base']
    read, source = es.sparse_reader(ch, old, ctx)
    z['source'] = source
    for name in ARMS:
        if name == 'rank_echo':
            w = softmax(m60[name+'_scores'], axis=1)
        else:
            w = m61[('full' if name == 'binary' else name)+'_w']
        r = z['binary' if name in ('binary', 'rank_echo') else 'continuous']
        masks, scores = aggregate(w[z['index']], r, z['group'], z['action'])
        for mode, erase in masks.items():
            key = name+'_'+mode
            z[key+'_value'] = scores[mode]
            z[key+'_drop'] = erase
            z[key+'_risk'], z[key] = read(erase)
            check((z[key] <= z['base']).all(), 'new warning')
            if mode == 'point' and name != 'binary':
                ref = m60 if name == 'rank_echo' else m61
                for suffix in ('_drop', '_risk', ''):
                    check(np.array_equal(z[key+suffix], ref[name+suffix]), 'replay '+key+suffix)
        for low, high in [('point', 'group'), ('group', 'action'), ('shared', 'joint')]:
            check((z[name+'_'+low] <= z[name+'_'+high]).all(), 'nested warnings')
        if name in ('full', 'rank_echo'):
            for k, v in shuffled(z['group'], z['action'], scores['point'], read,
                                 z[name+'_group']).items():
                z[name+'_'+k] = v
    return z


def score(z, owner, truth):
    result = pp.score_panel(z, owner)
    y, t, linked = owner['y'], owner['contact'], owner['linked']
    h, a, p = z['pairs'].T
    g = z['group']
    f3 = h < 39
    proven = np.zeros(len(h), bool)
    proven[f3] = truth[h[f3], a[f3], p[f3]] == 0
    before = maximum(proven, z['action'])
    count = lambda mask: hc.sc.counts(mask, y, t)
    for key, row in result.items():
        arm = key.rsplit('_', 1)[0]
        local = z[arm+'_point_drop']
        blocked = z[key+'_drop']
        allowed = ~local & ~blocked
        live = np.zeros_like(y)
        live[h[allowed], a[allowed]] = True
        changed = z[key] & ~z[arm+'_point']
        raised = ~z[key] & z[arm+'_point']
        empty = ~maximum(~local, g)[g]
        present = np.zeros_like(y)
        present[h, a] = True
        row.update(vs_point_restore=count(changed), vs_point_lost=count(raised),
                   empty_group=int(np.unique(g[empty & ~blocked]).size),
                   rejected_live=int(np.unique(g[~local & blocked]).size),
                   no_live=count(z[key] & present & ~live),
                   no_live_restore=count(changed & ~live),
                   unrelated_removed=count(~linked[:, None] & z['base'] & ~z[key]),
                   proven_pairs=int((proven & allowed).sum()),
                   proven_actions=int(maximum(proven & allowed, z['action']).sum()))
    shuffle = {}
    for name in ('full', 'rank_echo'):
        trials = z[name+'_trials']
        dif = z[name+'_flips']
        shuffle[name] = dict(eligible=int(z[name+'_eligible'].sum()),
                             altered=int(z[name+'_altered'].any(0).sum()),
                             changed=int(dif.any(0).sum()),
                             flips=np.column_stack([z['ids'][np.where(dif.any(0))[0]],
                                                    np.where(dif.any(0))[1],
                                                    dif.sum(0)[dif.any(0)]]).tolist(),
                             trials=[count(z['base'] & ~alarm) for alarm in trials])
    at = np.flatnonzero(z['ids'] == 114)[0]
    sel = (h == at) & (a == 25)
    example = []
    for i in np.unique(g[sel]):
        sub = sel & (g == i)
        example.append([int(i), int(sub.sum()), *(int((sub & ~z['full_'+m+'_drop']).sum())
                        for m in ('point', 'group', 'shared', 'joint'))])
    return dict(panel=result, shuffle=shuffle, example=example,
                support=dict(pairs=len(h), actions=len(z['names']), groups=int(g.max()+1),
                             proven_pairs=int(proven.sum()), proven_actions=int(before.sum())))


def main(out, data, address, transfer, density, owner, site, challenge, m60, m61):
    with (load(out, address, hc.ADDRESS) as old, load(out, transfer, hc.ae.ct.PINS['fit']) as ref,
          pp.artifact(out, challenge, pp.CHALLENGE, 'predictions.npz') as ch,
          pp.artifact(out, m60, mg.M60, 'predictions.npz') as hard,
          pp.artifact(out, m61, M61, 'predictions.npz') as soft):
        z = simulate(data, old, ch, hard, soft, hc.ae.ct.sc.sw.context(out, ref, density, old))
    files = {'predictions.npz': save(out, 'predictions.npz', **z)}
    with (load(out, owner, OWNER) as o, pp.artifact(out, site, pp.SITE, 'sites.npz') as loc):
        truth = hc.sc.gf.sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])
        report = score(z, o, truth)
    seal(out, files=files, script=digest(Path(__file__)), address=hc.ADDRESS, owner=OWNER,
         transfer=hc.ae.ct.PINS['fit'], density=hc.ae.ct.al.transfer.PINS['density'],
         site=pp.SITE, challenge=pp.CHALLENGE, m60=mg.M60, m61=M61, **report,
         scope='Development. Drop refers to contribution, not a physical clearance. No live '
         'means no surviving mutable location. Example group, size, live, group, shared, joint.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
