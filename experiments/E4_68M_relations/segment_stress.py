"""M20b. OUT FIT DATA DENSITY SEGMENT PRIOR. Fixed development stress test."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import segment_history as sh, support_score as sc
from .curve_fit import pinned

SEGMENT = 'fe018fbedc0772ca394e192c99e222b2ae70c7a9ee3955ac9c1e3f454742c4d8'
ORDERS = list(permutations((45, 39, 30)))
N = 199
SEED = 6820


def randomize(rng, flags, parts, score):
    changed = np.broadcast_to(flags, (N, *flags.shape)).copy()
    used = parts.any(1)
    for t, eligible in enumerate(used):
        ids = np.flatnonzero(eligible)
        order = ids[np.argsort(score[ids], kind='stable')]
        for group in np.array_split(order, 2):
            if len(group) < 2:
                continue
            indices = np.argsort(rng.random((N, len(group))), axis=1, kind='stable')
            changed[:, t, group] = flags[t, group][indices]
            check((changed[:, t, group].sum(-1) == flags[t, group].sum()).all(), 'quota')
    return changed


def variants(past, depth, k, parts, score, rng):
    ends = sh.tests(past, depth, k, parts, score)['ends']
    middle = (past[1:]+past[:-1])*.5
    bad = np.stack([np.stack([sh.visibility(x, k, depth[frame]) for x, frame in
                               zip(middle, order, strict=True)]) for order in ORDERS])
    joint = bad | ends[None]
    return np.concatenate([joint, bad, randomize(rng, joint[0], parts, score)], axis=0)


def read(prior, hit, pieces, flags):
    # Each row corresponds to the same candidate under many evidence removals.
    survive = (pieces[None] & ~flags).any(1) | (hit & ~pieces.any(0))
    return (prior[None]*survive).max(-1)


def replay(z, sensor, meta, density, old):
    ids = old['ids']
    y, x = np.divmod(np.arange(1560), 52)
    uv = np.stack([12*x+6, 12*y+6, np.ones_like(x)], -1)
    depth, k, action = (sensor[key][ids].astype(float) for key in ('z', 'k', 'action'))
    xyz = (uv @ np.linalg.inv(k).transpose(0, 2, 1))*depth[:, -1].reshape(len(k), -1, 1)
    fixed = z['fixed_prob'][ids]
    face = z['hy__hit'][ids].any(-1)
    contest = old['hy_contest']
    rng = np.random.Generator(np.random.PCG64(SEED))
    probs = []
    for seed in sh.sf.transfer.st.SEEDS:
        tag = f'hy_{seed}'
        w, b = sh.read_law(density, meta, tag, z['fold'])
        prob = z[tag+'_prob'][ids]
        values = np.broadcast_to(prob, (N+12, *prob.shape)).copy()
        hit = z[tag+'_hit'][ids]
        delta = z[tag+'_delta'][ids].astype(float)
        source = z[f'source_{seed}'][ids]
        for h in np.flatnonzero(contest.any(1)):
            ix = np.flatnonzero(hit[h].any(0))
            if not len(ix):
                continue
            sites = xyz[h, ix]
            past = np.concatenate([sites[None], sites[None]+delta[h, ::-1][:, ix]])
            raw = hit[h][:, ix]
            parts = sh.support(sites, past, action[h], raw)
            score = source[h, ix]
            flags = variants(past, depth[h], k[h], parts, score, rng)
            for a in np.flatnonzero(contest[h]):
                peak = read(score, raw[a], parts[:, a], flags)
                changed = peak != (score*raw[a]).max()
                values[changed, h, a] = expit(peak[changed].astype(float)*w[ids[h]]+b[ids[h]])
        probs.append(values)
    p = (fixed[None, None]+(1.-fixed[None, None])*np.stack(probs).astype(float)).mean(0)
    alert = (p >= .5) | face[None]
    check(np.array_equal(alert[0], old['hy_joint']) and np.array_equal(alert[6], old['hy_mid'])
          and (alert <= old['hy_original'][None]).all(), 'M20 replay')
    return ids, alert


def metrics(y, contact, group, use, alarm):
    rows = np.flatnonzero(use)
    mixed, all_ok = [], []
    for g in np.unique(group[use]):
        ix = rows[group[rows] == g]
        if len(ix) != (group == g).sum():
            continue
        mixed.append(y[ix].any(0) & ~y[ix].all(0))
        all_ok.append((alarm[:, ix] == y[ix]).all(1))
    z = alarm[:, use]
    n = np.stack(all_ok, 1) if all_ok else np.empty((len(alarm), 0, 34), bool)
    mixed = np.asarray(mixed, bool).reshape(-1, 34)
    result = np.stack([(~z & y[use]).sum((1, 2)), (z & ~(y[use] | contact[use])).sum((1, 2)),
                       (z & contact[use]).sum((1, 2)), (~z[..., 0] & y[use, 0]).sum(1),
                       (n & mixed[None]).sum((1, 2))], -1)
    return result


def summary(rows):
    # Improvement signs: positive denotes better on each metric.
    change = (rows[0]-rows[1:])*[1, 1, 1, 1, -1]
    ref = change[0]
    random = change[12:]
    check(len(random) == N, 'shuffle count')
    return dict(old=rows[0].tolist(), joint=rows[1:7].tolist(), middle=rows[7:13].tolist(),
                random_min=random.min(0).tolist(), random_max=random.max(0).tolist(),
                random_median=np.median(random, 0).tolist(),
                random_p95=np.quantile(random, .95, axis=0, method='higher').tolist(),
                random_ge=(random >= ref).sum(0).tolist(),
                random_no_loss=int((random[:, 0] == 0).sum()),
                random_dominates_or_ties=int((random >= ref).all(1).sum()))


def main(out, model, data, density, segment, prior):
    deps = {k: pinned(out, p) for k, p in [('model', model), ('density', density),
                                           ('segment', segment), ('prior', prior)]}
    check(deps == dict(model=sh.sf.FROZEN, density=sh.sf.transfer.PINS['density'],
                       segment=SEGMENT, prior=sc.PRIOR), 'pins')
    for d in (model, segment, prior):
        check(digest(d/'cases.npz') == json.loads((d/'done.json').read_bytes())
              ['files']['cases.npz'], 'cases')
    check(digest(data/'done.json') == sh.sf.wide.DATA and digest(data/'public.npz')
          == json.loads((data/'done.json').read_bytes())['public'], 'observations')
    with np.load(model/'cases.npz') as z, np.load(data/'public.npz') as x, \
            np.load(segment/'cases.npz') as old:
        ids, trials = replay(z, x, json.loads((density/'done.json').read_bytes()), density, old)
        stack = np.concatenate([old['hy_original'][None].astype(bool), trials], axis=0)
    status = json.loads((model/'done.json').read_bytes())['states']
    with np.load(prior/'cases.npz') as p:
        y, contact, group, family, linked = (p[k][ids] for k in
                                             ('y', 'contact', 'group', 'family', 'linked'))
        check(np.array_equal(stack[0], p['hy_pair'][ids]), 'reference')
    masks = dict(all=np.ones(len(ids), bool), remote=~linked, core=ids < 39,
                 related=linked & (ids >= 39))
    masks.update({'remote_F'+str(f): ~linked & (family == f) for f in (2, 5, 6)})
    state = np.array([status[str(i)]['hy'] for i in ids])
    masks.update({'remote_'+k: ~linked & (state == k) for k in np.unique(state)})
    results = {}
    for name, mask in masks.items():
        rows = metrics(y, contact, group, mask, stack)
        removed = np.argwhere(mask[:, None] & y & stack[0] & ~stack[1])
        results[name] = dict(**summary(rows), histories=int(mask.sum()),
                             counts=[int(t[mask].sum()) for t in (y, ~(y | contact), contact)],
                             lost=[[int(ids[i]), int(a)] for i, a in removed])
    files = {'cases.npz': sh.signature_targets.save(out, 'cases.npz', ids=ids, flags=stack)}
    seal(out, **deps, data=sh.sf.wide.DATA, files=files, seed=SEED, draws=N, orders=ORDERS,
         script=digest(Path(__file__)), results=results, columns=['miss', 'false_free',
         'false_contact', 'original_miss', 'mixed_exact'], scope='Development stress test. '
         'Random rows describe improvement vs old. Tail counts descriptive only. '
         'Mixed exact within state uses only events wholly in that state.')
    print('verified', results['remote'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
