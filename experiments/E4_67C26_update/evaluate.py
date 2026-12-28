"""C26-S. Sealed, prefix-only first-miss policies on C5. No additional fitting."""
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logsumexp
import torch

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import segments as s

c, d = s.chosen, s.chosen.d
ev = c.c24.ev
PRIOR = s.score.OLD['c25chosen1']
ARMS = ('whole_none', 'prefix_none', 'prefix_blind', 'prefix_drop')


def assemble(x, key, flags):
    """flags[n,m,a] applies only to prefix m of the paid depth block a.
    Column zero is never conditioned on any observation. No scoring across replies.
    """
    mask = np.pad(flags, ((0, 0), (0, 0), (1, 0)))
    z = [np.where(selector, x[key+'_1_'+field], x[key+'_0_'+field])
         for selector, field in ((mask[..., None], 'source'), (mask, 'global'))]
    source, residual = z
    logit = np.logaddexp(residual, logsumexp(source, axis=-1)-math.log(9))
    if key.startswith('prefix'):
        logit = np.logaddexp.accumulate(logit, axis=1)
        source = np.logaddexp.accumulate(source, axis=1)
    return logit, source


def decode(x, key, flags):
    risk, site = assemble(x, key, flags.reshape(-1, 3, 9))
    return dict(risk=expit(risk[..., 0]).reshape(c.SHAPE),
                chance=site[..., 0, :].reshape(*c.SHAPE, 9),
                after=expit(risk[..., 1:]).reshape(*c.SHAPE, 9),
                conditional=site[..., 1:, :].reshape(*c.SHAPE, 9, 9))


@torch.no_grad()
def reload_all(folder, meta, cache, previous, pred, flags):
    """Check selected-branch composition against the twelve restored checkpoints."""
    require(digest(folder/'fits.json') == meta['fits'], 'training trace')
    traces = json.loads((folder/'fits.json').read_bytes())
    x, _ = s.fit.observations(cache, s.CACHE)
    for k in range(6):
        backbone = s.depend.model(previous, s.PIN, s.fit.restore, 'early'+str(k))
        rows = np.flatnonzero(c.old.FOLD == k)
        idx = np.flatnonzero(np.repeat(c.old.FOLD == k, 2))
        bank = s.embed(backbone, s.fit.train.batch(x, rows, 'cpu'))
        for tag in ('whole', 'prefix'):
            name = tag+str(k)
            path = folder/(name+'.pt')
            require(digest(path) == traces[name]['weights'], 'weight version')
            model = s.restore(path)
            risk, site, *_ = model(bank, torch.from_numpy(flags.reshape(-1, 3, 9)[idx]))
            check = pred[tag+'_none']
            for f, actual in [('risk', expit(risk[..., 0].numpy())),
                              ('chance', site[..., 0, :].numpy()),
                              ('after', expit(risk[..., 1:].numpy())),
                              ('conditional', site[..., 1:, :].numpy())]:
                target = check[f][rows].reshape(actual.shape)
                np.testing.assert_allclose(target, actual, atol=1.e-10, rtol=1.e-9)


def formula(p, q):
    den = 1-p*q
    require((den > 0).all(), 'undefined miss')
    return p*(1-q)/den


def second_site(row):
    legal = ~np.eye(9, dtype=bool)
    static = np.where(legal, row['chance'][..., None, :], -np.inf).argmax(-1)
    update = np.where(legal, row['conditional'], -np.inf).argmax(-1)
    return static, update


def dispatch(base, counts, models, controls):
    """Freeze every schedule before reading truth. Replies only affect that request."""
    plans, receipts = {}, {}
    for name, row in list(models.items()) + [(k, {'chance': v}) for k, v in controls.items()]:
        for mid in (False, True):
            label = name+('_center' if mid else '')
            plan, keep = c.schedule(row['chance'], row.get('conditional'), center=mid)
            receipts[label] = c.replay(base, plan, keep, lambda i, a, pos, j: counts[i,a,j,pos])
            plans[label] = plan
    return plans, receipts


def budget(value, valid, number=204):
    idx = np.flatnonzero(valid)
    require(len(idx) >= number > 0 and np.isfinite(value[valid]).all(), 'priority')
    order = idx[np.argsort(-value.ravel()[idx], kind='stable')]
    use = np.zeros_like(valid)
    use.ravel()[order[:number]] = True
    return use


def gate(models, center):
    result = dict(all=center.copy())
    for name, row in models.items():
        post = row['after'][..., 4]
        result[name+'_half'] = center & (post >= .5)
        result[name+'_204'] = budget(post, center)
        if name in ('prefix_none', 'early'):
            result[name+'_before204'] = budget(row['risk'], center)
    result['length204'] = budget(np.broadcast_to(np.arange(3.), center.shape), center)
    return result


def outcome(truth, base, final, first, second):
    return dict(d.counts(truth, base, final), first=int(first), second=int(second),
                tiles=int(first+second))


def change(row, mask, y):
    before = row['risk'][mask]
    after = row['after'][..., 4][mask]
    hit = y[mask]
    return dict(n=len(hit), danger=int(hit.sum()), up=int((after > before).sum()),
                down=int((after < before).sum()), initial_alert=int((before >= .5).sum()),
                after_alert=int((after >= .5).sum()),
                raised=int(((after >= .5) & (before < .5)).sum()),
                withdrawn=int(((after < .5) & (before >= .5)).sum()),
                brier_before=float(np.mean((before-hit)**2)) if len(hit) else None,
                brier_after=float(np.mean((after-hit)**2)) if len(hit) else None)


def analyze(models, receipts, plans, gates, truth, physical, base, old):
    counts, ids, flags = [physical[k] for k in ('counts','ids','refuted')]
    proof = counts > 0
    danger = truth == 'PENETRATION'
    allow = base == 'PASS'
    center = allow & ~proof[..., 4]
    valid = center & danger
    require(np.array_equal(proof.any(-1), danger) and
            (allow.sum(), center.sum(), valid.sum()) == (640,616,4), 'C5 alignment')
    debut = danger & ~np.pad(danger[..., :-1], ((0,0),(0,0),(1,0)))
    result = dict(V3=d.counts(truth, base, base), first=debut.sum((0,1)).tolist(),
                  never=int((~danger.any(-1)).sum()), refuted=int(flags.sum()),
                  old_on_miss=int((old & ~proof).sum()),
                  discordance=int(((old & ~proof) ^ flags).sum()), models={}, replay={},
                  priorities={}, cases={}, provenance='C5 development. No new world transitions.')
    for name, r in receipts.items():
        fresh = r['points'][0]
        n, m = int((fresh >= 0).sum()), int((fresh == 0).sum())
        result['replay'][name] = outcome(truth, base, r['verdict'][1], n, m)
    for name, row in models.items():
        pre, post = row['risk'], row['after']
        before, after = second_site(row)
        moves = (before != after)[..., 4]
        first = (plans[name][0] if name in plans else row['chance'].argmax(-1))
        found = np.take_along_axis(proof, first[..., None], -1)[..., 0]
        by_family = [ev.quality(pre[c.old.FOLD == k], truth[c.old.FOLD == k]) for k in range(6)]
        record = dict(quality=ev.quality(pre, truth), pairs=ev.pairs(pre, danger),
                      lengths=[ev.quality(pre[..., j], truth[..., j]) for j in range(3)],
                      families=by_family, first_hit=int(found.sum()),
                      located_unalerted=int((found & (pre < .5)).sum()),
                      center_changes=int((moves & center).sum()), useful_changes=int((moves & valid).sum()),
                      center={}, all_misses=c.off_policy(row, proof, truth, base)['unsafe_pass'])
        for tag, mask in (('danger', valid), ('normal', center & ~danger),
                          ('refuted_danger', valid & flags[..., 4]),
                          ('refuted_normal', center & flags[..., 4] & ~danger)):
            record['center'][tag] = change(row, mask, danger)
        result['models'][name] = record
    for rule, gate_mask in gates.items():
        require(not np.any(gate_mask & ~center), 'unlicensed lookup')
        r = dict(calls=int(gate_mask.sum()), danger=int((gate_mask & danger).sum()), by_site={})
        for name, row in receipts.items():
            if name.endswith('_center'):
                decision = np.where(gate_mask, row['verdict'][1], row['verdict'][0])
                r['by_site'][name] = outcome(truth, base, decision, allow.sum(), gate_mask.sum())
        result['priorities'][rule] = r
    for i in (28, 34, 49, 55):
        for a,j in np.ndindex(2,3):
            idx = i,a,j
            item = dict(history=i, side=a, metres=[.4,.6,.8][j], V3=str(base[idx]),
                        truth=str(truth[idx]), tile=int(ids[i,a,4]), bought=bool(allow[idx]),
                        readers={})
            if allow[idx]:
                item.update(points=int(counts[idx][4]), refuted=bool(flags[idx][4]))
            for name in ('C24_H','early','whole_none','prefix_none','prefix_formula','prefix_blind'):
                row = models[name]
                info = dict(p=float(row['risk'][idx]), first=int(ids[i,a,row['chance'][idx].argmax()]))
                if center[idx]:
                    second = np.argmax(np.where(np.arange(9) != 4, row['conditional'][idx][4], -np.inf))
                    info.update(post=float(row['after'][idx][4]), second=int(ids[i,a,second]),
                                points=int(counts[idx][second]), verdict='REJECT' if counts[idx][second] else 'PASS')
                item['readers'][name] = info
            result['cases'][f'{i}_{a}_{j}'] = item
    return result

def main(out, folder, pin, cache, earlier, previous, labels):
    torch.set_num_threads(2)
    track = c.old.check(folder, pin)
    require(track['weights'] == s.PIN and track['cache'] == s.CACHE, 'trained inputs')
    panel = c.old.check(cache, s.CACHE)['panel']
    keys = ('base','old','low','ids','RGB')
    a = dict(zip(keys, s.fit.cf.b.select(cache/'panel.npz', panel, keys), strict=True))
    physical = c.old._npz(folder/'physical.npz', track['physical'], ('ids','counts','refuted'))
    require(np.array_equal(a['ids'], physical['ids']), 'address match')
    fields = [f'{arm}_{v}_{field}' for arm in ARMS for v in (0,1)
              for field in ('source','global','risk','site')]
    x = c.old._npz(folder/'predictions.npz', track['predictions'], fields)
    flags = physical['refuted']
    models = {tag: decode(x, tag, flags) for tag in ARMS}
    reload_all(folder, track, cache, earlier, models, flags)
    early = c.predictions(earlier, s.PIN, cache=s.CACHE)['early']
    ref = c.predictions(previous, c.C24)['C24_H']
    # C24 has no post-risk head. Any C24 post-risk in this evaluation uses C25's formula.
    models['C24_H'] = dict(ref, after=formula(ref['risk'][..., None], ref['chance']))
    models['early'] = early
    prefix = models['prefix_none']
    models['prefix_formula'] = dict(prefix, after=formula(prefix['risk'][..., None], early['chance']))
    snapshot = d.seal(out/'scores.npz', {k+'__'+f: v for k,row in models.items() for f,v in row.items()})
    plans, receipts = dispatch(a['base'], physical['counts'], models, c.simple(a))
    controls = gate(models, receipts['early_center']['points'][0] == 0)
    decisions = {key+'__'+field: val for key,r in receipts.items() for field,val in r.items()}
    rec = d.seal(out/'actions.npz', plans | decisions | {'use__'+k:v for k,v in controls.items()})
    sealed = c.old.check(labels, PRIOR)
    require(sealed['inputs']['cache'] == s.CACHE, 'truth panel')
    y = c.old._npz(labels/'private.npz', sealed['private'], ('truth','event','base','ids'))
    require(all(np.array_equal(a[k], y[k]) for k in ('base','ids')), 'truth alignment')
    report = analyze(models, receipts, plans, controls, y['truth'], physical, a['base'],
                     a['old'].swapaxes(-1,-2) > 0)
    dump(out/'done.json', dict(script=digest(__file__), trained=pin, cache=s.CACHE,
         C24=c.C24, C25=s.PIN, truth=PRIOR, scores=snapshot, actions=rec,
         summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *map(Path, sys.argv[4:]))
