"""C23-A. Learn the risk of temporal sets before paying for four physical queries."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C22_segment import learn as a, split as s, learn_score as ev
from experiments.E4_67C11_value.intake import digest, dump

b, e = s.b, s.e
TOL = ev.prev.c9.TOL


def pick(scores, phi):
    """Keep two direct leads. Seek marginal actor support in interval x time cells."""
    lead = a.select(scores, True)[..., :2]
    merit = scores[..., 0]+scores[..., 1]
    # Ranks ensure nonnegative weights even for signed ridge responses.
    rank = np.argsort(np.argsort(-merit, axis=2, kind='stable'), axis=2, kind='stable')
    q = phi.reshape(*merit.shape, 3, 4).max(-2)
    benefit = (1.-rank[..., None]/144.)*q
    cover = np.zeros((*merit.shape[:2], 12, 4))
    used = np.zeros_like(merit, bool)
    result = []
    for i in range(4):
        if i < 2:
            pos = lead[..., i:i+1]
        else:
            gain = np.maximum(0., benefit-cover.repeat(12, 2)).sum(-1)
            pos = np.where(used, -np.inf, gain).argmax(-1, keepdims=True)
        slot = pos[..., None]//12
        value = np.take_along_axis(benefit, pos[..., None], 2)
        value = np.maximum(value, np.take_along_axis(cover, slot, 2))
        np.put_along_axis(cover, slot, value, 2)
        np.put_along_axis(used, pos, True, 2)
        result.append(pos)
    return np.concatenate(result, -1)


def blocks(motion, phi, scores, mode, idx=None):
    """One query has 144 places, 12 history slots, four arrival intervals."""
    shape = scores.shape[:2]
    require(scores.shape == (*shape, 144, 4) and phi.shape == (*shape, 144, 12), 'set axes')
    paths = phi.reshape(*shape, 144, 3, 4)
    near = paths.max(-2)
    d, p, c, u = np.moveaxis(scores, -1, 0)
    # Scores are real-valued regression responses, never physical truth or posteriors.
    evidence = np.stack([d, d+p, c, u], -1)
    if idx is not None:
        keep = np.zeros_like(d, bool)
        np.put_along_axis(keep, idx, True, 2)
        near = near*keep[..., None]
    support = near[..., None]*evidence[..., None, :]
    slots = support.reshape(*shape, 12, 12, 4, 4).max(3)
    avg = slots.mean(2)
    base = [motion, near.max(2), avg.reshape(*shape, -1)]
    if mode == 'mean':
        return base
    ordered = np.sort(slots, axis=2)
    top, second = ordered[:, :, -1], ordered[:, :, -2]
    drift = slots[:, :, 6:].mean(2)-slots[:, :, :6].mean(2)
    conflict = np.stack([top[..., 0]*second[..., 0], top[..., 1]*top[..., 2],
                         top[..., 0]*top[..., 3], top[..., 1]*drift[..., 2]], -1)
    return base+[v.reshape(*shape, -1) for v in (top, second, drift, conflict)]


def fixed(motion, phi, meta, scores, idx):
    """Replay C22-A with nominations and role slots frozen even under perturbation."""
    def pool(v):
        return np.concatenate([v[:, :, :2].mean(2), v[:, :, 2:].mean(2)], -1)

    z = np.take_along_axis(scores, idx[..., None], 2)
    r = np.take_along_axis(phi, idx[..., None], 2)
    m = np.take_along_axis(meta[:, None], idx[..., None], 2)
    return [motion, pool(z), pool(r), pool(m), pool(r*z[..., :1])]


def blind(out, prior, field, margin):
    tr, cls, groups, actions, old, weights, _ = s.inputs(prior, field, margin)
    y = np.minimum(cls, 1)
    pins = s.check(prior, s.A1)
    sources = s.read(prior, 'training', pins['training'], ('oof__H', 'oof__geo'))
    records = s.check(field, b.tokens.FIELD)['records']
    phis, metas = [], []
    for key in b.KEYS:
        row = s.read(field, key, records[key], e.FIELDS)
        phi, _, info = e.geometry(row, row['actions'])
        phis.append(phi)
        metas.append(info)
    phi, dev = np.stack(phis[:b.N]), np.stack(phis[b.N:])
    info = np.stack(metas[b.N:])
    train_move, move = s.movement(actions), s.movement(old['actions'])
    h = old['scores__H']
    x = dict(actions=old['actions'], ids=old['ids'], idx__direct=old['idx__direct'],
             risk__A=old['risk__H'], idx__A=old['idx__H'], risk__Aroll=old['risk__roll'],
             risk__Awrong=old['risk__misplaced'], risk__motion=old['risk__action'])
    require(np.array_equal(e.readout(fixed(move, dev, info, h, x['idx__A']), weights['H']),
                           x['risk__A']), 'frozen C22 risk')
    audit, hashes, params = {}, {}, dict(A=weights['H'])
    train = dict(y=y, fold=tr['fold'], groups=groups)
    for name in ('H', 'geo'):
        oof = a.project(phi, sources['oof__'+name])
        for mode in (('H', 'mean', 'four') if name == 'H' else ('geo',)):
            print('training', mode, flush=True)
            subset = a.select(oof, False) if mode == 'four' else None
            features = blocks(train_move, phi, oof, mode, subset)
            model, audit[mode] = b.fit_risk(features, y, groups, actions)
            train['x__'+mode] = np.concatenate(features, -1)
            hashes[mode] = b.save(out, mode, model)
            params[mode] = b._npz(out/(mode+'.npz'), hashes[mode], model.keys())
            for key in (('H', 'roll') if mode == 'H' else (mode,)):
                scores = old['scores__roll' if key == 'roll' else 'scores__'+name]
                def read(m, p, v):
                    idx = a.select(v, False) if key == 'four' else pick(v, p)
                    use = idx if key == 'four' else None
                    return idx, e.readout(blocks(m, p, v, mode, use), params[mode])
                idx, risk = read(move, dev, scores)
                rev, logits = read(move[:, ::-1], dev[:, ::-1], scores[:, ::-1])
                require(np.array_equal(rev[:, ::-1], idx) and np.array_equal(logits[:, ::-1], risk)
                        and (np.diff(np.sort(idx, -1), axis=-1) > 0).all(), 'candidate consistency')
                x['risk__'+key], x['idx__'+key] = risk, idx
    stamps = dict(training=b.save(out, 'training', train), weights=hashes,
                  predictions=b.save(out, 'predictions', x))
    return stamps, audit, x.keys(), (move, dev, info, h, old['scores__roll'], params)

def cross(raw, x):
    """Separate retrieval changes from reading changes at identical addresses."""
    risk = {k[6:]: v for k, v in x.items() if k.startswith('risk__')}
    risk.update({k: raw['prior__risk__'+v] for k, v in [('G', 'G'), ('C17', 'H')]})
    table = {}
    for panel in ('within', 'across'):
        d, f = raw['row__'+panel].T
        present = raw['proof'].any(-1).ravel()[d]
        scene = raw['scene'][d//34]
        head = dict(n=len(d), possible=int(present.sum()), actions=len(np.unique(d[present])))
        ctrl = raw['hit__A'].ravel()[d]
        ref = x['risk__A'].ravel()
        correct = ctrl & (ref[d]-ref[f] > TOL)
        for key, values in risk.items():
            t = values.ravel()
            order = t[d]-t[f] > TOL
            joint = ctrl & order
            by = np.bincount(scene, weights=joint.astype(int)-correct, minlength=22).astype(int)
            macro = [float(joint[scene == k].mean()) for k in np.unique(scene)]
            head[key] = dict(ordered=int(order.sum()), possible_order=int((order & present).sum()),
                             fixed=int(joint.sum()), macro=float(np.mean(macro)),
                             fixed_alarm_pair=int((ctrl & (t[d] >= 0) & (t[f] < 0)).sum()),
                             wins=int((joint & ~correct).sum()), losses=int((~joint & correct).sum()),
                             scene_delta=by.tolist(), other={tag: int((order & raw['hit__'+tag].ravel()[d]).sum())
                                                           for tag in ('H', 'geo', 'C17')})
        table[panel] = head
    w = table['within']
    require((w['possible'], w['actions'], w['A']['fixed'], w['C17']['other']['C17'])
            == (369, 89, 177, 184), 'paired reference replay')
    return table


def perturb(raw, x, state):
    """Post-seal diagnostic only. Roll the H components of the same addresses for both actions."""
    motion, phi, info, h, alt, params = state
    rows = raw['row__within']
    ix = rows//34
    require((ix[:, 0] == ix[:, 1]).all(), 'not one history')
    mv, p, z, r, idx = (v[ix, rows % 34] for v in (motion, phi, h, alt, x['idx__A']))
    meta = info[ix[:, 0]]
    # Paired actions retain their own baseline order. An unselected source has zero effect
    # on the bottleneck head. Full-set readout has access to every cheap source response.
    addresses = idx[:, 0]
    proof = raw['proof'].reshape(-1, 144)[rows[:, 0]]
    verified = np.take_along_axis(proof, addresses, -1)
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)
    report, trace = {}, dict(verified=verified, addresses=addresses, bits=bits)
    for mode in ('A', 'four', 'H'):
        scores = []
        for mask in bits:
            q = z.copy()
            pos = addresses[:, None, mask, None]
            np.put_along_axis(q, pos, np.take_along_axis(r, pos, 2), 2)
            f = (fixed(mv, p, meta, q, idx) if mode == 'A' else
                 blocks(mv, p, q, mode, idx if mode == 'four' else None))
            scores.append(e.readout(f, params[mode]))
        y = np.stack(scores, 1)
        trace[mode] = y
        require(np.array_equal(y[:, 0], x['risk__'+mode].ravel()[rows]), 'unperturbed replay')
        v = (verified*(1 << np.arange(4))).sum(1)
        base = y[:, 0]
        matched = np.zeros(len(v), int)
        for i in np.flatnonzero(verified.sum(1) == 1):
            k = int(verified[i].argmax())
            matched[i] = 1 << (k ^ 1)
        def impact(code, eligible):
            other = y[np.arange(len(y)), code]
            delta = base-other
            u, w = (t[:, 0]-t[:, 1] for t in (base, other))
            dm = u-w
            out = {}
            for name, ok in [('all', eligible), ('one', eligible & (verified.sum(1) == 1))]:
                if not ok.any():
                    out[name] = dict(n=0)
                    continue
                di = rows[ok, 0]
                avg = [float(dm[ok][di == d].mean()) for d in np.unique(di)]
                out[name] = dict(n=int(ok.sum()), actions=len(avg), mean_action=float(np.mean(avg)),
                                 helps=int((dm[ok] > TOL).sum()), hurts=int((dm[ok] < -TOL).sum()),
                                 restores=int(((u[ok] > TOL) & (w[ok] <= TOL)).sum()),
                                 breaks=int(((u[ok] <= TOL) & (w[ok] > TOL)).sum()),
                                 danger=float(delta[ok, 0].mean()), free=float(delta[ok, 1].mean()),
                                 margin=float(dm[ok].mean()), abs_margin=float(abs(dm[ok]).mean()))
            return out
        report[mode] = dict(proof=impact(v, v > 0), matched=impact(matched, matched > 0),
                            all_four=impact(15, v > 0), missed=impact(15, (v == 0) & proof.any(1)))
    return report, trace


def main(out, prior, field, margin, scored):
    stamps, fits, keys, state = blind(out, prior, field, margin)
    print('sealed before scoring', stamps, flush=True)
    x = b._npz(out/'predictions.npz', stamps['predictions'], keys)
    report, raw = ev.evaluate(scored, x)
    report['fixed'] = cross(raw, x)
    report['intervention'], trace = perturb(raw, x, state)
    dump(out/'done.json', dict(parents=s.PARENTS, script=digest(__file__), evaluator=digest(ev.__file__),
                               private=b.save(out, 'private', raw), traces=b.save(out, 'traces', trace),
                               **stamps, summary=dump(out/'summary.json', dict(fits=fits, **report))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
