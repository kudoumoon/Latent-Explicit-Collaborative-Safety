"""C22-A2. Joint danger and proof availability, with a single marginal risk."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C13_applicability import likelihood as ll
from experiments.E4_67C17_intent import focus as e, natural as b
from . import learn as a, split_score

A1 = '3f840a06f6cf3b5eaedefbb972a0f87b65791abfb3ffaccce4d1214a3a4eddd9'
PARENTS = dict(A=A1, field=b.tokens.FIELD, margin=b.MARGIN, score=a.prev.E2)
MODES = ('H', 'geo', 'direct')
READS = (*MODES, 'roll', 'misplaced')
TRAIN = ('fold', 'eligible', 'events', 'ids', *('features__'+k for k in MODES))
DEV = ('actions', 'ids', 'scores__H', 'scores__geo', 'scores__roll',
       *('risk__'+k for k in (*READS, 'action', 'cut')), *('idx__'+k for k in READS))


def classes(y, proof):
    """Columns 1 and 2 are disjoint dangers. Excluded actions stay excluded."""
    require(np.isin(y, [-1, 0, 1]).all() and proof.dtype == bool and proof.shape[:2] == y.shape,
            'class axes')
    possible = proof.any(-1)
    require(not (possible & (y == 0)).any(), 'proof on negative')
    return np.where((y == 1) & ~possible, 2, y).astype(int)


def objective(w, x, target, size, terms, pairs):
    """Absolute three-class NLL. Both C13 contrasts use the total danger odds."""
    weights = w.reshape(-1, 2)
    z = x @ weights[1:] + weights[0]
    risk = np.logaddexp(z[:, 0], z[:, 1])
    normalizer = np.logaddexp(0., risk)
    loss = (normalizer-(target*z).sum(1)).mean()
    grad = (np.exp(z-normalizer[:, None])-target)/len(z)
    if terms is not None:
        across, v = ll.conditional._conditional(risk, terms, size)
        i, j, weight = pairs
        diff = risk[j]-risk[i]
        loss += across + weight @ np.logaddexp(0., diff)/size
        slope = weight*expit(diff)/size
        np.add.at(v, i, -slope)
        np.add.at(v, j, slope)
        grad += v[:, None]*np.exp(z-risk[:, None])
    loss += .5*ll.RIDGE*np.square(weights[1:]).sum()
    return loss, np.vstack([grad.sum(0), x.T @ grad + ll.RIDGE*weights[1:]]).ravel()


def fit(features, scales, labels, groups, actions, paired):
    valid = labels >= 0
    y = np.minimum(labels, 1)
    mu, mul = scales
    x = (features[valid]-mu)*mul
    require(np.isfinite(x).all() and set(np.unique(labels[valid])) == {0, 1, 2},
            'design or missing class')
    target = labels[valid, None] == [1, 2]
    terms = ll.conditional._strata(y, groups)[0] if paired else None
    pairs = ll.pairs(y, actions) if paired else None
    opt = minimize(objective, np.zeros(2*(x.shape[1]+1)), jac=True, method='L-BFGS-B',
                   args=(x, target, y.size//3, terms, pairs), options=ll.OPTIONS)
    stat = dict(paired=paired, success=bool(opt.success), message=str(opt.message),
                iterations=int(opt.nit), loss=float(opt.fun), residual=float(abs(opt.jac).max()))
    print('optimizer', stat, flush=True)
    require(opt.success and np.isfinite(opt.x).all() and np.isfinite(opt.fun)
            and stat['residual'] < ll.GRAD_LIMIT['absolute'], 'optimizer '+str(stat))
    return dict(scales=scales, weight=opt.x.reshape(-1, 2)), stat


def predict(features, weights, cut=False):
    mu, mul = weights['scales']
    x = (features-mu)*mul
    if cut:
        x[..., 7:] = 0.
    z = np.stack([ll.accumulate(x, w[1:], w[0]) for w in weights['weight'].T], -1)
    risk = np.logaddexp(z[..., 0], z[..., 1])
    # Log odds for the separate queue only. No change to the danger alarm.
    available = z[..., 0]-np.logaddexp(0., z[..., 1])
    require(np.isfinite(risk).all() and np.isfinite(available).all(), 'joint predictions')
    return z, risk, available


def movement(actions):
    """The seven Movement columns of C17-B, independent of its ray columns."""
    u, _, v = np.moveaxis(np.ascontiguousarray(actions, dtype=float), -1, 0)
    length = np.hypot(u, v)
    x, z = (np.divide(t, length, out=np.zeros_like(length), where=length > 0) for t in (u, v))
    return np.stack([length, u, v, x, z, z*z-x*x, 2*x*z], -1)


def read(folder, name, pin, fields):
    return dict(zip(fields, b.select(folder/(name+'.npz'), pin, fields), strict=True))


def inputs(prior, field, margin):
    stamp = check(prior, A1)
    require(stamp['parents'] == dict(**b.PARENTS, score=a.prev.E2)
            and stamp['script'] == digest(a.__file__) and stamp['evaluator'] == digest(a.learn_score.__file__),
            'A registration')
    tr = read(prior, 'training', stamp['training'], TRAIN)
    old = read(prior, 'predictions', stamp['predictions'], DEV)
    records = check(field, b.tokens.FIELD)['records']
    ids = np.concatenate([tr['ids'], old['ids']])
    actions, near, info = [], [], []
    for i, key in enumerate(b.KEYS):
        fields = ('id', 'actions') if i < b.N else e.FIELDS
        row = read(field, key, records[key], fields)
        b._canonical(row['actions'])
        b.tokens.layout(row['id'])
        require(np.array_equal(row['id'], ids[i]), 'A addresses')
        actions.append(row['actions'])
        if i >= b.N:
            phi, _, meta = e.geometry(row, row['actions'])
            near.append(phi)
            info.append(meta)
    actions = np.stack(actions)
    fold, groups = b.select(margin/'audit.npz', check(margin, b.MARGIN)['audit'], ('fold', 'groups'))
    y = b.train_only(margin, actions)
    require(np.array_equal(old['actions'], actions[b.N:]) and np.array_equal(fold, tr['fold'])
            and np.array_equal(np.unique(fold), e.FOLDS) and groups.shape == (77, 3)
            and np.array_equal(np.sort(groups.ravel()), np.arange(b.N))
            and (fold[groups] == fold[groups[:, :1]]).all()
            and (actions[groups] == actions[groups[:, :1]]).all()
            and np.array_equal(tr['eligible'], y >= 0), 'A partition')
    proof = tr['events'][..., 0].swapaxes(1, 2)
    require(proof.shape == (231, 34, 144) and proof[y >= 0].sum() == 6232, 'A proof')
    labels = classes(y, proof)
    motion = movement(actions)
    near, info = np.stack(near), np.stack(info)
    dev, params = {}, {}
    for mode in MODES:
        params[mode] = read(prior, mode, stamp['weights'][mode], ('scales', 'weight'))
        require(np.array_equal(tr['features__'+mode][..., :7], motion[:b.N]), 'A training motion')
    for name in READS:
        mode = name if name in MODES else 'H'
        source = name if name in ('roll', 'geo') else 'H'
        idx, blocks = a.bind(motion[b.N:], near, info, old['scores__'+source],
                             direct=name == 'direct', misplaced=name == 'misplaced')
        require(np.array_equal(idx, old['idx__'+name])
                and np.array_equal(e.readout(blocks, params[mode]), old['risk__'+name]),
                'A exact replay '+name)
        dev[name] = np.concatenate(blocks, -1)
    return tr, labels, groups, actions[:b.N], old, params, dev


def blind(out, prior, field, margin):
    tr, labels, groups, actions, old, params, dev = inputs(prior, field, margin)
    x = dict(actions=old['actions'], ids=old['ids'], risk__A=old['risk__H'], idx__A=old['idx__H'],
             risk__action=old['risk__action'], risk__A_cut=old['risk__cut'])
    audit, hashes = {}, {}
    training = b.save(out, 'training', dict(labels=labels, fold=tr['fold'], groups=groups))
    for mode in (*MODES, 'unpaired'):
        source = 'H' if mode == 'unpaired' else mode
        print('fit', mode, flush=True)
        model, audit[mode] = fit(tr['features__'+source], params[source]['scales'], labels,
                                 groups, actions, mode != 'unpaired')
        hashes[mode] = b.save(out, mode, model)
        w = b._npz(out/(mode+'.npz'), hashes[mode], model.keys())
        for name in (('H', 'misplaced', 'roll', 'cut') if mode == 'H' else (mode,)):
            readout = name if name in READS else 'H'
            features = dev[readout]
            result = predict(features, w, name == 'cut')
            rev = predict(features[:, ::-1], w, name == 'cut')
            require(all(np.array_equal(v, r[:, ::-1]) for v, r in zip(result, rev)), 'reversal')
            x['classes__'+name], x['risk__'+name], x['priority__'+name] = result
            if name != 'cut':
                x['idx__'+name] = old['idx__'+readout]
    stamps = dict(training=training, weights=hashes, predictions=b.save(out, 'predictions', x))
    counts = np.bincount(labels[labels >= 0], minlength=3).tolist()
    report = dict(train=b.N, dev=len(x['actions']), excluded=int((labels < 0).sum()),
                  free=counts[0], available=counts[1], unavailable=counts[2],
                  ridge=ll.RIDGE, fits=audit, options=ll.OPTIONS, replay=list(READS))
    return report, stamps, x.keys()


def main(out, prior, field, margin, scored):
    report, stamps, keys = blind(out, prior, field, margin)
    print('sealed before evaluation', stamps, flush=True)
    x = b._npz(out/'predictions.npz', stamps['predictions'], keys)
    metrics, raw = split_score.evaluate(scored, x)
    dump(out/'done.json', dict(parents=PARENTS, script=digest(__file__),
                               evaluator=digest(split_score.__file__), **stamps,
                               private=b.save(out, 'private', raw),
                               summary=dump(out/'summary.json', dict(training=report, **metrics))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
