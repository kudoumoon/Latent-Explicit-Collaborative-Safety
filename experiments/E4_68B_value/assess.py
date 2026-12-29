"""Sealed B runs. Separate operational payments from post hoc, paired explanations."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import evaluate as ae, contrast, placebo, replay
from wms.safemove import require
from . import learn as l


def cumulative(z, conditional):
    """Logits along dimension 1. Never include a later response in a shorter prefix."""
    if conditional:
        return -np.expm1(-np.logaddexp(0., z).cumsum(1))
    return expit(np.logaddexp.accumulate(z, axis=1))


def decode(arm, x, flags):
    if arm == 'A':
        return ae.decode(x, flags)
    require(arm in l.ARMS and arm != 'isolated', 'location and warning required')
    row = ae.decode(dict(x, neutral_hazard=x['neutral_event'],
                         refute_hazard=x['refute_event']), flags)
    for j, key in ((0, 'risk'), (1+replay.CENTER, 'post_risk')):
        z = x['neutral_event'][:, :, j]
        if j:
            z = np.where(flags.reshape(336, 3), x['refute_event'][:, :, j], z)
        row[key] = cumulative(z, arm in l.SURVIVAL).reshape(flags.shape)
    return row


def future(x):
    # At .4 m there are no penetrations in C5. The newly supported .6 m event
    # is therefore identical to the .6 m support. The first channel covers .8 m.
    f = x['future'][:, 0]
    return expit(f[..., [1, 0]].transpose(0, 2, 1)).reshape(168, 2, 2, 9)


def checkpoints(path, stamp, arm):
    fits = json.loads((path/'fits.json').read_text())
    result = []
    for k in range(6):
        old = arm == 'A'
        key = str(k) if old else arm+str(k)
        p = path/(('fold' if old else arm)+str(k)+'.pt')
        require(fits[key]['weights'] == digest(p) and
                fits[key]['held'] == np.flatnonzero(l.a.s.chosen.old.FOLD == k).tolist(), 'fold')
        model, ck = (l.a.reload if old else l.reload)(p)
        require(ck['seed'] == stamp['seed'] and ck['fold'] == k and
                ck['epochs'] == l.a.EPOCHS and (ck.get('mode') == 'both' if old
                else ck.get('arm') == arm), 'checkpoint identity')
        result.append((model, ck['stats']))
    return result


def load(base, mode, args):
    require(args and len(args) % 2 == 0, 'folders and checksums')
    records, weights, pins = {}, {}, {}

    def add(path, pin, stamp, arm, x):
        name = arm+str(stamp['seed'])
        require(name not in records and stamp['seed'] in l.a.SEEDS, 'seed or name')
        require(all(np.isfinite(a).all() for a in x.values()), 'model scores')
        records[name] = (arm, x)
        pins[name] = pin
        if ((mode == 'groups' and arm in ('set', 'A')) or
                (mode == 'demo' and name == 'set6801')):
            weights[name] = checkpoints(path, stamp, arm)

    if mode != 'demo':
        for i in (1, 2, 3):
            path, pin = l.prior(base, f'a68fit{i}1')
            stamp, x = ae.read(path, pin)
            require(stamp['mode'] == 'both' and stamp['seed'] == 6800+i, 'A baseline')
            add(path, pin, stamp, 'A', x)
    for folder, pin in zip(args[::2], args[1::2]):
        path = Path(folder)
        stamp = l.a.s.chosen.old.check(path, pin)
        require(stamp['fits'] == digest(path/'fits.json') and stamp['script'] == digest(l.__file__)
                and stamp['parent'] == digest(l.a.__file__) and stamp['module'] == digest(l.a.net.__file__)
                and stamp['capture'] == l.prior(base, 'a68capture3')[1]
                and stamp['epochs'] == l.a.EPOCHS and stamp['cache'] == l.a.s.CACHE
                and stamp['seg'] == l.a.SEG and stamp['labels'] == replay.m.PIN, 'model inputs')
        for arm in stamp['arms']:
            if mode in ('demo', 'groups') and arm != 'set':
                continue
            key = arm+'.npz'
            require(arm in l.ARMS and digest(path/key) == stamp['files'][key], 'prediction')
            with np.load(path/key, allow_pickle=False) as f:
                add(path, pin, stamp, arm, dict(f))
    arms = ('A', 'set') if mode == 'groups' else ('A', *l.ARMS)
    expected = ({'set6801'} if mode == 'demo' else
                {a+str(s) for a in arms for s in l.a.SEEDS})
    require(set(records) == expected, 'complete run roster')
    return records, weights, pins


def error(p, truth):
    y = truth == 'PENETRATION'
    a = p >= .5
    require(p.shape == truth.shape and np.logical_and(0 <= p, p <= 1).all(), 'probabilities')
    return dict(n=p.size, danger=int(y.sum()), mean=float(p.mean()), bias=float((p-y).mean()),
                brier=float(np.mean((p-y)**2)), miss=int((y & ~a).sum()),
                false_free=int(((truth == 'FREE') & a).sum()),
                false_contact=int(((truth == 'CONTACT') & a).sum()))


def relative(p, pairs):
    high, low = np.array([(p[u], p[v]) for u, v in pairs]).T
    right = high > low
    ok = (high >= .5) & (low < .5)
    below, above = (right & (high < .5)), (right & (low >= .5))
    require(np.array_equal(right, ok | below | above), 'paired partition')
    return dict(n=len(pairs), win=int(right.sum()), straddle=int(ok.sum()),
                below=int(below.sum()), above=int(above.sum()), gap=float((high-low).mean()))


def attribution(out, records, all_models, truth):
    """Residual ablation at fixed A weights is distinct from supervised split retraining."""
    readings = {k: v['risk'] for k, v in all_models.items()}
    for name, (arm, x) in records.items():
        if arm == 'isolated':
            readings[name] = cumulative(x['neutral_event'][:, :, 0], False).reshape(truth.shape)
        if arm == 'A':
            e = x['neutral_residual'][:, :, 0]
            s = np.logaddexp.reduce(x['neutral_source'][:, :, 0], axis=-1)-np.log(9)
            require(np.allclose(np.logaddexp(e, s), x['neutral_hazard'][:, :, 0],
                                rtol=0., atol=1.e-11), 'A hazard decomposition')
            for key, z in [('event', e), ('site', s)]:
                readings[key+name] = cumulative(z, False).reshape(truth.shape)
    report = {}
    pairs = contrast.pairs(truth == 'PENETRATION')
    folds = l.a.s.chosen.old.FOLD
    for name, p in readings.items():
        report[name] = dict(
            total=error(p, truth),
            prefix=[error(p[..., j], truth[..., j]) for j in range(3)],
            family=[error(p[folds == k], truth[folds == k]) for k in range(6)],
            states={k: error(p[truth == k], truth[truth == k]) for k in np.unique(truth)},
            **{k: relative(p, v) for k, v in pairs.items()})
    rows = [dict(history=i, fold=int(folds[i]), side=s, length=contrast.METRES[j],
                 truth=truth[i, s, j], **{k: v[i, s, j] for k, v in readings.items()})
            for i, s, j in np.ndindex(truth.shape)]
    return report, contrast.write(out/'probability.csv', rows)


def score(out, base, cache, seg, labels, records):
    full = {n: t for n, t in records.items() if t[0] != 'isolated'}
    models = {n: decode(*t, np.zeros(contrast.SHAPE, bool)) for n, t in full.items()}

    def update(flags):
        return {n: {k: v for k, v in decode(*t, flags).items() if k.startswith('post_')}
                for n, t in full.items()}

    decisions, files = replay.run(out, base, models, cache, seg, labels, update)
    panel, old = replay.controls(cache, seg)
    ids = panel['ids']
    bank = l.a.physical(seg, ids)
    # All requests and cash flows have been sealed. The following posteriors also
    # include offline hypotheticals, and are never used to pay for a query.
    truth = l.supplemental(labels, ids)['truth']
    for n, fields in update(bank['refuted'][..., replay.CENTER]).items():
        models[n].update(fields)
    pool = dict({k: old[k] for k in ('C24_H', 'C25', 'C26')}, **models)
    table, trace = contrast.run(out, pool, ids, bank['counts'], truth)
    tests, controls = placebo.run(out, pool, ids, bank['counts'], truth)
    files.update(trace)
    files.update(controls)
    files['decisions.csv'] = ae.ledger(out, models, ids, truth, bank)
    attrs, files['probability.csv'] = attribution(out, records, pool, truth)
    return dict(decisions=decisions, contrast=table, placebo=tests, error=attrs), files


def main(out, base, cache, seg, labels, mode, *args):
    torch.set_num_threads(3)
    require(mode in ('groups', 'demo', 'memory', 'score'), 'job')
    records, weights, pins = load(base, mode, args)
    if mode == 'memory':
        from . import memory as worker
        models = {n: dict(value=future(x)) for n, (arm, x) in records.items() if arm != 'isolated'}
        result, files = worker.run(out, base, cache, seg, labels, models)
    elif mode == 'score':
        worker = ae
        result, files = score(out, base, cache, seg, labels, records)
    else:
        raw, geom, ids = l.observations(base, cache)
        y = l.supplemental(labels, ids)
        bank = l.a.physical(seg, ids)
        if mode == 'groups':
            from . import groups as worker
            result, files = worker.run(out, raw, geom, ids, bank['counts'], y['truth'], weights)
        else:
            from . import service as worker
            result, files = worker.run(out, raw, geom, ids, weights['set6801'],
                                       records['set6801'][1], dict(bank, base=y['base']), y['truth'])
    files['summary.json'] = dump(out/'summary.json', result)
    print('sealed', dump(out/'done.json', dict(mode=mode, models=pins, files=files,
         script=digest(__file__), worker=digest(worker.__file__))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
