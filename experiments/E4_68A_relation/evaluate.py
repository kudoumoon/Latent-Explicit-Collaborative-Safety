"""A68. Decode only the selected reply. Charge physical queries separately from probes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import contrast, placebo, priority, replay, train


def decode(pred, center_refuted, update='actual', future=True):
    # Independent hypothetical score after a center miss. Positive replies stop upstream.
    require(center_refuted.shape == (168, 2, 3) and center_refuted.dtype == bool, 'reply')
    require(update in ('actual', 'drop', 'blind'), 'mode')
    output = {}
    for j, prefix in ((0, ''), (1+replay.CENTER, 'post_')):
        fields = {}
        for key in ('hazard', 'source', 'q'):
            a = pred['neutral_'+key][:, :, j]
            if j and update == 'actual':
                flag = center_refuted.reshape(336, 3, *([1]*(a.ndim-2)))
                a = np.where(flag, pred['refute_'+key][:, :, j], a)
            if j and update == 'drop':
                a = pred['drop_'+key][:, :, j]
            fields[key] = a.reshape(168, 2, *a.shape[1:])
        output[prefix+'risk'] = expit(np.logaddexp.accumulate(fields['hazard'], axis=2))
        output[prefix+'site'] = np.logaddexp.accumulate(fields['source'], axis=2)
        output[prefix+'q'] = expit(fields['q'])
    output['future'] = (expit(pred['future'][..., 0]).reshape(168, 2, 3, 9)
                        if future else output['site'])
    return output


def read(path, pin):
    record = train.s.chosen.old.check(path, pin)
    if record['mode'] in ('delta', 'marginal'):
        from . import paired
        require(digest(paired.__file__) == record['objective'], 'paired objective hash')
    elif record['mode'] in ('pixels', 'late', 'wrong'):
        from . import sensors
        require(digest(sensors.__file__) == record['sensor'], 'sensor receipt')
    else:
        require(record['mode'] in train.ARMS, 'unregistered arm')
    require(record['cache'] == train.s.CACHE and record['seg'] == train.SEG and
            digest(path/'predictions.npz') == record['predictions'] and
            digest(train.net.__file__) == record['module'] and
            digest(train.__file__) == record['script'] and
            digest(path/'fits.json') == record['fits'], 'trained model')
    with np.load(path/'predictions.npz', allow_pickle=False) as f:
        return record, dict(f)


def ledger(out, models, ids, truth, bank):
    # Exact operational reads and withheld outcomes. One originally selected Movement per row.
    with (out/'replay_paid.npz').open('rb') as fh, np.load(fh, allow_pickle=False) as f:
        paid = {k: f[k] for k in f.files if '__union__' in k}
    sample = {}
    for name, x in models.items():
        for stage in ('self', 'post'):
            k = stage+'__'+name+'__union__'
            sample[name, stage] = paid[k+'paid'], paid[k+'final']
    with np.load(out/'replay_reference.npz', allow_pickle=False) as f:
        base = f['base']
    with (out/'decisions.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow('model history side prefix truth before alarm proposal q self_tile self_count '
                   'self_final center center_count refuted updated next_proposal updated_q '
                   'second_tile second_count center_final'.split())
        for name, x in models.items():
            first, direct = sample[name, 'self']
            next_read, after = sample[name, 'post']
            for i, side, l in np.ndindex(truth.shape):
                ix = (i, side, l)
                def address(a):
                    return int(ids[i, side, a]) if a >= 0 else ''
                def receipt(array):
                    a, count = array[(slice(0, 2), *ix)]
                    return [address(a), int(count) if a >= 0 else '']
                prop = x['site'][ix].argmax()
                status = []
                if base[ix] == 'PASS':
                    center = (*ix, replay.CENTER)
                    count = int(bank['counts'][center])
                    status = [address(replay.CENTER), count, int(bank['refuted'][center])]
                    if not count:
                        a = np.where(np.arange(9) != replay.CENTER, x['post_site'][ix], -np.inf).argmax()
                        status += [x['post_risk'][ix], address(a), x['post_q'][ix][a]]
                w.writerow([name, *ix, truth[ix], base[ix], x['risk'][ix], address(prop),
                            x['q'][ix][prop], *receipt(first), direct[ix],
                            *status, *(['']*(6-len(status))), *receipt(next_read), after[ix]])
    return digest(out/'decisions.csv')


def main(out, root, cache, seg, labels, *args):
    require(len(args) % 2 == 0 and len(args) > 0, 'pairs of folders and pins')
    panel, controls = replay.controls(cache, seg)
    bank = train.physical(seg, panel['ids'])
    models, receipts, frozen = {}, {}, {}
    for path, pin in zip(args[::2], args[1::2]):
        record, array = read(Path(path), pin)
        mode, seed = record['mode'], record['seed']
        name = mode+str(seed)
        require(name not in receipts, 'duplicate')
        receipts[name] = pin
        frozen[name] = (array, 'actual', mode != 'no_future')
        if mode == 'both' and seed == 6801:
            for how in ('blind', 'drop'):
                frozen[how] = (array, how, True)

    def update(flags):
        return {name: {k: v for k, v in decode(a, flags, how, fut).items() if k.startswith('post_')}
                for name, (a, how, fut) in frozen.items()}

    for name, (a, how, fut) in frozen.items():
        models[name] = decode(a, np.zeros((168, 2, 3), bool), how, fut)
    decisions, files = replay.run(out, root, models, cache, seg, labels, update)
    # Offline diagnostics, after the operational ledger has been sealed.
    for name, fields in update(bank['refuted'][..., replay.CENTER]).items():
        models[name].update(fields)
    with np.load(out/'replay_reference.npz', allow_pickle=False) as f:
        truth = f['truth']
    old = {k:v for k,v in controls.items() if k in ('C24_H', 'C25', 'C26')}
    table, trace = contrast.run(out, dict(old, **models), panel['ids'], bank['counts'], truth)
    files.update(trace)
    placebos, tests = placebo.run(out, dict(old, **models), panel['ids'], bank['counts'], truth)
    files.update(tests)
    files['queues.json'] = dump(out/'queues.json', priority.compare(out, dict(old, **models)))
    files['decisions.csv'] = ledger(out, models, panel['ids'], truth, bank)
    files['summary.json'] = dump(out/'summary.json', dict(
        contrast=table, placebo=placebos, decisions=decisions,
        limits='Only center misses use the conditional head. no_future repeats site for memory. '
               'Prior/post contrasts include hypothetical offline requests. Queues are offline.'))
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), models=receipts,
                                               files=files)), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])
