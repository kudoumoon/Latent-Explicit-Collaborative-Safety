"""B6. Same native training inputs and address loss, different warning labels."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C24_reader import multi, native, train
from wms.safemove import require
from . import missing as b

SEEDS = (2401, 6801, 6802)


def targets(risk, support, mask):
    use = mask.any(-1)
    require(np.array_equal(use, risk >= 0) and not (support & (risk == 0)).any(), 'risk binding')
    return dict(risk=risk, support=np.where(use, support, -1))


def run(out, root, device='cuda'):
    require(device in ('cpu', 'cuda') and torch.cuda.device_count() == int(device == 'cuda'),
            'explicit worker device')
    tr, dev = multi.inputs(root, root/'outputs'/b.CACHE, b.PIN)
    ref = native.targets(root, tr, 'train')
    options = targets(tr['y'], ref['witness'], tr['mask'])
    require([int((v == 1).sum()) for v in options.values()] == [80, 61] and
            (tr['mask'].any(2).sum(1) == 22).all(), 'V11 training')
    data = {k: dev[k] for k in (*multi.FIELDS, 'moves', 'mask')}
    traces = {}
    active = data['mask'].any(2)
    groups = np.arange(len(tr['keys']))[:, None]
    for seed in SEEDS:
        # Isolated process. C24 uses this module constant in manual_seed and permutation.
        train.SEED = seed
        train.settings(device)
        for mode in ('H', 'geo'):
            for label, y in options.items():
                base = label+'__'+mode+str(seed)
                model, traces[base] = train.fit(out/(base+'.pt'), tr, y, tr['proof'],
                                               groups, mode, device, batch_groups=4)
                for roll in ((False, True) if mode == 'H' else (False,)):
                    key = base+('_roll' if roll else '')
                    z, _, order, _ = train.infer(model, dev, np.arange(len(active)), 4,
                                                   device, roll=roll)
                    multi.check_order(order, data['mask'])
                    # The common reference is an identity checked below.
                    data[key] = np.where(active, b.sigmoid(z), np.nan)
                    data['order_'+key] = order
    path = out/'predictions.npz'
    receipt = dict(cache=b.PIN, seeds=SEEDS, epochs=train.EPOCHS, script=digest(__file__),
                   train=digest(train.__file__), inputs=multi.INPUTS, device=device, gpu=train.memory(device),
                   training=dump(out/'training.json', traces), predictions=multi.save(path, data))
    pin = dump(out/'seal.json', receipt)
    print('sealed', pin, flush=True)
    del tr, dev, data
    x = multi.read(path, receipt['predictions'])
    y = native.targets(root, x, 'dev')
    primary = 'risk__H2401'
    x[b.REFERENCE] = x[primary]
    result = b.score(x, y)
    del result['single'][b.REFERENCE]
    result['reference'] = primary
    result['scope'] = 'V11 C24 reader retraining. H rolled by one valid tile. No C5 weights.'
    y.pop('top4__'+b.REFERENCE)
    path = out/'warnings.csv'
    with path.open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('arm history group action truth any_support p alert selected first_proof'.split())
        for key in result['single']:
            if key == 'risk__C4':
                continue
            ids = x['order_'+key][..., 0]
            hit = np.take_along_axis(y['proof'], np.maximum(ids, 0)[..., None], -1)[..., 0]
            for i, a in np.argwhere(active):
                p = x[key][i, a]
                w.writerow([key, i, x['group'][i], a, y['labels'][i, a], int(y['witness'][i, a]),
                            p, int(p >= .5), int(y['top4__'+key][i, a]), int(hit[i, a])])
    print('done', dump(out/'done.json', dict(receipt, seal=pin, private=multi.save(out/'private.npz', y),
         summary=dump(out/'summary.json', result), files={'warnings.csv': digest(path)})), flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
