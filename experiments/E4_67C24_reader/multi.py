"""C24-B. Two native HY blocks on the V11 panel.

    python -m experiments.E4_67C24_reader.multi OUT ROOT export
    python -m experiments.E4_67C24_reader.multi OUT ROOT cpu CACHE PIN

ROOT contains the historical outputs. CACHE is a completed export, with PIN
the externally registered SHA-256 of its done.json. All output paths are new.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C7F_relations.predict import training_moves
from experiments.E4_67CR_inventory.extract import PINS
from wms.safemove import require
from . import native, train


BUDGET = 96
SPLITS = ('train', 'dev')
INPUTS = dict(native=list(PINS), features=native.FEATURES, geometry=native.GEOM)


def save(path, arrays):
    with path.open('xb') as f:
        np.savez(f, **arrays)
    return digest(path)


def compact(x, use):
    """Each history owns a compact FP64 bank. Zero is reserved for padding."""
    mask = x['mask'] & use[..., None]
    sources = [np.unique(a[m]) for a, m in zip(x['index'], mask, strict=True)]
    size = max(map(len, sources))
    h = np.zeros((len(mask), size+1, *x['h'].shape[1:]), dtype=np.float64)
    index = np.zeros(mask.shape, dtype=np.int64)
    for i, chosen in enumerate(sources):
        require(len(chosen) > 0 and chosen.min() > 0, 'empty history or padding source')
        h[i, 1:len(chosen)+1] = x['h'][chosen]
        raw = x['index'][i][mask[i]]
        local = np.searchsorted(chosen, raw)
        require(np.array_equal(chosen[local], raw), 'source identity')
        index[i][mask[i]] = local+1
    geo = np.concatenate((x['geo'], x['q']), axis=-1)
    data = {key: x[key] for key in ('keys', 'group', 'slots', 'moves', 'width', 'legal')}
    data.update(h=h, index=index, geo=geo, segment=x['segment'], mask=mask,
                ids=np.where(mask, x['ids'], -1))
    train.validate(data)
    return data


def collect(root, split):
    x = native.load(root, split, k=BUDGET)
    if split == 'train':
        # C7-F excludes STOP, the original command, HELD and near-parallel queries.
        use = np.stack([training_moves(m) for m in x['moves']])
        truth = native.targets(root, x, split)
        data = compact(x, use)
        data['y'] = np.where(use, truth['labels'] == 'BLOCK', -1)
        data['proof'] = truth['proof'] & data['mask']
    else:
        require(split == 'dev', 'V11 split')
        data = compact(x, np.broadcast_to(native.USE, x['moves'].shape[:2]))
    return data


def export(out, root):
    """Freeze blind movement inputs and eligible training targets only."""
    torch.set_num_threads(3)
    receipts = {}
    for split in SPLITS:
        data = collect(root, split)
        path = out/(split+'.npz')
        receipts[split] = dict(sha=save(path, data), bytes=path.stat().st_size,
                               histories=len(data['keys']), bank=list(data['h'].shape),
                               queries=int(data['mask'].any(2).sum()))
        print(split, receipts[split], flush=True)
        del data
    pin = dump(out/'done.json', dict(stage='C24-B export', inputs=INPUTS, files=receipts,
                                     budget=BUDGET, native=digest(Path(native.__file__)),
                                     code=digest(Path(__file__))))
    print('done.json', pin, flush=True)


if __name__ == '__main__':
    dest, project, mode, *extra = sys.argv[1:]
    require(mode == 'export' and not extra, 'export arguments')
    export(Path(dest), Path(project))
