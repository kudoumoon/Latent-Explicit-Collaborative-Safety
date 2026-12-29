"""Check the optional single-Movement split reader from its pinned training receipt."""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import service as api, learn


def main(out, base, cache, seg, labels, folder, pin):
    torch.set_num_threads(3)
    api_model = api.Service.from_run(folder, pin, base, cache, seg, arm='split')
    record = api.replay.m.check(folder, pin)
    path = folder/'split.npz'
    require(record['seed'] == 6801 and digest(path) == record['files'][path.name], 'split6801')
    with np.load(path, allow_pickle=False) as data:
        prediction = dict(data)
    summary, files = api.run(out, api_model.raw, api_model.geom, api_model.ids, api_model.models,
                             prediction, api_model.bank, learn.supplemental(labels, api_model.ids)['truth'])
    files['summary.json'] = dump(out/'summary.json', summary)
    print('sealed', dump(out/'done.json', dict(
        mode='candidate', models={'split6801': pin}, files=files, script=digest(__file__),
        service=digest(api.__file__))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7])
