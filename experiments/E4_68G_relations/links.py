"""Build the train-only, label-blind history links for G. Never load scoring assets."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.E4_68F_relations.learn import arrays, check, hidden, sha
from .transport import build_transport


def inputs(prepared, capture):
    prep = json.loads((prepared / 'done.json').read_bytes())
    check(sha(prepared / 'public.npz') == prep['public'] ==
          '4c92345ce3c101508e6085e6be28bfb63a9804305a0b9b7d8713101de2fe02bb', 'F train')
    check(sha(capture / 'done.json') ==
          '13c313a355346239480288a86f85919383a2248ecda93ccdeb006ab00536df54', 'HY edition')
    return prep


def setup():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    check(torch.cuda.device_count() == 1, 'single allocated card')
    return torch.device('cuda')


def main(out, prepared, capture):
    device = setup()
    info = inputs(prepared, capture)
    bank = hidden(capture, info['index'], device)
    with np.load(prepared / 'public.npz') as data:
        z, valid = arrays(data, device)[:2]
    i, w = build_transport(bank, z, valid)
    check(torch.isfinite(w).all() and ((i == -1) == (w == 0)).all()
          and (w >= 0).all() and (w.sum(-1) <= 1.000001).all(), 'probabilities')
    path = out / 'transport.npz'
    with path.open('xb') as f:
        np.savez(f, index=i.cpu().numpy(), weight=w.cpu().numpy())
    with (out / 'done.json').open('x') as f:
        json.dump(dict(public=info['public'], capture=sha(capture / 'done.json'),
                       transport=sha(path), shape=list(w.shape),
                       mass=w.sum(-1).mean((0, 2)).tolist(),
                       accepted=(w.sum(-1) > 0).sum((0, 2)).tolist(),
                       peak=torch.cuda.max_memory_allocated()), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
