"""Label-blind read of the original frozen HY receipts. CPU, FP64 reductions."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

PINS = ('d6652f01b86fcc1af427048162c5cbe09f0f9d9dc837cbdcb0840afeacaffe1f',
        '701f4586294e1779c28cf3ccd225a5a3807a9ff73623cfd12892b1d9d86bdb19')
POINTS = [377, 403, 806, 1157, 1183]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for s in iter(lambda: f.read(4*1024**2), b''):
            h.update(s)
    return h.hexdigest()


def pool(x):
    # Height 30 and width 52 in every slot. Preserve quadrants, concatenate channels.
    return x.reshape(2, 15, 2, 26, -1).double().mean((1, 3)).reshape(-1)


def signals(x, slots):
    n = slots*1560
    qidx = [n-1560+i for i in POINTS]
    features, errors = {}, []
    hidden = x['hidden'][-1560:].double()
    post = x['post_attention'][-1560:].double()
    inp = x['input'][-1560:].double()
    features.update(hidden=pool(hidden), input=pool(inp), att_update=pool(post-inp),
                    mlp_update=pool(hidden-post), old_hidden=pool(x['hidden'][1560:3120]))
    for side, branch in enumerate(('plain', 'prope')):
        for name in ('q', 'k', 'v'):
            value = x[name][side, :, -1560:].transpose(0, 1)
            features[branch+'_'+name] = pool(value)
        features[branch+'_out'] = pool(x['attention'][side, -1560:])
        q = x['q'][side, :, qidx].double()
        keys = x['k'][side].double()
        txt = x['k_txt'].double()
        logits = torch.cat((q @ txt.transpose(1, 2), q @ keys.transpose(1, 2)), -1)
        prob = (logits/math.sqrt(128.)).softmax(-1)
        val = x['v'][side].double()
        vis = prob[:, :, -n:]
        out = prob[:, :, :-n] @ x['v_txt'].double() + vis @ val
        ref = x['attention'][side, qidx].reshape(5, 16, 128).transpose(0, 1).double()
        err = float((ref-out).norm()/ref.norm())
        require(0 <= err <= .015, 'AV mismatch')
        errors.append(err)
        # Exclude the first and last slots from both contributions.
        old = val[:, 1560:-1560].reshape(16, slots-2, 30, 52, 128)
        w = vis[:, :, 1560:-1560]
        aligned = w @ old.reshape(16, -1, 128)
        shift = w @ old.roll(26, dims=3).reshape(16, -1, 128)
        features[branch+'_history_av'] = aligned.flatten()
        features[branch+'_shift_av'] = shift.flatten()
        features[branch+'_history_mass'] = w.sum(-1).flatten()
        features[branch+'_history_effect'] = (aligned-shift).flatten()
        del keys, val, old, logits, prob, vis, w
    return features, errors


def extract(path, desc, target):
    require(path.stat().st_size == desc['bytes'] and sha(path) == desc['sha'], 'tensor pin')
    t = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    z = t['latent']
    l = desc['slots']
    require(z.shape == (1, 32, l, 30, 52) and l in (4, 8, 12), 'slot shape')
    features = {'vae': pool(z[0, :, -1].permute(1, 2, 0)),
                'vae_old': pool(z[0, :, 1].permute(1, 2, 0))}
    errs = []
    for layer in (15, 33):
        f, e = signals(t['blocks'][layer], l)
        features.update({str(layer)+'_'+k: v for k, v in f.items()})
        errs.extend(e)
    arrays = {k: v.numpy() for k, v in features.items()}
    require(all(np.isfinite(a).all() and a.ndim == 1 for a in arrays.values()), 'finite')
    with target.open('xb') as f:
        np.savez(f, **arrays)
    return dict(sha=sha(target), av=errs, slots=l, features=len(arrays), source=desc['source'])


def main(out, pilot, rest):
    torch.set_num_threads(3)
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'cpu only')
    receipts = {}
    for folder, pin in zip([pilot, rest], PINS, strict=True):
        require(sha(folder/'done.json') == pin, 'prior receipts')
        rows = json.loads((folder/'done.json').read_bytes())['records']
        for key in sorted(rows, key=int):
            i = int(key)
            name = f'{i:03d}'
            desc = folder/(name+'.json')
            require(sha(desc) == rows[key] and i == len(receipts), 'metadata')
            x = json.loads(desc.read_bytes())
            require(x['index'] == i and x['sample_indices'] == POINTS, 'index')
            row = extract(folder/(name+'.pt'), x, out/(name+'.npz'))
            print(i, row['slots'], row['features'], max(row['av']), flush=True)
            receipts[key] = row
    require(len(receipts) == 125, 'missing input')
    (out/'features.json').write_text(json.dumps(receipts, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
