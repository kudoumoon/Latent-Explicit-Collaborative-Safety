"""A3: same supervision, explicit inputs and inner widths, alternate histories."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from wms.safemove import require
from . import train as t


def patches(rgb, ids):
    """Frame -> tile, row-major quadrant, time, replicated input branch, RGB samples."""
    require(rgb.shape == (13, 480, 832, 3) and rgb.dtype == np.uint8, 'C5 image')
    x = rgb[[4, 8]].reshape(2, 15, 2, 16, 26, 2, 16, 3)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6, 7).reshape(390, 4, 2, 768)
    return np.repeat(x[ids][..., None, :], 2, axis=-2)


def source(base, raw, ids, mode):
    if mode == 'late':
        return raw[:, :, :, 1:].expand_as(raw).contiguous()
    if mode == 'wrong':
        return raw[torch.arange(336)^1]
    require(mode == 'pixels', 'sensor control')
    root = base/'E4_67C5_value/run_20261224_195315_715282'
    require(digest(root/'index.json') == t.INPUT, 'numeric manifest')
    index = json.loads((root/'index.json').read_bytes())
    tiles = []
    for i, item in enumerate(index):
        file = root/'numeric'/f'{i:03d}.npz'
        require(digest(file) == item['file'], 'frame')
        with np.load(file, allow_pickle=False) as f:
            tiles.append(patches(f['rgb'], ids[i]))
    return torch.from_numpy(np.vstack(tiles))


def restore(path, device='cpu'):
    ck = torch.load(path, weights_only=True, map_location=device)
    model = t.net.Reader(dim=ck['dim']).double().to(device)
    model.load_state_dict(ck['model'])
    return model.eval(), ck


def main(out, base, capture, pin, cache, seg, seed, mode):
    require(seed in t.SEEDS and torch.cuda.device_count() == 1, 'A3')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    raw, geom, ids = t.inputs(capture, pin, cache)
    raw = source(base, raw, ids, mode)
    dim = raw.shape[-1]
    require(raw.shape == (336, 9, 4, 2, 2, dim), 'source')
    x = t.physical(seg, ids)
    reply = torch.as_tensor(x['refuted'], device='cuda').reshape(336, 3, 9)
    proof = torch.as_tensor(x['counts'] > 0, device='cuda').reshape(336, 3, 9)
    geom = geom.cuda()
    fits, pred = {}, {}
    for k in range(6):
        split = np.repeat(t.s.chosen.old.FOLD, 2)
        tr, te = np.flatnonzero(split != k), np.flatnonzero(split == k)
        require(len(tr) == 280 and len(te) == 56, 'layout split')
        torch.manual_seed(seed)
        model = t.net.Reader(dim=dim).double().cuda()
        a = raw[tr].to(device='cuda', dtype=torch.double)
        stat = t.stats(a, geom[tr])
        args = t.normalize(a, geom[tr], stat)
        del a
        losses = t.fit(model, (*args, reply[tr], proof[tr]), seed)
        del args
        path = out/f'fold{k}.pt'
        with path.open('xb') as fd:
            torch.save(dict(dim=dim, mode=mode, seed=seed, fold=k, epochs=t.EPOCHS,
                            stats=stat, model=model.state_dict()), fd)
        copied, ck = restore(path, 'cuda')
        require(all(torch.equal(x, y) for x, y in zip(model.parameters(), copied.parameters())),
                'sensor reload')
        test = t.normalize(raw[te].to(device='cuda', dtype=torch.double), geom[te], ck['stats'])
        for name, tensor in t.forecast(copied, *test).items():
            if name not in pred:
                pred[name] = np.full((336, *tensor.shape[1:]), np.nan)
            pred[name][te] = tensor.cpu().numpy()
        del test
        fits[str(k)] = dict(losses=losses, weights=digest(path), held=(te[::2]//2).tolist(),
                            peak_reserved=torch.cuda.max_memory_reserved(),
                            peak_allocated=torch.cuda.max_memory_allocated(),
                            parameters=sum(p.numel() for p in copied.parameters()))
        print(mode, seed, k, time.monotonic()-start, flush=True)
    require(all(np.isfinite(v).all() for v in pred.values()), 'incomplete')
    print('sealed', dump(out/'done.json', dict(
        capture=pin, cache=t.s.CACHE, seg=t.SEG, script=digest(t.__file__), sensor=digest(__file__),
        module=digest(t.net.__file__), mode=mode, seed=seed, epochs=t.EPOCHS,
        fits=dump(out/'fits.json', fits), predictions=t.s.chosen.d.seal(out/'predictions.npz', pred))))


if __name__ == '__main__':
    out, base, capture, pin, cache, seg, seed, mode = sys.argv[1:]
    main(Path(out), Path(base), Path(capture), pin, Path(cache), Path(seg), int(seed), mode)
