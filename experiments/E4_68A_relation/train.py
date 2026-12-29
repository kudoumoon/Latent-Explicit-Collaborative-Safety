"""Train and seal out-of-fold physical reply alternatives, without policy outcomes."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C26_update import segments as s
from wms.safemove import require
from . import relation as net
from .capture import INPUT, PREVIOUS

SEG = '9f6b1228b34df1d46827c8fee4dc92e6621a2a65ded4b78244f7b3cecf13baba'
EPOCHS = 24
ARMS = ('both', 'b33', 'b15', 'no_future', 'geometry_only')
SEEDS = (6801, 6802, 6803)


def inputs(capture, pin, bank):
    ref = s.chosen.old.check(capture, pin)
    require(ref['verified'] == 168 and ref['input'] == INPUT and ref['previous'] == PREVIOUS
            and ref['bank'] == s.CACHE and digest(capture/'raw.pt') == ref['raw'], 'receipt')
    raw = torch.load(capture/'raw.pt', weights_only=True, map_location='cpu')
    x, stamp = s.fit.observations(bank, s.CACHE)
    ids, = s.fit.cf.b.select(bank/'panel.npz', stamp['panel'], ('ids',))
    require(np.array_equal(ids, raw['ids']) and raw['h'].dtype == torch.bfloat16 and
            raw['h'].shape == (168, 2, 9, 4, 2, 2, 2048), 'raw provenance')
    require(x['mask'].all() and np.array_equal(x['index'], np.broadcast_to(
        np.arange(18).reshape(1, 2, 1, 9), (168, 2, 3, 9)).reshape(168, 6, 9)),
            'neighborhood indexing')
    geom = net.spatial(*(torch.as_tensor(x[k], dtype=torch.double)
                         for k in ('geo', 'segment', 'moves')))
    return raw['h'].reshape(336, 9, 4, 2, 2, 2048), geom.reshape(336, 3, 9, 12), ids


def physical(seg, ids):
    info = s.chosen.old.check(seg, SEG)
    x = s.chosen.old._npz(seg/'physical.npz', info['physical'], ('ids', 'counts', 'refuted'))
    require(info['cache'] == s.CACHE and np.array_equal(x['ids'], ids) and
            (np.diff(x['counts'].astype(int), axis=2) >= 0).all() and
            not (x['refuted'] & (x['counts'] > 0)).any(), 'physical replies')
    return x


def stats(raw, geo):
    avg = raw.mean((0, 1, 2, 3))
    scale = (raw-avg).square().mean((0, 1, 2, 3, 5)).sqrt()[:, None]
    std, center = torch.std_mean(geo, (0, 1, 2))
    # Four existing prefix flags are binary, including constant 0.4 m old support.
    std[6:10] = 1
    center[6:10] = 0
    require(bool((scale > 0).all() & (std > 0).all()), 'constant dimension')
    return avg, scale, center, std


def normalize(raw, geo, state):
    avg, scale, center, std = state
    return (raw-avg)/scale, (geo-center)/std


def fit(model, data, seed, epochs=EPOCHS):
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = np.random.default_rng(seed)
    logs = []
    for _ in range(epochs):
        vals = []
        order = rng.permutation(len(data[0])//2)
        for i in range(0, len(order), 20):
            ix = (2*order[i:i+20, None]+np.arange(2)).ravel()
            opt.zero_grad(set_to_none=True)
            cost = net.loss(model, *(x[ix] for x in data))
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            vals.append(cost.detach())
        logs.append(float(torch.stack(vals).mean()))
    return logs


def reload(file, device='cpu'):
    ck = torch.load(file, weights_only=True, map_location=device)
    model = net.Reader(ck['mode']).double().to(device)
    model.load_state_dict(ck['model'])
    return model.eval(), ck


@torch.no_grad()
def forecast(model, raw, geom):
    h = model.observe(raw, geom)
    result = {} if model.mode == 'no_future' else dict(future=model.future(h))
    for key in ('neutral', 'refute', 'drop'):
        fixed = torch.full(h.shape[:-1], key == 'refute', device=h.device)
        for name, z in zip(('hazard', 'source', 'q', 'residual'),
                           model.read(h, fixed, key == 'drop'), strict=True):
            result[key+'_'+name] = z
    return result


def train(out, capture, pin, cache, seg, seed, mode, device):
    require(mode in ARMS and seed in SEEDS, 'registration')
    torch.set_num_threads(2)
    if device == 'cuda':
        require(torch.cuda.device_count() == 1, 'card')
        torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
        torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    raw, geom, ids = inputs(capture, pin, cache)
    x = physical(seg, ids)
    reply = torch.as_tensor(x['refuted'], device=device).reshape(336, 3, 9)
    proof = torch.as_tensor(x['counts'] > 0, device=device).reshape(336, 3, 9)
    geom = geom.to(device)
    fits, pred = {}, {}
    for k in range(6):
        tr, te = [np.flatnonzero(np.repeat(mask, 2)) for mask in
                  (s.chosen.old.FOLD != k, s.chosen.old.FOLD == k)]
        require(len(tr) == 280 and len(te) == 56 and np.all(tr[::2]+1 == tr[1::2]), 'split')
        torch.manual_seed(seed)
        model = net.Reader(mode).double().to(device)
        a = raw[tr].to(device=device, dtype=torch.double)
        stat = stats(a, geom[tr])
        args = normalize(a, geom[tr], stat)
        del a
        losses = fit(model, (*args, reply[tr], proof[tr]), seed)
        del args
        dest = out/f'fold{k}.pt'
        with dest.open('xb') as fd:
            torch.save(dict(mode=mode, seed=seed, fold=k, epochs=EPOCHS,
                            stats=stat, model=model.state_dict()), fd)
        copied, ck = reload(dest, device)
        require(all(torch.equal(a,b) for a,b in zip(model.parameters(), copied.parameters())),
                'reload discrepancy')
        args = normalize(raw[te].to(device=device, dtype=torch.double), geom[te], ck['stats'])
        for name, tensor in forecast(copied, *args).items():
            if name not in pred:
                pred[name] = np.full((336, *tensor.shape[1:]), np.nan)
            pred[name][te] = tensor.cpu().numpy()
        del args
        peak = torch.cuda.max_memory_reserved() if device == 'cuda' else None
        allocated = torch.cuda.max_memory_allocated() if device == 'cuda' else None
        fits[str(k)] = dict(losses=losses, weights=digest(dest), held=(te[::2]//2).tolist(),
                            peak_reserved=peak, peak_allocated=allocated,
                            parameters=sum(p.numel() for p in copied.parameters()))
        print(mode, seed, k, round(time.monotonic()-start, 2), allocated, peak, flush=True)
    require(all(np.isfinite(v).all() for v in pred.values()), 'incomplete fold')
    print('sealed', dump(out/'done.json', dict(
        capture=pin, cache=s.CACHE, seg=SEG, script=digest(__file__), module=digest(net.__file__),
        mode=mode, seed=seed, epochs=EPOCHS, fits=dump(out/'fits.json', fits),
        predictions=s.chosen.d.seal(out/'predictions.npz', pred))), flush=True)


if __name__ == '__main__':
    out, capture, pin, cache, seg, seed, mode, device = sys.argv[1:]
    train(Path(out), Path(capture), pin, Path(cache), Path(seg), int(seed), mode, device)
