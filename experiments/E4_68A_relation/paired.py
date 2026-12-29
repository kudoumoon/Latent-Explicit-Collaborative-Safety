"""E4.68-A2. Matched signed prediction against an equal-exposure pointwise score."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_67C11_value.intake import dump, digest
from wms.safemove import require
from . import train as t


def errors(model, raw, geo, proof):
    h = model.observe(raw, geo)
    local = model.source(h).squeeze(-1)
    global_score = model.event(h.mean(-2)).squeeze(-1)
    hazard = torch.logaddexp(global_score, local.logsumexp(-1)-np.log(9))
    p = hazard.logcumsumexp(1).sigmoid()
    tile = local.logcumsumexp(1).sigmoid()
    return p-proof.any(-1).double(), tile-proof.double()


def cost(error, paired):
    """Paired minus marginal has a single cross term -2 e_current e_reference."""
    x, y = error.chunk(2)
    if paired:
        return (x-y).square().mean()
    return (x.square()+y.square()).mean()


def optimize(model, args, seed, paired):
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(t.EPOCHS):
        order = rng.permutation(140)
        losses = []
        for start in range(0, 140, 20):
            ix = (2*order[start:start+20, None]+np.arange(2)).ravel()
            # Same physical layout and orientation. Local index 0 is the static sibling.
            static = ix//14*14+ix%2
            opt.zero_grad(set_to_none=True)
            base = t.net.loss(model, *(a[ix] for a in args))
            joined = np.concatenate([ix, static])
            event, site = errors(model, args[0][joined], args[1][joined], args[3][joined])
            loss = base+cost(event, paired)+cost(site, paired)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        trace.append(float(torch.stack(losses).mean()))
    return trace


def main(out, capture, pin, cache, seg, seed, mode, device):
    require(mode in ('delta', 'marginal') and seed in t.SEEDS, 'A2')
    torch.set_num_threads(2)
    require(device == 'cuda' and torch.cuda.device_count() == 1, 'one GPU')
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    raw, geom, ids = t.inputs(capture, pin, cache)
    x = t.physical(seg, ids)
    require(np.array_equal(ids, ids[np.arange(168)//7*7]) and
            torch.equal(geom[..., -2:], geom[torch.arange(336)//14*14+torch.arange(336)%2, ..., -2:]),
            'paired alignment')
    reply = torch.as_tensor(x['refuted'], device=device).reshape(336, 3, 9)
    proof = torch.as_tensor(x['counts'] > 0, device=device).reshape(336, 3, 9)
    geom = geom.to(device)
    fits, pred = {}, {}
    for k in range(6):
        split = np.repeat(t.s.chosen.old.FOLD, 2)
        tr, te = np.flatnonzero(split != k), np.flatnonzero(split == k)
        require(np.array_equal(tr.reshape(20, 14)%14, np.tile(np.arange(14), (20, 1))),
                'whole layouts only')
        torch.manual_seed(seed)
        model = t.net.Reader('both').double().to(device)
        a = raw[tr].to(device=device, dtype=torch.double)
        stat = t.stats(a, geom[tr])
        args = t.normalize(a, geom[tr], stat)
        del a
        losses = optimize(model, (*args, reply[tr], proof[tr]), seed, mode == 'delta')
        del args
        path = out/f'fold{k}.pt'
        with path.open('xb') as fd:
            torch.save(dict(mode='both', objective=mode, seed=seed, fold=k, epochs=t.EPOCHS,
                            stats=stat, model=model.state_dict()), fd)
        copied, ck = t.reload(path, device)
        require(ck['objective'] == mode and all(torch.equal(x, y) for x, y in
                zip(model.parameters(), copied.parameters())), 'A2 reload')
        test = t.normalize(raw[te].to(device=device, dtype=torch.double), geom[te], ck['stats'])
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
        capture=pin, cache=t.s.CACHE, seg=t.SEG, script=digest(t.__file__), objective=digest(__file__),
        module=digest(t.net.__file__), mode=mode, seed=seed, epochs=t.EPOCHS,
        fits=dump(out/'fits.json', fits), predictions=t.s.chosen.d.seal(out/'predictions.npz', pred))))


if __name__ == '__main__':
    out, capture, pin, cache, seg, seed, mode, device = sys.argv[1:]
    main(Path(out), Path(capture), pin, Path(cache), Path(seg), int(seed), mode, device)
