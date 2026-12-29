"""F3 G4. Learn a small physical correspondence scorer on each training fold only."""
import sys
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.learn import arrays, sha, check, hidden, fold_ids
from .links import inputs, setup
from .transport import REF, TAPS, N

RADIUS = 7
K = (2*RADIUS+1)**2
DIM = 11


def window(device):
    grid = torch.arange(N, device=device)
    y, x = grid // 52, grid % 52
    off = torch.arange(-RADIUS, RADIUS+1, device=device)
    dy, dx = torch.meshgrid(off, off, indexing='ij')
    v, u = y[:, None]+dy.ravel(), x[:, None]+dx.ravel()
    addr = v*52+u
    valid = (v >= 0) & (v < 30) & (u >= 0) & (u < 52)
    return addr.masked_fill(~valid, -1), dx.ravel().float(), dy.ravel().float()


def make_edges(h, z, valid, addr, dx, dy):
    """No scoring assets. Per layer appearance and measured local displacement only."""
    all_x, masks = [], []
    index = addr.clamp_min(0)
    src = torch.arange(N, device=h.device)[:, None]
    v = h.view(5, N, 3, -1)
    v = F.normalize(v-v.mean(1, keepdim=True), dim=-1)
    for t, ref in enumerate(REF):
        ok = valid[t, :, None] & valid[ref, index] & (addr >= 0)
        a, b = z[t, :, None], z[ref, index]
        log = (b.clamp_min(.001)/a.clamp_min(.001)).log().clamp(-2., 2.)
        change_a = (a-z[ref, :, None]).abs().clamp_max(1.)
        change_b = (b-z[t, index]).abs().clamp_max(1.)
        cos = [(v[t, :, j] @ v[ref, :, j].T)[src, index] for j in range(3)]
        diff = torch.stack([x.expand_as(b) for x in
                            ((dx.abs()+dy.abs()) == 0, dx.abs()/7, dy.abs()/7,
                             (dx*dx+dy*dy).sqrt()/7, log, log.abs(), change_a,
                             change_b, *cos)], -1)
        all_x.append(diff.masked_fill(~ok.unsqueeze(-1), 0.))
        masks.append(ok)
    return torch.stack(all_x), torch.stack(masks)


def labels(answer, addr, valid):
    # An unverified source is excluded externally. The null class is reserved for
    # a verified source which no candidate cell can represent.
    at = (addr == answer.unsqueeze(-1)) & valid
    return torch.where(at.any(-1), at.long().argmax(-1), K)


class Pair(nn.Module):
    def __init__(self, appearance):
        super().__init__()
        self.appearance = appearance
        self.net = nn.Sequential(nn.Linear(DIM, 16), nn.SiLU(), nn.Linear(16, 1))
        self.null = nn.Parameter(torch.zeros(()))

    def forward(self, x, ok):
        if not self.appearance:
            x = torch.cat((x[..., :-3], torch.zeros_like(x[..., -3:])), -1)
        edge = self.net(x).squeeze(-1).masked_fill(~ok, -1.e4)
        return torch.cat((edge, self.null.expand(*edge.shape[:-1], 1)), -1)


def select(logits, addr, valid):
    pdf = logits.softmax(-1)
    rank = pdf[:, :K].argsort(dim=-1, descending=True, stable=True)[:, :4]
    weights = pdf.gather(1, rank)*valid.gather(1, rank)
    # The abstention probability remains outside the retained top four.
    ids = addr.gather(1, rank).masked_fill(weights == 0, -1).int()
    return ids, weights


def score(index, weight, answer, parents):
    idx = torch.as_tensor(parents, device=answer.device)
    dest, guess, mass = answer[idx], index[idx], weight[idx]
    src = torch.arange(N, device=dest.device).view(1, 1, -1)
    delta = torch.maximum((src//52-dest//52).abs(), (src%52-dest%52).abs())
    known = dest >= 0
    good = (guess == dest[..., None]) & known[..., None]
    result = {}
    for key, mask in dict(all=known, same=known & (delta == 0),
                          near=known & (delta > 0) & (delta <= 3),
                          far=known & (delta > 3)).items():
        result[key] = dict(n=int(mask.sum()), first=int((good[..., 0] & mask).sum()),
                           four=int((good.any(-1) & mask).sum()),
                           correct_mass=float((mass.double()*good*mask[..., None]).sum()),
                           mass=float((mass.double()*mask[..., None]).sum()))
    return result


def predict(net, inputs, ok, addr):
    ids, w = [], []
    with torch.no_grad():
        for x, valid in zip(inputs.split(4096), ok.split(4096), strict=True):
            a, b = select(net(x, valid), addr[len(ids)*4096:len(ids)*4096+len(x)], valid)
            ids.append(a)
            w.append(b)
    return torch.cat(ids).view(39, 5, N, 4), torch.cat(w).view(39, 5, N, 4)


def fit(x, ok, answer, addr, train, include_hy):
    torch.manual_seed(6804)
    net = Pair(include_hy).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.025, weight_decay=.01)
    # Restrict labelled rows to the outer train fold before mining any pairs.
    history = torch.as_tensor(train, device=x.device)
    local = (answer[history].flatten() >= 0).nonzero().flatten()
    stride = N*5
    rows = history[local//stride]*stride + local%stride
    target = labels(answer.flatten()[rows], addr[rows], ok[rows])
    rng = np.random.default_rng(6804)
    trace = []
    for _ in range(12):
        epoch = []
        for indices in np.array_split(rng.permutation(len(rows)), 16):
            sub = rows[indices]
            pred = net(x[sub], ok[sub])
            obj = F.cross_entropy(pred, target[indices])
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            epoch.append(obj.detach())
        trace.append(float(torch.stack(epoch).mean()))
    return net.eval(), trace, int((target == K).sum())


def main(out, prep, capture, truth):
    device = setup()
    info = inputs(prep, capture)
    with np.load(prep/'public.npz') as f:
        z, valid = arrays(f, device)[:2]
    z, valid = z[:, TAPS].flatten(2), valid[:, TAPS].flatten(2)
    pin = sha(truth)
    check(pin == '8ced2a0b2dee29350273e6714b370b01912d966d2f740456e4278fe10866e733', 'verified labels')
    with np.load(truth) as data:
        answer = torch.as_tensor(data['labels'], device=device)
    bank = hidden(capture, info['index'], device)
    addr, dx, dy = window(device)
    feats = [make_edges(h, d, m, addr, dx, dy) for h, d, m in zip(bank, z, valid, strict=True)]
    del bank
    edges = torch.cat([x for x, _ in feats]).view(-1, K, DIM)
    ok = torch.cat([m for _, m in feats]).view(-1, K)
    del feats
    addr = addr.repeat(39*5, 1)
    check(torch.isfinite(edges).all(), 'correspondence features')
    results, files = {}, {}
    for tag in ('nearest', 'geo', 'hy'):
        holdout = torch.empty((39, 5, N, 4), device=device, dtype=torch.int32)
        weight = torch.empty_like(holdout, dtype=torch.float32)
        folds = []
        for fold in range(4):
            train, test = fold_ids(fold)
            if tag == 'nearest':
                if fold == 0:
                    def nearest(x, mask):
                        a = (-7*x[..., 3]).masked_fill(~mask, -1.e4)
                        return F.pad(a, (0, 1), value=-12.)
                    index, w = predict(nearest, edges, ok, addr)
                trace, count = [], None
            else:
                net, trace, count = fit(edges, ok, answer, addr, train, tag == 'hy')
                index, w = predict(net, edges, ok, addr)
                # Seal all rows of the same fold model. Do not use a stitched map for training.
                dest = out/f'{tag}_{fold}.pt'
                with dest.open('xb') as f:
                    torch.save(dict(state=net.state_dict(), train=train.tolist(), test=test.tolist(),
                                    index=index.cpu(), weight=w.cpu(), seed=6804), f)
                files[dest.name] = sha(dest)
            holdout[test], weight[test] = index[test], w[test]
            folds.append(dict(train=score(index, w, answer, train),
                              test=score(index, w, answer, test), null_train=count, loss=trace))
        results[tag] = dict(folds=folds, oof=score(holdout, weight, answer, np.arange(39)),
                            parents=[score(holdout, weight, answer, np.arange(i, i+3))
                                     for i in range(0, 39, 3)])
        check(results[tag]['oof']['all']['n'] == 19230, 'source coverage')
        print(tag, results[tag]['oof'], flush=True)
    with (out/'done.json').open('x') as f:
        json.dump(dict(results=results, files=files, public=info['public'], truth=pin,
                       capture=sha(capture/'done.json'), peak=torch.cuda.max_memory_allocated()),
                  f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
