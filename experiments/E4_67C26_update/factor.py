"""C26-A. C25-matched training, adding only C24 set likelihood on available positives."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C25_response import fit
from experiments.E4_67C25_response.network import Response, comparisons, mean_where, posterior
from wms.safemove import require

train, cf, EPOCHS = fit.train, fit.cf, fit.EPOCHS
ARMS = ('early', 'late', 'stride')


class Factor(Response):
    def __init__(self, streams, channels, geometry, mode):
        super().__init__(streams, channels, geometry, 'early' if mode == 'stride' else mode)
        self.strided = mode == 'stride'

    def project(self, x, index, coefficients):
        """Compute W diag(g) x or diag(g) W x without copying all 2048 channels per action."""
        bank = torch.arange(len(x), device=x.device)[:, None, None]
        parts = []
        for j, layer in enumerate(self.projection):
            v = x[:, :, j]
            w = layer.weight
            base = F.linear(v, w)[bank, index]
            if self.mode == 'early':
                # g = 1 + alpha @ U. Grouped modulation commutes with gathering, not with W.
                copies = v.shape[-1]//self.width
                u = (self.basis[j].repeat(1, copies) if self.strided else
                     self.basis[j].repeat_interleave(copies, dim=1))
                kernels = (u[:, None, :]*w[None]).flatten(0, 1)
                interaction = F.linear(v, kernels).unflatten(-1, (-1, self.width))
                delta = (interaction[bank, index]*coefficients[..., None]).sum(-2)
            else:
                delta = base*(coefficients @ self.basis[j])
            parts.append(base+delta+layer.bias)
        return torch.cat(parts+[b-a for a, b in zip(parts, parts[1:])], -1)


def set_loss(score, proof, valid):
    yes = proof & valid
    total = score.masked_fill(~valid, -1e6).logsumexp(-1)
    support = score.masked_fill(~yes, -1e6).logsumexp(-1)
    return mean_where(total-support, yes.any(-1))


def objective(model, inputs, y, proof, size, draw, weight=.12):
    r, q, state = model(**inputs)
    eligible = y >= 0
    valid = inputs['mask'] & eligible[..., None]
    risk = mean_where(F.softplus(r)-y*r, eligible)
    within, across, pair = comparisons(r, y, inputs['moves'], size)
    danger = y == 1
    # Each address is a binary event. Multiple proofs can hold at the same time.
    def supervision(z, mask):
        losses = F.softplus(z)-proof*z
        return mean_where((losses*mask).sum(-1)/mask.sum(-1).clamp_min(1),
                          mask.any(-1) & danger)
    first = supervision(q, valid)
    with torch.no_grad():
        policy = q if draw is None else draw
        pick = policy.masked_fill(~valid, -torch.inf).argmax(-1, keepdim=True)
        seen = torch.zeros_like(valid).scatter_(-1, pick, True) & valid
        missed = seen & ~(seen & proof).any(-1, keepdim=True)
        need = missed.any(-1)
    next_q = model.conditional(q, state, missed)
    second = supervision(next_q, valid & ~seen & need[..., None])
    updated = posterior(r, q.gather(-1, pick).squeeze(-1).detach())
    after = mean_where(F.softplus(updated)-y*updated, need)
    total = risk+.15*(within+across+pair)+.5*(first+second)+.25*after
    mass = .5*(set_loss(q, proof, valid)+set_loss(next_q, proof, valid & ~seen & need[..., None]))
    total = total+weight*mass
    terms = torch.stack((risk, within, across, pair, first, second, after, mass)).detach()
    counts = torch.stack((danger.sum(), (need & danger).sum(), need.sum()))
    return total, terms, counts


def restore(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = Factor(**ckpt['config']).double()
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def learn(path, x, y, truth, groups, mode, device, batch_size, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = np.random.default_rng(seed+1)
    rows = groups.ravel()
    require(len(np.unique(rows)) == len(rows) and np.isin(y[rows], [-1, 0, 1]).all()
            and truth.dtype == bool and truth[rows].shape == x['mask'][rows].shape
            and not truth[rows][y[rows] == 0].any() and x['mask'][rows].all()
            and (x['moves'][groups] == x['moves'][groups[:, :1]]).all(), 'training support')
    cfg = dict(streams=x['h'].shape[-2], channels=x['h'].shape[-1],
               geometry=x['geo'].shape[-1], mode=mode)
    model = Factor(**cfg).double().to(device)
    mu, scale = train.statistics(x, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    trace, counts = [], []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        order = rng.permutation(groups)
        losses, seen = [], []
        for offset in range(0, len(order), batch_size, seed):
            j = order[offset:offset+batch_size].ravel()
            b = train.batch(x, j, device)
            labels = torch.as_tensor(y[j], dtype=torch.float64, device=device)
            target = torch.as_tensor(truth[j], device=device)
            noise = None if epoch % 2 else torch.from_numpy(sampler.random(target.shape)).to(device)
            opt.zero_grad(set_to_none=True)
            loss, parts, n = objective(model, b, labels, target, groups.shape[1], noise)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.cat([loss.detach()[None], parts, norm[None]]))
            seen.append(n)
        trace.append(torch.stack(losses).mean(0).cpu().tolist())
        counts.append(torch.stack(seen).sum(0).cpu().tolist())
        require(np.isfinite(trace[-1]).all(), 'nonfinite objective')
        if epoch in (0, 5, 11, 17, 23):
            print(path.name, epoch+1, trace[-1], counts[-1], time.monotonic()-start, flush=True)
    with path.open('xb') as file:
        torch.save(dict(config=cfg, model=model.state_dict(), epochs=EPOCHS, seed=seed), file)
    clone = restore(path, device)
    for key, value in model.state_dict().items():
        require(torch.equal(value, clone.state_dict()[key]) and torch.isfinite(value).all().item(),
                'checkpoint')
    return clone, dict(weights=digest(path), losses=trace, danger_missDanger_miss=counts,
                       seconds=time.monotonic()-start, config=cfg, seed=seed, epochs=EPOCHS,
                       parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def main(out, device, seed, *inputs):
    require(seed in (2401, 2402, 2403), 'seed')
    train.settings(device)
    x, y, proof, groups, old = cf.inputs(*map(Path, inputs))
    dev = np.arange(cf.b.N, len(x['h']))
    pred = {k: old[k] for k in ('actions', 'ids')}
    traces = {}
    for arm in ARMS:
        model, traces[arm] = learn(out/(arm+'.pt'), x, y, proof, groups, arm, device, 4, seed)
        results = [fit.propose(model, train.batch(x, rows, device), arm, 'cf')
                   for rows in np.array_split(dev, 15)]
        for key in ('risk', 'idx', 'static', 'after'):
            pred[key+'__'+arm] = np.concatenate([r[key] for r in results])
    require(all(np.isfinite(v).all() for v in pred.values()), 'invalid output')
    meta = dict(script=digest(__file__), seed=seed, inputs=[cf.s.A1, cf.b.tokens.FIELD,
                cf.b.TOKENS, cf.b.MARGIN], predictions=cf.b.save(out, 'predictions', pred),
                training=dump(out/'training.json', traces), memory=train.memory(device))
    print('sealed', dump(out/'done.json', meta), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
