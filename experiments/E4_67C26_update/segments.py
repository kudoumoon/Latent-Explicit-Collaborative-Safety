"""Prefix-causal competing first supports on the existing C5 reply bank."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C25_response import fit, chosen, rays
from wms.safemove import require
from . import depend, score

PIN = score.OLD['c25c1']
CACHE = score.OLD['c25bank1']
SEED = 2601
EPOCHS = 24


def first(support):
    return support & ~F.pad(support[:, :-1], (0, 0, 1, 0))


class Prefix(nn.Module):
    """Inputs [side-history, prefix, 9, 34]. Axis 2 in output is no reply then miss 0..8."""
    def __init__(self, segmented):
        super().__init__()
        self.segmented = segmented
        self.code = nn.Sequential(nn.Linear(68, 24), nn.SiLU(), nn.Linear(24, 16))
        self.reply = nn.Sequential(nn.Linear(50, 24), nn.SiLU(), nn.Linear(24, 16))
        self.local = nn.Linear(16, 1)
        self.global_score = nn.Linear(16, 1)

    def forward(self, bank, refute, ablate='none'):
        n, lengths, width, _ = bank.shape
        diff = bank-F.pad(bank[:, :-1], (0, 0, 0, 0, 1, 0)) if self.segmented else bank
        h = self.code(torch.cat((bank, diff), -1))
        src = h.unsqueeze(-3).expand(-1, -1, width, -1, -1)
        seen = src.transpose(-2, -3)
        state = refute.to(bank.dtype) if ablate != 'blind' else torch.zeros_like(refute, dtype=bank.dtype)
        evidence = torch.stack((state, 1-state), -1).unsqueeze(-2).expand(-1, -1, -1, width, -1)
        if ablate == 'drop':
            post = src
        else:
            post = src+self.reply(torch.cat((src, seen, src*seen, evidence), -1))
        codes = torch.cat((h.unsqueeze(2), post), 2)
        legal = ~F.pad(torch.eye(width, dtype=torch.bool, device=h.device), (0, 0, 1, 0))
        source = self.local(codes).squeeze(-1).masked_fill(~legal, -1e4)
        centered = (codes*legal[..., None]).sum(-2)/legal.sum(-1)[:, None]
        global_score = self.global_score(centered).squeeze(-1)
        local = source.logsumexp(-1)-math.log(width)
        hazard = torch.logaddexp(global_score, local)
        if self.segmented:
            risk = hazard.logcumsumexp(1)
            site = source.logcumsumexp(1)
        else:
            risk, site = hazard, source
        return risk, site, source, global_score


def loss(model, bank, refute, support):
    risk, site, part, _ = model(bank, refute)
    use = F.pad(~support, (1, 0), value=True)
    active = ~F.pad(torch.eye(9, dtype=torch.bool), (0, 0, 1, 0))
    truth = first(support) if model.segmented else support
    y = support.any(-1, keepdim=True).double()
    bce = F.softplus(risk)-risk*y
    local = ((F.softplus(part)-part*truth.unsqueeze(2))*active).sum(-1)/active.sum(-1)
    # Posterior mass on all valid supporting locations. No single-source target.
    mass = site.logsumexp(-1)-site.masked_fill(~support.unsqueeze(2), -1e4).logsumexp(-1)
    total = bce+local+.12*mass*y
    post = use[..., 1:]
    cost = (total[..., 1:]*post).sum(-1)/post.sum(-1).clamp_min(1)
    return total[..., 0].mean() + (cost.sum()/post.any(-1).sum().clamp_min(1))


def feedback(base, ids, counts):
    """Physical response table. Only lookup for that queried tile may enter a miss branch."""
    panel = chosen.d.Archive(base, 'panel')
    refute = np.empty_like(counts, bool)
    for i in range(len(ids)):
        key = f'{i:03d}.npz'
        pose, = [panel.numeric('numeric/'+key, ('rgb', 'camera_cv', 'K_rgb', 't_s'))['camera_cv']]
        obs = panel.numeric(key, ('dep', 'old', 'axes', 'loc'))
        fresh = panel.numeric('new'+key, ('fresh',))['fresh']
        require(np.array_equal(pose[4], pose[8]), 'same ray')
        for s, j, a in np.ndindex(2, 3, 9):
            row = rays.compare(obs['old'], fresh, ids[i,s,a], pose[8], obs['axes'][s],
                               chosen.d.LENGTHS[j])
            require(row['fresh'] == counts[i,s,j,a], 'measured count')
            refute[i,s,j,a] = row['state'] == 'LOCAL_REFUTATION'
    return refute


def reshape(a):
    return a.reshape(-1, 3, 9)


@torch.no_grad()
def embed(backbone, data):
    r, q, state = backbone(**data)
    z = torch.cat((state, q[..., None], r[..., None, None].expand_as(q[..., None])), -1)
    return z.reshape(-1, 3, 9, 34)


def restore(path):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    m = Prefix(obj['segmented']).double()
    m.load_state_dict(obj['model'])
    return m.eval()


def learn(path, segmented, bank, refute, support):
    torch.manual_seed(SEED)
    model = Prefix(segmented).double()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    logs = []
    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        vals = []
        order = rng.permutation(len(bank)//2)
        for i in range(0, len(order), 20):
            key = (2*order[i:i+20, None]+np.arange(2)).ravel()
            opt.zero_grad(set_to_none=True)
            cost = loss(model, bank[key], refute[key], support[key])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            vals.append(float(cost.detach()))
        require(np.isfinite(vals).all(), 'invalid loss')
        logs.append(float(np.mean(vals)))
    with path.open('xb') as fh:
        torch.save(dict(model=model.state_dict(), segmented=segmented, seed=SEED, epochs=EPOCHS), fh)
    copied = restore(path)
    require(all(torch.equal(a,b) for a,b in zip(model.parameters(), copied.parameters())), 'reload')
    return copied, dict(weights=digest(path), losses=logs, seed=SEED, epochs=EPOCHS,
                        parameters=sum(p.numel() for p in model.parameters()))


def main(out, base, cache, earlier):
    torch.set_num_threads(2)
    x, meta = fit.observations(cache, CACHE)
    ids, raw = fit.cf.b.select(cache/'panel.npz', meta['panel'], ('ids','counts'))
    counts = raw.swapaxes(-1,-2).copy()
    require((np.diff(counts.astype(int), axis=2) >= 0).all(), 'nested prefix')
    flags = feedback(base, ids, counts)
    require(not np.any(flags & (counts > 0)), 'refutation with current proof')
    reply_pin = chosen.d.seal(out/'physical.npz', dict(ids=ids, counts=counts, refuted=flags))
    truth = reshape(torch.from_numpy(counts > 0))
    feedbacks = reshape(torch.from_numpy(flags))
    preds, training = {}, {}
    for k in range(6):
        backbone = depend.model(earlier, PIN, fit.restore, 'early'+str(k))
        bank = embed(backbone, fit.train.batch(x, np.arange(168), 'cpu'))
        train = np.flatnonzero(np.repeat(chosen.old.FOLD != k, 2))
        held = np.flatnonzero(np.repeat(chosen.old.FOLD == k, 2))
        require(len(train) == 280 and len(held) == 56 and (train[::2]+1 == train[1::2]).all(),
                'family split')
        for tag in ('whole', 'prefix'):
            key = tag+str(k)
            model, training[key] = learn(out/(key+'.pt'), tag == 'prefix', bank[train],
                                         feedbacks[train], truth[train])
            with torch.no_grad():
                for mode in (('none', 'blind', 'drop') if tag == 'prefix' else ('none',)):
                    # Predict BOTH possible verified-negative branches. No held reply is read here.
                    for negative in (0, 1):
                        state = torch.full(bank[held].shape[:-1], bool(negative))
                        batch = model(bank[held], state, mode)
                        for name, tensor in zip(('risk','site','source','global'), batch):
                            field = f'{tag}_{mode}_{negative}_{name}'
                            if field not in preds:
                                preds[field] = np.full((336,*tensor.shape[1:]), np.nan)
                            preds[field][held] = tensor.numpy()
        print('fold', k, 'trained and reloaded', flush=True)
    require(all(np.isfinite(a).all() for a in preds.values()), 'incomplete fold')
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), weights=PIN, cache=CACHE,
          physical=reply_pin, fits=dump(out/'fits.json', training),
          predictions=chosen.d.seal(out/'predictions.npz', preds))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
