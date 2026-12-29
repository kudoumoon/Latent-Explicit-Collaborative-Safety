"""C5. Predict what a later query will settle, what will remain, and shared credit."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_68D_update import train as d
from wms.safemove import require

a, b, digest, dump = d.a, d.b, d.digest, d.dump
ARMS = ('mix', 'signed', 'unsigned', 'noaux', 'misaligned', 'geometry')


def target(proof, permit, misalign):
    """Targets for a prefix j are computed from a held-back answer at j+1."""
    hits = proof[:, 1:]
    count = hits.sum(-1, keepdim=True)
    remaining = (count > 0) & ~hits
    credit = hits.double()*permit[:, 1:, None]/count.clamp_min(1)
    y = torch.stack([hits.double(), remaining.double(), credit], -1)
    return y.roll(4, dims=2) if misalign else y


class Reader(d.Reader):
    def __init__(self, arm):
        require(arm in ARMS, 'unregistered')
        super().__init__(arm)
        # Convex mixture for each mode, without increasing the width of the D reader.
        self.mix = torch.nn.Parameter(torch.zeros(2, 12))
        self.anchor_mode = arm

    def observe(self, raw, geo):
        anchor = self.anchor(geo)
        gain = 1 + self.condition(anchor).tanh().unflatten(-1, (2, 12))
        if self.anchor_mode == 'geometry':
            raw = torch.zeros_like(raw)
        features = []
        for i, proj in enumerate(self.layer):
            old, new = proj(raw[..., i, :]).unbind(-2)
            delta = (new-old)/math.sqrt(2)
            common = (new+old)/math.sqrt(2)
            if self.anchor_mode == 'unsigned':
                change = delta.abs()
            elif self.anchor_mode == 'signed':
                change = delta
            else:
                change = torch.lerp(delta.abs(), delta, self.mix[i].sigmoid())
            modes = torch.stack((common, change), -2)
            features.extend((modes[:, None]*gain.unsqueeze(-3)).tanh().unbind(-2))
        u, v, w, z = features
        offset = self.offsets.expand(*u.shape[:-1], 2)
        token = self.content(torch.cat((u, v, w, z, u*w, v*z, u*z, v*w, offset), -1))
        query = self.probe(anchor).unsqueeze(-2)
        weights = ((token*query).sum(-1)/math.sqrt(24.)).softmax(-1)
        value = (token*weights[..., None]).sum(-2)*(1+query.squeeze(-2).tanh())
        return self.encode(torch.cat((anchor, value), -1))


def objective(model, raw, geo, refute, proof, danger, permit, group):
    h = model.observe(raw, geo)
    # Site-specific negative replies participate in training. No continuous gap input.
    logits, part, q = model.aggregate(h, refute)
    y = danger.unsqueeze(-1)
    site = part.logcumsumexp(1)
    local = a.net.bce(part, a.net.first(proof).unsqueeze(2))
    cond = a.net.bce(q, proof.unsqueeze(2))
    term = ((local+cond*y[..., None])*model.legal).sum(-1)/model.legal.sum(-1)
    mass = site.logsumexp(-1)-site.masked_fill(~proof.unsqueeze(2), -1e4).logsumexp(-1)
    total = b.hazard_loss(logits, y, False)+term+.15*proof.any(-1, keepdim=True)*mass
    use = ~proof
    post = (total[..., 1:]*use).sum(-1)/use.sum(-1).clamp_min(1)
    primary = total[..., 0].mean()+post.sum()/use.any(-1).sum().clamp_min(1)
    matched = (group[None, :] == group[:, None]).triu(diagonal=1)
    diff = d.contrast(logits[..., 0].logcumsumexp(1).sigmoid(), danger, matched)
    diff += d.contrast(part[..., 0, :].sigmoid(), a.net.first(proof), matched)
    aux = h.new_zeros(())
    if model.target != 'noaux':
        labels = target(proof, permit, model.target == 'misaligned')
        forecast = model.future(h)[:, :-1]
        aux = a.net.bce(forecast, labels).mean()
        diff += d.contrast(forecast.sigmoid(), labels, matched)
    return torch.stack((primary, aux, diff/3))


def optimize(model, args, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(a.EPOCHS):
        order = rng.permutation(len(args[0])//2)
        epoch = []
        for start in range(0, len(order), 20):
            ix = (2*order[start:start+20, None]+np.arange(2)).ravel()
            opt.zero_grad(set_to_none=True)
            terms = objective(model, *(x[ix] for x in args))
            cost = terms[0]+.6*terms[1]+terms[2]
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            epoch.append(torch.cat((cost[None], terms)).detach())
        trace.append(torch.stack(epoch).mean(0).tolist())
    return trace


@torch.no_grad()
def forecast(model, x, g):
    state = model.observe(x, g)
    neutral = torch.zeros(state.shape[:-1], dtype=torch.bool, device=x.device)
    logits, site, q = model.aggregate(state, neutral)
    risk = logits[..., 0].logcumsumexp(1).sigmoid()
    value = model.future(state)[:, :-1].sigmoid()
    out = dict(risk=risk, site=site[..., 0, :].logcumsumexp(1),
               peak=site[..., 0, :].cummax(1).values.sigmoid(),
               conditional=q[..., 0, :].sigmoid())
    if model.target != 'noaux':
        out['forecast'] = value
    # Reverse input slots, never the physical trajectory or its location encoding.
    swapped = model.observe(x.flip(-3), g)
    out['reverse'] = model.aggregate(swapped, neutral)[0][..., 0].logcumsumexp(1).sigmoid()
    if model.target == 'unsigned':
        require(torch.equal(risk, out['reverse']), 'unsigned is not invariant')
    return out


def main(out, root, cache, seg, labels, seed, arms):
    require(torch.cuda.device_count()==1 and seed in a.SEEDS and arms and
            len(set(arms))==len(arms) and set(arms)<=set(ARMS), 'context')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    raw, geo, ids = b.observations(root, cache)
    x = a.physical(seg, ids)
    y = b.supplemental(labels, ids)
    geo = geo.cuda()
    data = tuple(torch.as_tensor(v, device='cuda').reshape(336, *v.shape[2:]) for v in
                 (x['refuted'], x['counts'] > 0, y['truth']=='PENETRATION', y['base']=='PASS'))
    require(data[3].sum().item()==640, 'V3 alignment')
    split = np.repeat(a.s.chosen.old.FOLD,2)
    fits, files = {}, {}
    start = time.monotonic()
    for arm in arms:
        pred = {}
        for k in range(6):
            tr, te = np.flatnonzero(split!=k), np.flatnonzero(split==k)
            require(len(tr)==280 and len(te)==56 and (tr[::2]+1==tr[1::2]).all(), 'fold')
            group = torch.as_tensor((tr//14)*2+tr%2, device='cuda')
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            model = Reader(arm).double().cuda()
            h = raw[tr].to(device='cuda', dtype=torch.double)
            stats = a.stats(h, geo[tr])
            args = a.normalize(h, geo[tr], stats)
            del h
            trace = optimize(model, (*args, *(v[tr] for v in data), group), seed)
            del args
            key = arm+str(k)
            path = out/(key+'.pt')
            with path.open('xb') as f:
                torch.save(dict(arm=arm, seed=seed, fold=k, stats=stats,
                                model=model.state_dict()), f)
            ck = torch.load(path, weights_only=True, map_location='cuda')
            cp = Reader(arm).double().cuda()
            cp.load_state_dict(ck['model'])
            require(all(torch.equal(u,v) for u,v in zip(cp.parameters(), model.parameters())),
                    'weights')
            args = a.normalize(raw[te].to(device='cuda',dtype=torch.double), geo[te], ck['stats'])
            for name, t in forecast(cp.eval(), *args).items():
                if name not in pred:
                    pred[name] = np.full((336,*t.shape[1:]), np.nan)
                pred[name][te] = t.cpu().numpy()
            del args
            fits[key] = dict(losses=trace, weights=digest(path), held=(te[::2]//2).tolist(),
                             alpha=cp.mix.sigmoid().detach().tolist(),
                             peak_reserved=torch.cuda.max_memory_reserved(),
                             peak_allocated=torch.cuda.max_memory_allocated())
            print(arm, k, seed, round(time.monotonic()-start, 2), flush=True)
        require(all(np.isfinite(v).all() for v in pred.values()), 'incomplete')
        files[arm+'.npz'] = b.replay.d.seal(out/(arm+'.npz'), pred)
    print(dump(out/'done.json', dict(script=digest(__file__), reader=digest(d.__file__),
          capture=b.prior(root,'a68capture3')[1], cache=a.s.CACHE, seg=a.SEG,
          labels=b.replay.m.PIN, seed=seed, arms=arms, epochs=a.EPOCHS,
          columns=['total','primary','forecast','contrast'], fits=dump(out/'fits.json',fits),files=files)))


if __name__=='__main__':
    out, root, bank, seg, labels, seed, *arms = sys.argv[1:]
    main(*map(Path,(out,root,bank,seg,labels)), int(seed), arms)
