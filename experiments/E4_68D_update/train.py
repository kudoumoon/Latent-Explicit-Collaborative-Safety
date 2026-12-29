"""D1. Movement-conditioned two-slot comparisons and diagonal, paid-only feedback."""
from pathlib import Path
import math
import sys
import time

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68C_future import train as c
from wms.safemove import require

a, b = c.a, c.b
ARMS = ('mean', 'relation', 'unpaired', 'unordered', 'recent', 'past',
        'geometry', 'scramble', 'blind')


def teacher(proof, gap, tr, arm, seed):
    values, moved = c.targets(proof, gap, tr, arm == 'scramble', seed)
    if arm != 'mean':
        return values, moved
    # Conditional expectation of C's permutation. No hold-family moment is used.
    p = proof[tr]
    before = values[..., 2].copy()
    for j in range(2):
        cells = (8*(tr[:, None] % 2)+4*p[:, -1]+2*(p[:, j+1] & ~p[:, j])+p[:, j+1])
        for k in np.unique(cells):
            same = cells == k
            values[:, j, :, 2][same] = before[:, j][same].mean()
    return values, int((values[..., 2] != before).sum())


def slots(x, arm):
    if arm in ('past', 'recent'):
        t = 0 if arm == 'past' else 1
        return x[..., t:t+1, :, :].expand_as(x)
    return x


class Reader(b.Reader):
    def __init__(self, target, dim=2048):
        super().__init__('split', dim)
        self.target = target
        if target != 'mean':
            self.condition = torch.nn.Linear(16, 24, bias=False)
            self.distance = torch.nn.Linear(1, 20, bias=False)

    def observe(self, raw, geo):
        if self.target == 'mean':
            return super().observe(raw, geo)
        anchor = self.anchor(geo)
        # Query each layer and time relation before tanh, before pooling over subcells.
        gain = 1 + self.condition(anchor).tanh().unflatten(-1, (2, 12))
        if self.target == 'geometry':
            raw = torch.zeros_like(raw)
        features = []
        for i, projection in enumerate(self.layer):
            old, new = projection(raw[..., i, :]).unbind(-2)
            change = (new-old)/math.sqrt(2.)
            if self.target == 'unordered':
                change = change.abs()
            modes = torch.stack(((new+old)/math.sqrt(2.), change), -2)
            common, change = (modes[:, None]*gain.unsqueeze(-3)).tanh().unbind(-2)
            features.extend((common, change))
        u, v, w, z = features
        offset = self.offsets.expand(*u.shape[:-1], 2)
        token = self.content(torch.cat((u, v, w, z, u*w, v*z, u*z, v*w, offset), -1))
        query = self.probe(anchor).unsqueeze(-2)
        weights = ((token*query).sum(-1)/math.sqrt(24.)).softmax(-1)
        value = (token*weights[..., None]).sum(-2)*(1+query.squeeze(-2).tanh())
        local = self.encode(torch.cat((anchor, value), -1))
        # Each counterfactual reply will re-form this interaction without the failed site.
        return local

    def aggregate(self, h, refute, drop=False, distance=None):
        if self.target == 'mean':
            return super().aggregate(h, refute, drop=drop)
        if drop:
            raise ValueError('use the prior, not a fabricated missing observation')
        # axes [direction, prefix, paid alternative, candidate source, feature]
        weight = (h @ h.transpose(-1, -2)/math.sqrt(20.)).unsqueeze(-3)
        weight = weight.masked_fill(~self.legal[:, None, :], -torch.inf).softmax(-1)
        context = weight @ h.unsqueeze(-3)
        x = h.unsqueeze(-3).expand_as(context)
        z = x+self.exchange(torch.cat((x, context, x*context), -1))
        rest = z[..., 1:, :, :]
        paid = h.unsqueeze(-2).expand_as(rest)
        flags = torch.stack((refute, ~refute), -1).to(h).unsqueeze(-2).expand(*paid.shape[:-1], 2)
        delta = self.write(torch.cat((rest, paid, paid*rest, flags), -1))
        if distance is not None and self.target != 'blind':
            # No reduction across counterfactual alternatives. Only the chosen tile is visible.
            delta = delta + self.distance(distance[..., None]).unsqueeze(-2)
        z = torch.cat((z[..., :1, :, :], rest+delta), -3)
        masked = ~self.legal
        source = self.source(z).squeeze(-1).masked_fill(masked, -1e4)
        q = self.conditional(z).squeeze(-1).masked_fill(masked, -1e4)
        group = (z*self.legal[..., None]).sum(-2)/self.legal.sum(-1)[:, None]
        return self.event(group).squeeze(-1), source, q


def contrast(estimate, target, same):
    # Differenced residuals include unchanged regions. No reference or class at inference.
    error = (estimate-target.to(estimate)).flatten(1)
    cost = (error[:, None]-error[None, :]).square().mean(-1)
    return (cost*same).sum()/same.sum().clamp_min(1)


def loss(model, raw, geom, refute, proof, danger, target, distance, group):
    if model.target == 'mean':
        return c.loss(model, raw, geom, refute, proof, danger, target)
    h = model.observe(raw, geom)
    logits, part, q = model.aggregate(h, refute, distance=distance)
    y = danger.unsqueeze(-1)
    site = part.logcumsumexp(1)
    local = a.net.bce(part, a.net.first(proof).unsqueeze(2))
    cond = a.net.bce(q, proof.unsqueeze(2))
    term = ((local+cond*y[..., None])*model.legal).sum(-1)/model.legal.sum(-1)
    mass = site.logsumexp(-1)-site.masked_fill(~proof.unsqueeze(2), -1e4).logsumexp(-1)
    total = b.hazard_loss(logits, y, False)+term+.15*proof.any(-1, keepdim=True)*mass
    use = ~proof
    post = (total[..., 1:]*use).sum(-1)/use.sum(-1).clamp_min(1)
    ans = total[..., 0].mean()+post.sum()/use.any(-1).sum().clamp_min(1)
    future = model.future(h)[:, :-1]
    ans = ans+.6*a.net.bce(future, target).mean()
    if model.target == 'unpaired':
        return ans
    matched = (group[None, :] == group[:, None]).triu(diagonal=1)
    changed = contrast(logits[..., 0].logcumsumexp(1).sigmoid(), danger, matched)
    changed += contrast(part[..., 0, :].sigmoid(), a.net.first(proof), matched)
    changed += contrast(future.sigmoid(), target, matched)
    return ans + changed/3


@torch.no_grad()
def replay(model, raw, geo, margin):
    first = b.forecast(model, raw, geo)
    if model.target == 'mean':
        return first
    h = model.observe(raw, geo)
    for key in ('neutral', 'refute'):
        status = torch.full(h.shape[:-1], key == 'refute', device=h.device)
        result = model.aggregate(h, status, distance=margin)
        for label, z in zip(('event', 'source', 'q'), result):
            name = key+'_'+label
            require(torch.equal(first[name][:, :, 0], z[:, :, 0]), 'reply reached prior')
            first['paid_'+name] = z
    return first


def optimize(model, args, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(a.EPOCHS):
        order = rng.permutation(len(args[0])//2)
        vals = []
        for start in range(0, len(order), 20):
            ix = (2*order[start:start+20, None]+np.arange(2)).ravel()
            opt.zero_grad(set_to_none=True)
            value = loss(model, *(x[ix] for x in args))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            vals.append(value.detach())
        trace.append(float(torch.stack(vals).mean()))
    return trace


def reload(path, device='cpu'):
    ck = torch.load(path, weights_only=True, map_location=device)
    model = Reader(ck['arm'], ck['dim']).double().to(device)
    model.load_state_dict(ck['model'])
    return model.eval(), ck


def main(out, base, bank, seg, labels, prep, pin, seed, arms):
    require(torch.cuda.device_count() == 1 and seed in a.SEEDS, 'training context')
    require(arms and set(arms) <= set(ARMS) and len(set(arms)) == len(arms), 'arms')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    raw, geom, ids = b.observations(base, bank)
    x = a.physical(seg, ids)
    y = b.supplemental(labels, ids)
    gap = c.teacher(prep, pin, ids, x['counts'])
    proof = (x['counts'] > 0).reshape(336, 3, 9)
    geom = geom.cuda()
    data = tuple(torch.as_tensor(v, device='cuda').reshape(336, *v.shape[2:]) for v in
                 (x['refuted'], x['counts'] > 0, y['truth'] == 'PENETRATION'))
    fits, files = {}, {}
    for arm in arms:
        sensor = slots(raw, arm)
        pred = {}
        for k in range(6):
            split = np.repeat(a.s.chosen.old.FOLD, 2)
            tr, te = np.flatnonzero(split != k), np.flatnonzero(split == k)
            require(len(tr) == 280 and len(te) == 56 and (tr[::2]+1 == tr[1::2]).all(), 'fold')
            require(torch.equal(data[1][tr].any(-1), data[2][tr]), 'C5 training support')
            aux, moved = teacher(proof, gap, tr, arm, seed)
            group = torch.as_tensor((tr//14)*2+tr%2, device='cuda')
            margin = torch.tensor(np.arctan(gap/c.RADIUS)*2/math.pi, dtype=torch.double, device='cuda')
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            model = Reader(arm, sensor.shape[-1]).double().cuda()
            h = sensor[tr].to(device='cuda', dtype=torch.double)
            stats = a.stats(h, geom[tr])
            args = a.normalize(h, geom[tr], stats)
            del h
            losses = optimize(model, (*args, *(v[tr] for v in data), torch.from_numpy(aux).cuda(),
                                      margin[tr], group), seed)
            del args
            key = arm+str(k)
            path = out/(key+'.pt')
            with path.open('xb') as fd:
                torch.save(dict(arm=arm, seed=seed, fold=k, epochs=a.EPOCHS, stats=stats,
                                dim=sensor.shape[-1], model=model.state_dict()), fd)
            cp, ck = reload(path, 'cuda')
            require(all(torch.equal(x, y) for x, y in zip(model.parameters(), cp.parameters())),
                    'checkpoint mismatch')
            args = a.normalize(sensor[te].to(device='cuda', dtype=torch.double), geom[te], ck['stats'])
            for name, t in replay(cp, *args, margin[te]).items():
                if name not in pred:
                    pred[name] = np.full((336, *t.shape[1:]), np.nan)
                pred[name][te] = t.cpu().numpy()
            del args
            fits[key] = dict(losses=losses, weights=digest(path), held=(te[::2]//2).tolist(),
                             changed=moved, auxiliary_cells=aux[..., 2].size,
                             peak_reserved=torch.cuda.max_memory_reserved(),
                             peak_allocated=torch.cuda.max_memory_allocated(),
                             parameters=sum(p.numel() for p in cp.parameters()))
            print(seed, arm, k, round(time.monotonic()-start, 1), flush=True)
        require(all(np.isfinite(v).all() for v in pred.values()), 'missing prediction')
        files[arm+'.npz'] = b.replay.d.seal(out/(arm+'.npz'), pred)
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), parent=digest(c.__file__),
          module=digest(a.net.__file__), reader=digest(b.__file__), capture=b.prior(base, 'a68capture3')[1],
          cache=a.s.CACHE, seg=a.SEG, labels=b.replay.m.PIN, teacher=pin, seed=seed, epochs=a.EPOCHS,
          arms=arms, fits=dump(out/'fits.json', fits), files=files)), flush=True)


if __name__ == '__main__':
    out, base, bank, seg, labels, prep, pin, seed, *arms = sys.argv[1:]
    main(*map(Path, (out, base, bank, seg, labels, prep)), pin, int(seed), arms)
