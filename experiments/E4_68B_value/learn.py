"""E4.68-B. Separate first-event likelihood, allocation of evidence, and write value."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import train as a
from experiments.E4_68A_relation import replay
from wms.safemove import require


ARMS = ('split', 'isolated', 'survival', 'set', 'credit', 'geo', 'geo_credit')
SURVIVAL = ARMS[2:]
PREVIOUS = {r['task']: r for r in csv.DictReader(Path(
    'docs/goal/E4_68A/runs.csv').read_text().splitlines())}


def prior(base, task):
    r = PREVIOUS[task]
    return base/'E4_68A_relation'/r['run'], r['receipt']


def observations(base, bank):
    return a.inputs(*prior(base, 'a68capture3'), bank)


def supplemental(labels, ids):
    stamp = replay.m.check(labels, replay.m.PIN)
    x = replay.m._npz(labels/'private.npz', stamp['private'], ('base','truth','ids','event'))
    require(np.array_equal(ids, x['ids']) and x['truth'].shape == (168, 2, 3)
            and np.isin(x['truth'], replay.d.Y).all(), 'label mapping')
    return x


def pieces(logits):
    # Odds of first entry through prefix j = prod_{k<=j}(1+exp(z_k))-1.
    # Sum increments in odds, avoiding subtraction near zero.
    return logits+F.pad(F.softplus(logits[:, :-1]).cumsum(1), (0, 0, 1, 0))


class Reader(a.net.Reader):
    def __init__(self, arm, dim=2048):
        require(arm in ARMS, 'model arm')
        super().__init__('geometry_only' if arm.startswith('geo') else 'both', dim)
        self.arm = arm

    def aggregate(self, h, refute, drop=False):
        pair = h.unsqueeze(-3).expand(*h.shape[:-2], 9, 9, 20)
        paid = pair.transpose(-3, -2)
        status = torch.stack((refute, ~refute), -1).to(h).unsqueeze(-2).expand(*pair.shape[:-1], 2)
        post = pair if drop else pair+self.write(torch.cat((pair, paid, pair*paid, status), -1))
        z = torch.cat([h.unsqueeze(-3), post], -3)
        site = self.source(z).squeeze(-1).masked_fill(~self.legal, -1e4)
        q = self.conditional(z).squeeze(-1).masked_fill(~self.legal, -1e4)
        if self.arm in ('split', 'isolated', 'survival'):
            group = (z*self.legal[..., None]).sum(-2)/self.legal.sum(-1)[:, None]
        else:
            group = (z*site.softmax(-1).unsqueeze(-1)).sum(-2)
        return self.event(group).squeeze(-1), site, q

    def read(self, h, refute, drop=False):
        logits, site, q = self.aggregate(h, refute, drop)
        increments = pieces(logits) if self.arm in SURVIVAL else logits
        return increments, site, q, logits


def hazard_loss(logits, y, survival):
    if survival:
        active = ~F.pad(y[:, :-1], (0, 0, 1, 0))
        return a.net.bce(logits, y)*active
    return a.net.bce(logits.logcumsumexp(1), y)


def anticipation(future, proof, allowed, scarce):
    terminal = proof[:, -1:].expand_as(proof)
    novel = F.pad(proof[:, 1:] & ~proof[:, :-1], (0, 0, 0, 1))
    sole = terminal & (terminal.sum(-1, keepdim=True) == 1)
    target = torch.stack((terminal, novel, sole), -1)
    cost = a.net.bce(future[:, :-1], target[:, :-1])
    if not scarce:
        return cost.mean()
    end = allowed[:, -1:].expand(-1, 2)
    mask = torch.stack([end, allowed[:, 1:], end], -1).unsqueeze(-2).expand_as(cost)
    # A minibatch with no eligible cell contributes exactly zero auxiliary gradient.
    return (cost*mask).sum()/mask.sum().clamp_min(1)


def objective(model, raw, geom, refute, proof, danger, allowed):
    h = model.observe(raw, geom)
    logits, part, q = model.aggregate(h, refute)
    y = danger.unsqueeze(-1)
    total = hazard_loss(logits, y, model.arm in SURVIVAL)
    if model.arm != 'isolated':
        site = part.logcumsumexp(1)
        local = a.net.bce(part, a.net.first(proof).unsqueeze(2))
        cond = a.net.bce(q, proof.unsqueeze(2))
        term = ((local+cond*y[..., None])*model.legal).sum(-1)/model.legal.sum(-1)
        mass = site.logsumexp(-1)-site.masked_fill(~proof.unsqueeze(2), -1e4).logsumexp(-1)
        total = total+term+.15*proof.any(-1, keepdim=True)*mass
    use = ~proof
    post = (total[..., 1:]*use).sum(-1)/use.sum(-1).clamp_min(1)
    answer = total[..., 0].mean()+post.sum()/use.any(-1).sum().clamp_min(1)
    if model.arm != 'isolated':
        answer = answer+.6*anticipation(model.future(h), proof, allowed,
                                        model.arm in ('credit', 'geo_credit'))
    return answer


def optimize(model, args, seed, epochs=a.EPOCHS):
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(epochs):
        order = rng.permutation(len(args[0])//2)
        losses = []
        for start in range(0, len(order), 20):
            ix = (2*order[start:start+20, None]+np.arange(2)).ravel()
            opt.zero_grad(set_to_none=True)
            loss = objective(model, *(x[ix] for x in args))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        trace.append(float(torch.stack(losses).mean()))
    return trace


def reload(path, device='cpu'):
    ck = torch.load(path, weights_only=True, map_location=device)
    model = Reader(ck['arm']).double().to(device)
    model.load_state_dict(ck['model'])
    return model.eval(), ck


@torch.no_grad()
def forecast(model, raw, geo):
    h = model.observe(raw, geo)
    output = {}
    if model.arm != 'isolated':
        output['future'] = model.future(h)
    for key in ('neutral', 'refute'):
        flags = torch.full(h.shape[:-1], key == 'refute', device=h.device)
        z, site, q = model.aggregate(h, flags)
        output[key+'_event'] = z
        if model.arm != 'isolated':
            output[key+'_source'] = site
            output[key+'_q'] = q
    return output


def main(out, base, bank, seg, labels, seed, arms):
    require(torch.cuda.device_count() == 1 and seed in a.SEEDS, 'training context')
    require(arms and set(arms) <= set(ARMS) and len(set(arms)) == len(arms), 'arms')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    raw, geom, ids = observations(base, bank)
    x = a.physical(seg, ids)
    y = supplemental(labels, ids)
    geom = geom.cuda()
    targets = tuple(torch.as_tensor(v, device='cuda').reshape(336, *v.shape[2:]) for v in
                    (x['refuted'], x['counts'] > 0, y['truth'] == 'PENETRATION', y['base'] == 'PASS'))
    fits, files = {}, {}
    for arm in arms:
        pred = {}
        for k in range(6):
            split = np.repeat(a.s.chosen.old.FOLD, 2)
            tr, te = np.flatnonzero(split != k), np.flatnonzero(split == k)
            require(len(tr) == 280 and len(te) == 56 and (tr[::2]+1 == tr[1::2]).all(), 'fold')
            require(torch.equal(targets[1][tr].any(-1), targets[2][tr]), 'C5 training support')
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            model = Reader(arm).double().cuda()
            h = raw[tr].to(device='cuda', dtype=torch.double)
            stats = a.stats(h, geom[tr])
            args = a.normalize(h, geom[tr], stats)
            del h
            losses = optimize(model, (*args, *(v[tr] for v in targets)), seed)
            del args
            key = arm+str(k)
            path = out/(key+'.pt')
            with path.open('xb') as fd:
                torch.save(dict(arm=arm, seed=seed, fold=k, epochs=a.EPOCHS, stats=stats,
                                model=model.state_dict()), fd)
            cp, ck = reload(path, 'cuda')
            require(all(torch.equal(x, y) for x, y in zip(model.parameters(), cp.parameters())),
                    'checkpoint mismatch')
            args = a.normalize(raw[te].to(device='cuda', dtype=torch.double), geom[te], ck['stats'])
            for name, t in forecast(cp, *args).items():
                if name not in pred:
                    pred[name] = np.full((336, *t.shape[1:]), np.nan)
                pred[name][te] = t.cpu().numpy()
            del args
            fits[key] = dict(losses=losses, weights=digest(path), held=(te[::2]//2).tolist(),
                             peak_reserved=torch.cuda.max_memory_reserved(),
                             peak_allocated=torch.cuda.max_memory_allocated(),
                             parameters=sum(p.numel() for p in cp.parameters()))
            print(seed, arm, k, round(time.monotonic()-start, 1), flush=True)
        require(all(np.isfinite(v).all() for v in pred.values()), 'missing prediction')
        files[arm+'.npz'] = replay.d.seal(out/(arm+'.npz'), pred)
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), parent=digest(a.__file__),
          module=digest(a.net.__file__), capture=prior(base, 'a68capture3')[1],
          cache=a.s.CACHE, seg=a.SEG, labels=replay.m.PIN, seed=seed, epochs=a.EPOCHS, arms=arms,
          fits=dump(out/'fits.json', fits), files=files)), flush=True)


if __name__ == '__main__':
    out, base, bank, seg, labels, seed, *arms = sys.argv[1:]
    main(Path(out), Path(base), Path(bank), Path(seg), Path(labels), int(seed), arms)
