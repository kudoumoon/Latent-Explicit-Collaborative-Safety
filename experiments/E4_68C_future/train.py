"""Action prefix prediction. Teacher replies never enter observe() or forecast()."""
from pathlib import Path
import math
import sys
import time

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import sensors
from experiments.E4_68B_value import learn as b
from wms.safemove import require
from . import prepare

a = b.a
ARMS = ('clearance', 'none', 'binary', 'shuffle', 'pixels', 'geometry', 'delta', 'delta_old')
RADIUS = prepare.intent.d.Body.radius


class Reader(b.Reader):
    def __init__(self, target, dim=2048):
        require(target in ARMS, 'unregistered objective')
        super().__init__('split', dim)
        self.target = target
        if target == 'geometry':
            self.mode = 'geometry_only'

    def observe(self, raw, geo):
        if self.target in ('delta', 'delta_old'):
            raw = rotate(raw)
        return super().observe(raw, geo)


def rotate(raw):
    """Orthogonal common/change basis over two history slots, both layers."""
    past, recent = raw.unbind(-3)
    return torch.stack((recent+past, recent-past), -3)/math.sqrt(2.)


def teacher(prep, pin, ids, counts):
    info = b.replay.m.check(prep, pin)
    require(info['script'] == digest(prepare.__file__) and info['cache'] == a.s.CACHE
            and info['seg'] == a.SEG and info['radius'] == RADIUS, 'prep provenance')
    x = b.replay.m._npz(prep/'teacher.npz', info['teacher'], ('ids', 'gap'))
    require(np.array_equal(x['ids'], ids), 'physical tile mismatch')
    prepare.verify(x['gap'], counts, counts)
    return x['gap'].reshape(336, 3, 9)


def targets(proof, gap, tr, shuffle, seed):
    """Form only train targets. Shuffle third entries within binary strata."""
    p = proof[tr]
    terminal = np.repeat(p[:, -1:], 2, axis=1)
    novel = p[:, 1:] & ~p[:, :-1]
    value = .5-np.arctan(gap[tr, 1:]/RADIUS)/math.pi
    moved = 0
    if shuffle:
        rng = np.random.default_rng(seed+68)
        for side in range(2):
            for j in range(2):
                cells = 4*terminal[:, j]+2*novel[:, j]+p[:, j+1]
                for label in np.unique(cells):
                    r, c = np.where((cells == label) & ((tr % 2 == side)[:, None]))
                    pre = value[r, j, c]
                    post = rng.permutation(pre)
                    moved += int((pre != post).sum())
                    value[r, j, c] = post
    return np.stack((terminal, novel, value), axis=-1), moved


def loss(model, raw, geom, refute, proof, danger, target):
    # B split event, site, conditional site, multi-positive and negative reply losses.
    h = model.observe(raw, geom)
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
    ans = total[..., 0].mean()+post.sum()/use.any(-1).sum().clamp_min(1)
    if model.target == 'none':
        return ans
    z = model.future(h)
    if model.target == 'delta_old':
        return ans+.6*b.anticipation(z, proof, None, False)
    channel = 2 if model.target == 'binary' else 3
    cost = a.net.bce(z[:, :-1, :, :channel], target[..., :channel])
    return ans+.6*cost.sum()/target.numel()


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
    gap = teacher(prep, pin, ids, x['counts'])
    proof = (x['counts'] > 0).reshape(336, 3, 9)
    geom = geom.cuda()
    data = tuple(torch.as_tensor(v, device='cuda').reshape(336, *v.shape[2:]) for v in
                 (x['refuted'], x['counts'] > 0, y['truth'] == 'PENETRATION'))
    fits, files = {}, {}
    for arm in arms:
        sensor = sensors.source(base, raw, ids, arm) if arm == 'pixels' else raw
        pred = {}
        for k in range(6):
            split = np.repeat(a.s.chosen.old.FOLD, 2)
            tr, te = np.flatnonzero(split != k), np.flatnonzero(split == k)
            require(len(tr) == 280 and len(te) == 56 and (tr[::2]+1 == tr[1::2]).all(), 'fold')
            require(torch.equal(data[1][tr].any(-1), data[2][tr]), 'C5 training support')
            aux, moved = targets(proof, gap, tr, arm == 'shuffle', seed)
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            model = Reader(arm, sensor.shape[-1]).double().cuda()
            h = sensor[tr].to(device='cuda', dtype=torch.double)
            stats = a.stats(h, geom[tr])
            args = a.normalize(h, geom[tr], stats)
            del h
            losses = optimize(model, (*args, *(v[tr] for v in data), torch.from_numpy(aux).cuda()), seed)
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
            for name, t in b.forecast(cp, *args).items():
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
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), parent=digest(a.__file__),
          module=digest(a.net.__file__), reader=digest(b.__file__), capture=b.prior(base, 'a68capture3')[1],
          cache=a.s.CACHE, seg=a.SEG, labels=b.replay.m.PIN, teacher=pin, seed=seed, epochs=a.EPOCHS,
          arms=arms, fits=dump(out/'fits.json', fits), files=files)), flush=True)


if __name__ == '__main__':
    out, base, bank, seg, labels, prep, pin, seed, *arms = sys.argv[1:]
    main(*map(Path, (out, base, bank, seg, labels, prep)), pin, int(seed), arms)
