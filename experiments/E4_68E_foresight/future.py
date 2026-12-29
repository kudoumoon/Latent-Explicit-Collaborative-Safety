"""E2. A prospective, mass-conserving model of the result of a paid observation."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from . import live
from .live import require, digest, dump

ARMS = ('signed', 'unsigned', 'opposite', 'geometry', 'noaux', 'direct')
SEEDS = (6801, 6802, 6803)
N = len(live.TAGS)
MODES = ('reject', 'danger_left', 'pass', 'legal_left', 'shrink', 'ambiguous')


def target(state, danger, shrink, ambiguous):
    yes, no = state == 'PASS', state == 'REJECT'
    require(np.isin(state, ('PASS', 'UNKNOWN', 'REJECT')).all()
            and not (yes & danger[..., None]).any() and not (no & ~danger[..., None]).any(),
            'uncertified target')
    return np.stack((no, danger[..., None] & ~no, yes, ~danger[..., None] & ~yes,
                     shrink, ambiguous), -1).mean(0)


def structured(p, a, b):
    return torch.stack((p*a, p*(1-a), (1-p)*b, (1-p)*(1-b)), -1)


class Reader(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, 'arm')
        self.arm = arm
        self.project = nn.Linear(2048, 12, bias=False)
        self.local = nn.Sequential(nn.Linear(26, 24), nn.SiLU(), nn.Linear(24, 24))
        yy, xx = torch.meshgrid(torch.arange(6), torch.arange(6), indexing='ij')
        coord = torch.stack((xx, yy), -1).reshape(3, 2, 3, 2, 2).transpose(1, 2)
        self.register_buffer('xy', coord.reshape(-1, 2)/2.5-1)
        self.anchor = nn.Linear(13, 24)
        self.choice = nn.Linear(len(live.FEATURES), 24)
        self.risk = nn.Linear(24, 1)
        self.update = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 6))

    def forward(self, h, g):
        old, new = self.project(h).flatten(1, 2).unbind(-2)
        change = new-old
        if self.arm == 'unsigned':
            change = change.abs()
        u = self.local(torch.cat(((new+old)/2, change, self.xy.expand(len(h), -1, -1)), -1))
        anchor = self.anchor(g[:, :1, :13])
        proposal = self.choice(g)
        q = torch.cat((anchor, proposal), 1)
        read = ((q @ u.transpose(1, 2))/24**.5).softmax(-1) @ u
        current = (anchor+read[:, :1]).tanh()
        plan = (proposal+read[:, 1:]).tanh()
        z = self.update(torch.cat((plan, current.expand_as(plan), plan*current), -1))
        if self.arm == 'direct':
            mass = z[..., :4].softmax(-1)
        else:
            prior = self.risk(current).squeeze(-1).sigmoid()
            mass = structured(prior, z[..., 0].sigmoid(), z[..., 1].sigmoid())
        return torch.cat((mass, z[..., 4:].sigmoid()), -1)


def loss(pred, y, arm):
    # Proper four-state score plus within-budget contrasts. The future itself is never an input.
    error = pred-y
    main = -(y[..., :4]*pred[..., :4].log()).sum(-1).mean()
    err = error[..., :4].unflatten(1, (len(live.BUDGETS), N))
    contrast = (err-err.mean(2, keepdim=True)).square().sum(-1).mean()
    aux = error[..., 4:].square().mean()
    return main+contrast+(0 if arm == 'noaux' else aux)


def stats(h, g):
    center = h.mean((0, 1, 2, 3))
    rms = (h-center).square().mean().sqrt()
    sd, mu = torch.std_mean(g, (0, 1))
    require(rms.item() > 0, 'empty history')
    return center, rms, mu, sd


def transform(h, g, state, arm):
    center, rms, mu, sd = state
    z = (h-center)/rms
    # Suppress constant training coordinates, including numerically constant lengths.
    trained = sd > 1.e-10
    return (torch.zeros_like(z) if arm == 'geometry' else z,
            ((g-mu)/torch.where(trained, sd, 1.))*trained)


def fit(out, h, g, y, group, arm, seed):
    prediction = np.full((*g.shape[:2], 6), np.nan)
    trace = {}
    for k in range(3):
        tr, te = np.flatnonzero(group != k), np.flatnonzero(group == k)
        require(len(tr) and len(te), 'fold')
        torch.manual_seed(seed)
        model = Reader(arm).double().cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        rng = np.random.default_rng(seed)
        state = stats(h[tr], g[tr])
        x, geometry = transform(h[tr], g[tr], state, arm)
        losses = []
        for _ in range(24):
            order = rng.permutation(len(tr))
            epoch = []
            for start in range(0, len(tr), 32):
                idx = order[start:start+32]
                optimizer.zero_grad(set_to_none=True)
                cost = loss(model(x[idx], geometry[idx]), y[tr[idx]], arm)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                optimizer.step()
                epoch.append(cost.detach())
            losses.append(torch.stack(epoch).mean().item())
        path = out/f'{arm}{seed}_{k}.pt'
        with path.open('xb') as f:
            torch.save(dict(model=model.state_dict(), stats=state), f)
        check = torch.load(path, weights_only=True, map_location='cuda')
        copy = Reader(arm).double().cuda()
        copy.load_state_dict(check['model'])
        require(all(torch.equal(u, v) for u, v in zip(model.parameters(), copy.parameters())), 'reload')
        with torch.no_grad():
            prediction[te] = copy.eval()(*transform(h[te], g[te], check['stats'], arm)).cpu().numpy()
        trace[k] = dict(held=te.tolist(), losses=losses, weights=digest(path))
    require(np.isfinite(prediction).all() and np.allclose(prediction[..., :4].sum(-1), 1.), 'mass')
    print(arm, seed, flush=True)
    return prediction, trace


def choose(value):
    return value.reshape(len(value), -1, N).argmax(-1)+np.arange(len(live.BUDGETS))*N


def policies(predictions, geometry):
    first = (len(geometry), len(live.MODES))
    plans = {}
    for name, v in predictions.items():
        plans[name] = choose(v[..., 0]+v[..., 2])
        plans[name+'_reject'] = choose(v[..., 0])
        if not name.startswith('direct'):
            p = v[..., 0]+v[..., 1]
            require(np.all((p > 0) & (p < 1)), 'degenerate prior')
            plans[name+'_balanced'] = choose(v[..., 0]/p+v[..., 2]/(1-p))
        if not name.startswith('noaux'):
            plans[name+'_shrink'] = choose(v[..., 4])
            plans[name+'_ambiguity'] = choose(-v[..., 5])
    for k in ('ideal_coverage', 'stale_coverage'):
        plans[k] = choose(geometry[..., live.FEATURES.index(k)])
    for j, tag in enumerate(live.TAGS):
        plans[tag] = choose(np.broadcast_to(np.arange(first[1]) % N == j, first))
    return plans


def evaluate(out, predictions, plans, rows, y, labels):
    report = {}
    losses = {}
    for name, v in predictions.items():
        e = v-labels
        losses[name] = dict(state_mse=(e[..., :4]**2).mean((0, 1)).tolist(),
            hazard=float(np.mean(e[..., :2].sum(-1)**2)),
            resolved=float(np.mean((e[..., 0]+e[..., 2])**2)))
        if not name.startswith('noaux'):
            losses[name].update(aux=(e[..., 4:]**2).mean((0, 1)).tolist())
    detail = []
    for name, plan in plans.items():
        block = {}
        for j, budget in enumerate(live.BUDGETS):
            q = plan[:, j]
            require((live.COST[q] == budget).all(), 'cost')
            r = np.arange(len(rows))
            pick = lambda k: y[k][:, r, q]
            case = {}
            for f, scene in enumerate(live.SCENES):
                state = pick('carry')[f]
                case[scene] = dict(allow=int((state=='PASS').sum()), reject=int((state=='REJECT').sum()),
                    pending=int((state=='UNKNOWN').sum()), danger_pending=int(pick('unresolved_danger')[f].sum()),
                    ambiguous=int(pick('ambiguous')[f].sum()), branch=int(pick('branch_ambiguous')[f].sum()),
                    rescued=int(((pick('fresh')[f]=='UNKNOWN') & (state=='PASS')).sum()))
            fixed = pick('resolved').sum(0)
            block[budget] = dict(cost=int(budget*len(r)), resolved=int(fixed.sum()), scenes=case,
                per_family=[int(fixed[rows[:, 0]//36 == k].sum()) for k in range(3)])
            for t, (i, s, a) in enumerate(rows):
                detail.append(dict(arm=name, history=i, side=s, prefix=a, cost=budget,
                                   mode=live.MODES[q[t]], resolved=fixed[t]))
        report[name] = block
    all_plans = y['resolved'].reshape(3, len(rows), -1, N)
    upper = dict(common=all_plans.sum(0).max(-1).sum(0).tolist(),
                 clairvoyant=all_plans.max(-1).sum((0, 1)).tolist())
    return (dict(choices=report, errors=losses, upper=upper),
            live.d.save_csv(out/'choices.csv', detail))


def main(out, parent, pin):
    require(torch.cuda.device_count() == 1, 'gpu')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    meta = live.check(parent, pin)
    require(meta['script']==digest(live.__file__) and all(digest(parent/f)==meta[f.split('.')[0]]
            for f in ('raw.pt','inputs.npz','targets.npz')), 'inputs')
    with np.load(parent/'inputs.npz', allow_pickle=False) as x:
        rows = x['rows']
        geometry = x['geometry']
        require(rows.shape==(189,3) and geometry.shape==(189,28,25)
                and np.all(geometry[:, :1, :13] == geometry[:, :, :13])
                and tuple(x['features'])==live.FEATURES and tuple(x['modes'])==live.MODES,
                'pre-query contract')
    raw = torch.load(parent/'raw.pt', weights_only=True, map_location='cpu')
    require(raw.shape == (108,2,9,4,2,2048) and raw.dtype == torch.bfloat16, 'raw')
    with np.load(parent/'targets.npz', allow_pickle=False) as y:
        labels = target(y['carry'], y['truth']=='PENETRATION', y['shrink'], y['ambiguous'])
    i, s, _ = rows.T
    def gpu(x):
        return torch.as_tensor(x, device='cuda', dtype=torch.double)
    models, fits = {}, {}
    for arm in ARMS:
        h = gpu(raw[i, 1-s if arm=='opposite' else s])
        for seed in SEEDS:
            key = arm+str(seed)
            models[key], fits[key] = fit(out,h,gpu(geometry),gpu(labels),i//36,arm,seed)
    files = {'predictions.npz':live.seg.d.seal(out/'predictions.npz', models)}
    plans = policies(models, geometry)
    files['plans.npz'] = live.seg.d.seal(out/'plans.npz', plans)
    with np.load(parent/'targets.npz', allow_pickle=False) as y:
        keys = ['resolved','carry','fresh','unresolved_danger','ambiguous','branch_ambiguous']
        result, files['choices.csv'] = evaluate(out, models, plans, rows, {k:y[k] for k in keys}, labels)
    print(dump(out/'done.json',dict(script=digest(__file__),parent=pin,seeds=SEEDS,epochs=24,
          batch=32,columns=MODES,files=files,peak_reserved=torch.cuda.max_memory_reserved(),
          fits=dump(out/'fits.json',fits),summary=dump(out/'summary.json',result))),flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
