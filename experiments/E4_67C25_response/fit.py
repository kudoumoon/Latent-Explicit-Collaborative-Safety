"""C25 terminal-epoch learning and blind proposals. Scoring runs separately."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C24_reader import controlled as c, dynamic as cf, train
from experiments.E4_67C24_reader.model import rank
from wms.safemove import require
from .network import Response, objective, posterior

MODES = ('early', 'late', 'geo')
SEED = 2401
EPOCHS = 24


def restore(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = Response(**ckpt['config']).double()
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


def learn(path, x, y, truth, groups, mode, device, batch_size):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    sampler = np.random.default_rng(SEED+1)
    rows = groups.ravel()
    require(len(np.unique(rows)) == len(rows) and np.isin(y[rows], [-1, 0, 1]).all()
            and truth.dtype == bool and truth[rows].shape == x['mask'][rows].shape
            and not truth[rows][y[rows] == 0].any() and x['mask'][rows].all()
            and (x['moves'][groups] == x['moves'][groups[:, :1]]).all(), 'training support')
    cfg = dict(streams=x['h'].shape[-2], channels=x['h'].shape[-1],
               geometry=x['geo'].shape[-1], mode=mode)
    model = Response(**cfg).double().to(device)
    mu, scale = train.statistics(x, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    trace, counts = [], []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        order = rng.permutation(groups)
        losses, seen = [], []
        for offset in range(0, len(order), batch_size):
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
        torch.save(dict(config=cfg, model=model.state_dict(), epochs=EPOCHS, seed=SEED), file)
    clone = restore(path, device)
    for key, value in model.state_dict().items():
        require(torch.equal(value, clone.state_dict()[key]) and torch.isfinite(value).all().item(),
                'checkpoint')
    return clone, dict(weights=digest(path), losses=trace, danger_missDanger_miss=counts,
                       seconds=time.monotonic()-start, config=cfg, seed=SEED, epochs=EPOCHS,
                       parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def propose(model, b, arm, panel):
    if arm == 'roll':
        n = 12 if panel == 'cf' else 9
        b = {**b, 'index': b['index'].unflatten(-1, (-1, n)).roll(1, -1).flatten(-2)}
    raw = model(**b, off=arm == 'off')
    risk, q, state = raw
    for sel in (slice(None, None, -1), slice(0, 1)):
        change = {k: v if k == 'h' else (v.flip(1) if sel.step == -1 else v[:, sel])
                  for k, v in b.items()}
        other = model(**change, off=arm == 'off')
        for left, right in zip(raw, other, strict=True):
            torch.testing.assert_close(left.flip(1) if sel.step == -1 else left[:, sel],
                                       right, rtol=1e-9, atol=1e-10)
    if panel == 'cf':
        order = rank(model, q, state, b['mask'], 4)
        static = rank(model, q, state, b['mask'], 4, adaptive=False)
        post = posterior(risk, q.gather(-1, order[..., :1]).squeeze(-1))
        return dict(risk=risk.cpu().numpy(), idx=order.cpu().numpy(),
                    static=static.cpu().numpy(), after=post.cpu().numpy())
    masks = torch.eye(9, device=q.device, dtype=torch.bool)
    cond = torch.stack([model.conditional(q, state, row.expand_as(q)) for row in masks], -2)
    after = posterior(risk[..., None], q)
    return {name: expit(t.cpu().numpy().reshape(len(q), 2, 3, *t.shape[2:]))
            for name, t in dict(risk=risk, chance=q, conditional=cond, after=after).items()}


def arms(mode, panel):
    if mode == 'early':
        return ('early', 'roll', 'off') if panel == 'cf' else ('early', 'roll')
    return (mode,)


def dynamic(out, device, *paths):
    x, y, proof, groups, old = cf.inputs(*map(Path, paths))
    dev = np.arange(cf.b.N, len(x['h']))
    pred = {k: old[k] for k in ('actions', 'ids')}
    traces = {}
    for mode in MODES:
        model, traces[mode] = learn(out/(mode+'.pt'), x, y, proof, groups, mode, device, 4)
        for arm in arms(mode, 'cf'):
            all_rows = [propose(model, train.batch(x, rows, device), arm, 'cf')
                        for rows in np.array_split(dev, 15)]
            for name in ('risk', 'idx'):
                pred[name+'__'+arm] = np.concatenate([v[name] for v in all_rows])
            if arm == 'early':
                pred['risk__static'] = pred['risk__early']
                pred['idx__static'] = np.concatenate([v['static'] for v in all_rows])
                pred['after__early'] = np.concatenate([v['after'] for v in all_rows])
    return pred, traces, dict(inputs=[cf.s.A1, cf.b.tokens.FIELD, cf.b.TOKENS, cf.b.MARGIN])


def observations(cache, pin):
    stamp = c.old.check(cache, pin)
    require(stamp['bounds'] == c.old.BANK and stamp['parent'] == c.PREV, 'parent')
    x = c.old._npz(cache/'data.npz', stamp['data'], train.FIELDS)
    train.validate(x)
    require(x['h'].shape == (168, 18, 2, 2048), 'C5 channels')
    return x, stamp


def controlled(out, device, folder, pin):
    cache = Path(folder)
    x, stamp = observations(cache, pin)
    count, = cf.b.select(cache/'panel.npz', stamp['panel'], ('counts',))
    require(count.shape == (168, 2, 9, 3) and (count >= 0).all(), 'bank')
    traces, pred = {}, {}
    for fold in range(6):
        tr = np.flatnonzero(c.old.FOLD != fold)
        te = np.flatnonzero(c.old.FOLD == fold)
        groups = tr.reshape(-1, 7)
        require((groups//7 == groups[:, :1]//7).all() and len(te) == 28, 'layouts')
        proof = np.zeros_like(x['mask'])
        proof[tr] = count[tr].swapaxes(-1, -2).reshape(len(tr), 6, 9) > 0
        y = np.where((c.old.FOLD != fold)[:, None], proof.any(-1), -1)
        for mode in MODES:
            key = mode+str(fold)
            model, traces[key] = learn(out/(key+'.pt'), x, y, proof, groups, mode, device, 2)
            for arm in arms(mode, 'c5'):
                values = propose(model, train.batch(x, te, device), arm, 'c5')
                for name, v in values.items():
                    field = arm+'_'+name
                    if field not in pred:
                        pred[field] = np.full((len(y), *v.shape[1:]), np.nan)
                    pred[field][te] = v
    return pred, traces, dict(cache=pin)


def main(out, panel, device, *args):
    require(panel in ('cf', 'c5') and device in ('cpu', 'cuda'), 'task')
    train.settings(device)
    pred, traces, parents = (dynamic if panel == 'cf' else controlled)(out, device, *args)
    require(all(np.isfinite(x).all() for x in pred.values()), 'incomplete outputs')
    pin = c.d.seal(out/'predictions.npz', pred)
    stamp = dump(out/'done.json', dict(script=digest(__file__), panel=panel, **parents,
                                     predictions=pin, training=dump(out/'training.json', traces),
                                     memory=train.memory(device)))
    print('sealed', stamp, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
