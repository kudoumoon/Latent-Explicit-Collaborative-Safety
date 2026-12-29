"""G6. Learn what a paid reply would look like in each safety state, on train folds."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .learn import f, features
from .links import inputs, setup
from .model import Event
from .reply_control import public_inputs


def classes(hit, refute):
    return hit.long() + 2*refute.long()


def empirical(proxy, reply, y=None):
    # Jeffreys categorical prior, fixed for every training fold. All four replies
    # remain possible, including those not sampled for a given centre stratum.
    cat = proxy if y is None else proxy + y[..., None].long()*4
    bins = 4 if y is None else 8
    counts = torch.bincount((4*cat+reply).flatten(), minlength=bins*4).reshape(bins, 4)
    freq = counts.float() + .5
    return freq / freq.sum(-1, keepdim=True)


@torch.no_grad()
def latent(modeldir, archive, mode, seed, fold, obs, bank, device):
    path = modeldir/f'{mode}_{seed}_{fold}.pt'
    f.check(f.sha(path) == archive['files'][path.name], 'checkpoint seal')
    state = torch.load(path, map_location='cpu', weights_only=True)
    train, test = f.fold_ids(fold)
    f.check((state['train'], state['test']) == (train.tolist(), test.tolist()), 'outer fold')
    net = Event(mode).to(device)
    net.load_state_dict(state['state'])
    net.eval()
    blocks, scores = [], []
    def capture(_module, args):
        blocks.append(args[0].contiguous())
    handle = net.reply.register_forward_pre_hook(capture)
    try:
        for start in range(0, 39, 6):
            s = slice(start, start+6)
            scores.append(net(None if mode == 'depth' else bank[s], tuple(x[s] for x in obs))[0].sigmoid())
    finally:
        handle.remove()
    name = f'{mode}_{seed}.npz'
    f.check(f.sha(modeldir/name) == archive['files'][name], 'risk pin')
    with np.load(modeldir/name) as pred:
        diff = np.abs(torch.cat(scores).cpu().numpy()[test] - pred['risk'][test]).max()
    f.check(diff < 1.e-5, 'risk changed')
    return torch.cat(blocks), float(diff)


def fit(x, proxy, reply, y, train, test, device):
    # The base estimator pools both outcomes. Fit only the additional categorical
    # log likelihood conditional on the candidate outcome. No class weighting.
    base = empirical(proxy[train], reply)
    offset = base.log()[proxy]
    score = x[train]
    weight = torch.zeros((2, x.size(-1), 4), device=device, requires_grad=True)
    opt = torch.optim.AdamW([weight], lr=.025, weight_decay=.01)
    # Same sample likelihood as a 2 x 4 conditional output, presenting only the
    # actual outcome slice to cross-entropy. The fitting code sees no test reply.
    losses = []
    for _ in range(30):
        logits = (score @ weight[0] + offset[train]
                  + y[..., None, None]*(score @ (weight[1]-weight[0])))
        loss = F.cross_entropy(logits.reshape(-1, 4), reply.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([weight], 5., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
    with torch.no_grad():
        likelihood = torch.stack([x[test] @ w + offset[test] for w in weight], -2).softmax(-1)
    return likelihood.cpu().numpy(), dict(weight=weight.detach().cpu(), base=base.cpu(),
                                         losses=torch.stack(losses).tolist())


def main(out, prep, target, capture, links, feedback, modeldir):
    device = setup()
    info = inputs(prep, capture)
    data = json.loads((modeldir/'done.json').read_text())
    f.check(sha_inputs(data, prep, target, capture, links, feedback), 'trained input identity')
    with np.load(modeldir/'early.npz') as x:
        prior = x['risk']
    f.check(f.sha(modeldir/'early.npz') == data['files']['early.npz'], 'prior pin')
    _, proxy, _, _ = public_inputs(prep/'public.npz')
    proxy = torch.as_tensor(proxy[..., 0].astype('int64')+2*proxy[..., 1], device=device)
    obs = features(prep, links, device)
    bank = f.hidden(capture, info['index'], device)
    files, traces = {}, {}
    shape = (*proxy.shape, 2, 4)
    likelihoods = {k: np.zeros(shape, np.float64) for k in ('hy', 'depth', 'table')}
    for fold in range(4):
        train, test = f.fold_ids(fold)
        with np.load(target) as t, np.load(feedback/'replies.npz') as a:
            y = torch.as_tensor(t['y'][train], device=device, dtype=torch.float32)
            reply = classes(*[torch.as_tensor(a[k][train], device=device) for k in ('hit', 'refute')])
        table = empirical(proxy[train], reply, y)
        likelihoods['table'][test] = torch.stack([table[proxy[test]+4*i] for i in (0, 1)], -2).cpu().numpy()
        for name, mode in [('depth', 'depth'), ('hy', 'early')]:
            for seed in f.SEEDS:
                x, drift = latent(modeldir, data, mode, seed, fold, obs, bank, device)
                # A constant coordinate supplies a state-dependent intercept.
                x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
                prob, weights = fit(x, proxy, reply, y, train, test, device)
                likelihoods[name][test] += prob.astype(np.float64)/len(f.SEEDS)
                tag = f'{name}_{seed}_{fold}'
                path = out/(tag+'.pt')
                with path.open('xb') as stream:
                    torch.save(dict(train=train.tolist(), test=test.tolist(), seed=seed, **weights), stream)
                files[path.name] = f.sha(path)
                traces[tag] = dict(drift=drift, losses=weights['losses'])
                print(tag, drift, weights['losses'][-1], flush=True)
                del x
    for name, x in likelihoods.items():
        f.check((x > 0).all() and np.max(abs(x.sum(-1)-1.)) < 1.e-6, 'conditional pdf')
        f.write(out, name, dict(like=x, risk=prior), files)
    with (out/'done.json').open('x') as stream:
        json.dump(dict(files=files, traces=traces, train=f.sha(modeldir/'done.json'),
                       prior=data['files']['early.npz'], peak=torch.cuda.max_memory_allocated()),
                  stream, allow_nan=False, indent=2)


def sha_inputs(d, prep, target, capture, links, feedback):
    return (d['public'] == f.sha(prep/'public.npz') and d['capture'] == f.sha(capture/'done.json')
            and d['target'] == f.sha(target) and d['replies'] == f.sha(feedback/'replies.npz')
            and d['transport'] == f.sha(links/'transport.npz'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
