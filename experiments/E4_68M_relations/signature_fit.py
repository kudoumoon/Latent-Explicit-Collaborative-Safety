"""M11b. Learn one distribution of candidate consequences per observed surface centre.

OUT DATA GROUP PREP CAP TARGET OWNERS REFERENCE CACHE PARENT LABELS
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from . import core_taps, curve_fit as curve, curve_score, transport_basis as tb, wide
from . import witness_fit as fit, witness_edit, probe_edit
from .train import f, inputs, setup, truth, seal, TARGET, OWNERS
from .transport_fit import CACHE
from .witness import readout

PARENT = 'c1cd9036a68c5f9e0e04c16121a91b6e82405ba8b777dfb34219e638ea0dda13'
LABELS = 'fe37a3bbaa9729277fd40614e60cb354ec42b955e9d15167fd88d8a0a3cf68af'
TRAIN = ('signature', 'geometry', 'misplaced', 'broadcast', 'prior')
ARMS = (*TRAIN, 'pure', 'original', 'uniform', 'map', 'redirect', 'static', 'normal')


def fold_labels(folder, meta, tr, k, device):
    name = f'train_{k}.npz'
    f.check(f.sha(folder/name) == meta['files'][name], 'label archive')
    with np.load(folder/name) as z:
        f.check(set(z.files)=={'rows','active','labels'} and np.array_equal(tr,z['rows']),
                'training rows')
        mask, label = z['active'], z['labels']
    f.check(mask.shape == (len(tr),1560) and label.shape == (len(tr),34,1560)
            and mask.dtype==bool and np.isin(label,[-1,0,1]).all()
            and not ((label >= 0) & ~mask[:,None]).any(), 'label fields')
    return torch.as_tensor(label,device=device)


class PathWeights(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        if arm == 'prior':
            self.scores = nn.Parameter(torch.zeros(len(tb.PATHS)))
        else:
            self.reader = tb.Transport(arm if arm in ('geometry','misplaced') else 'transport')

    def forward(self, bank, tokens, redirect=False):
        if self.arm == 'prior':
            return tb.normalize(self.scores.expand_as(bank.available), bank).exp()
        if self.arm == 'broadcast':
            tokens = tokens.mean(2,keepdim=True).expand_as(tokens)
        return self.reader(tokens,bank,redirect=redirect)[1].exp()


def likelihood(bank, weights):
    return ((bank.gap < -.001)*weights[:,None]).sum(-1)


def objective(bank, weights, label):
    """Conditional Brier on observable, nonconstant bits, without privileged paths."""
    collide = bank.gap < -.001
    avail = bank.available[:,None]
    select = (label >= 0) & (avail & collide).any(-1) & (avail & ~collide).any(-1)
    count = select.sum()
    f.check(count.item() > 0, 'no supervised disagreements in batch')
    err = likelihood(bank, weights)-label.float()
    return err[select].square().mean(), count, (label[select] == 1).sum()


def train(arm, bank, tokens, tr, label, plan, loss_fn=objective):
    model = PathWeights(arm).to(bank.xyz.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    trace = []
    for rows,_ in plan:
        ix = np.searchsorted(tr,rows)
        f.check(np.array_equal(tr[ix],rows),'fold alignment')
        b = bank.batch(rows)
        x = None if arm in ('geometry','prior') else tokens[rows]
        weights = model(b,x)
        loss,n,pos = loss_fn(b,weights,label[ix])
        fit.update(model,opt,loss)
        trace.append([float(loss.detach()),int(n),int(pos)])
    f.check(len(trace)==wide.STEPS and np.isfinite(trace).all(),'loss trace')
    return model.eval(),trace


def recover(parent, meta, seed, k, arm, tr, te, device):
    name = f'{arm}_{seed}_{k}'
    ck = witness_edit.checkpoint(parent,meta,name,tr,te)
    f.check((ck['arm'],ck['seed'],ck['fold'])==(arm,seed,k),'source parent')
    net = tb.Transport(arm)
    net.load_state_dict(ck['state'],strict=True)
    return net.requires_grad_(False).eval().to(device)


def score(bank, source, weights):
    return source.sigmoid()[:,None]*likelihood(bank,weights)*bank.valid[:,None]


@torch.no_grad()
def infer(bank,tokens,rows,base,geometry,trained,arms=ARMS):
    values = {arm:[] for arm in arms}
    for i in range(0,len(rows),6):
        ix = rows[i:i+6]
        b, x = bank.batch(ix), tokens[ix]
        src, old = base(x,b)
        geo = geometry(None,b)[0]
        ws = {arm:net(b,x) for arm,net in trained.items()}
        winner = ws['signature'].argmax(-1)
        ws.update(pure=ws['geometry'],original=old.exp(),
                  uniform=tb.normalize(torch.zeros_like(old),b).exp(),
                  map=nn.functional.one_hot(winner,len(tb.PATHS)).float(),
                  redirect=trained['signature'](b,x,redirect=True),
                  static=nn.functional.one_hot(torch.zeros_like(winner),len(tb.PATHS)).float())
        normal = tb.PATHS.index('normal')
        ws['normal'] = torch.zeros_like(old)
        ws['normal'][..., normal] = b.available[..., normal].float()
        for arm in arms:
            w = ws[arm]
            identity = geo if arm=='pure' else src
            values[arm].append((score(b,identity,w).cpu(),identity.cpu(),w.cpu()))
    return {arm:tuple(torch.cat(p) for p in zip(*pieces)) for arm,pieces in values.items()}


def collect(records, arm, te, pred, fixed, law, shared):
    support, source, weights = pred
    peak = support.amax(-1)[...,None]
    values = dict(**readout(peak,fixed,law), fixed=fixed, source=source, support=support,
                  weights=weights, fixed_law_risk=readout(peak,fixed,shared)['risk'])
    for key,tensor in values.items():
        f.check(tensor.dtype==torch.float32 and torch.isfinite(tensor).all(),'predictions')
        if key not in records[arm]:
            records[arm][key] = np.full((39,*tensor.shape[1:]),np.nan,np.float32)
        records[arm][key][te] = tensor.numpy()


JOINT_TRAIN = ('signature', 'geometry', 'misplaced')
JOINT_ARMS = (*JOINT_TRAIN, 'pure', 'original', 'redirect')


def main(out,data,group,prep,cap,target,owners,ref,cache,parent,labels,*,joint=False):
    if joint:
        from .joint_target import objective as loss_fn
        arms, trained_arms = JOINT_ARMS, JOINT_TRAIN
    else:
        loss_fn, arms, trained_arms = objective, ARMS, TRAIN
    device = setup()
    f.check(curve.pinned(out,ref)==curve_score.FIXED_FROM and curve.pinned(out,cache)==CACHE
            and curve.pinned(out,parent)==PARENT and curve.pinned(out,labels)==LABELS,
            'M11b receipts')
    root,old,supervision = [json.loads((path/'done.json').read_bytes())
                            for path in (ref,parent,labels)]
    info = inputs(prep,cap)
    f.check(old['public']==info['public']==supervision['public'] and
            old['paths']==supervision['paths']==list(tb.PATHS) and
            old['cache']==CACHE and supervision['site']==probe_edit.SITE, 'editions')
    public,groups,masks,_ = wide.read(data,group)
    with np.load(prep/'public.npz') as src:
        f.check(np.array_equal(src['action'],public['action'][:39]),'motion roster')
        bank = tb.build(src,device)
    code = truth(target,owners)
    tokens = core_taps.load(cache,device,producer='m68taps1')
    files,curves = {},{}
    for seed in f.SEEDS:
        fixed = curve.anchor(ref,root,seed)
        records = {arm:{} for arm in arms}
        seen = np.zeros(39,int)
        for k,mask in enumerate(masks):
            tr,te = (np.flatnonzero(mask[q]) for q in ('core','test_core'))
            f.check(np.array_equal(np.sort(np.r_[tr,te]),np.arange(39)), 'F3 rows')
            plan = wide.schedule(groups,mask,seed,k)['core']
            target_rows = fold_labels(labels,supervision,tr,k,device)
            sources = [recover(parent,old,seed,k,key,tr,te,device)
                       for key in ('transport','geometry')]
            trained, trace = {},{}
            for arm in trained_arms:
                torch.manual_seed(seed)
                trained[arm],trace[arm] = train(arm,bank,tokens,tr,target_rows,plan,loss_fn)
                print(arm,seed,k,trace[arm][-1],flush=True)
            train_rows = infer(bank,tokens,tr,*sources,trained,arms)
            test_rows = infer(bank,tokens,te,*sources,trained,arms)
            laws = {a:curve.calibrate(-tb.RADIUS*train_rows[a][0].amax(-1),code[tr]) for a in arms}
            for arm in arms:
                collect(records,arm,te,test_rows[arm],fixed[te],laws[arm],laws['signature'])
            for arm in trained_arms:
                name = f'{arm}_{seed}_{k}'
                fit.nested.save(out,name+'.pt',trained[arm],trace[arm],tr,files,
                                arm=arm,seed=seed,fold=k,test=te.tolist(),
                                readout=laws if arm=='signature' else {arm:laws[arm]})
                curves[name] = dict(train=trace[arm], rates=laws[arm]['weight'].tolist())
            seen[te] += 1
            del train_rows,test_rows,trained,sources
        f.check((seen==1).all(),'OOF predictions')
        for arm,row in records.items():
            f.check(all(np.isfinite(t).all() for t in row.values()),'prediction completeness')
            name = f'{arm}_{seed}.npz'
            with (out/name).open('xb') as stream:
                np.savez_compressed(stream,**row)
            files[name] = f.sha(out/name)
        del records
    with (out/'training.json').open('x') as stream:
        json.dump(curves,stream,allow_nan=False)
    files['training.json'] = f.sha(out/'training.json')
    seal(out,architecture='JointSignature' if joint else 'Signature',public=info['public'],files=files,site=probe_edit.SITE,
         seeds=f.SEEDS,arms=arms,trained=trained_arms,steps=wide.STEPS,group=wide.GROUP,dataset=wide.DATA,
         target=TARGET,owners=OWNERS,parent=PARENT,labels=LABELS,cache=CACHE,paths=tb.PATHS,
         fixed_from=curve_score.FIXED_FROM,peak=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved(),trace_fields=['loss','disagreements','positive'])


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
