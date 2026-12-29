"""E4. Learn which pending judgements a fixed 31-column completion can settle."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from . import live, future
from .live import require, digest, dump

ARMS = ('signed', 'unsigned', 'geometry', 'opposite', 'rotate')
CAPS = (1, 4, 10, 20, 189)
FIRST, LAST = (live.MODES.index('near'+str(j)) for j in (1, 32))
EVENTS = ('missing', 'refuted', 'occluded', 'same')
FIELDS = ('fresh_margin', 'left_carry', 'removed_fraction', 'range', 'range_minus_anchor',
          *EVENTS)


def inputs(parent, pin):
    m = live.check(parent, pin)
    require(digest(live.__file__)==m['script'], 'live source')
    for file in ('inputs.npz', 'targets.npz', 'receipts.npz', 'raw.pt', 'predictions.csv'):
        require(digest(parent/file) == m[file.split('.')[0]], 'receipt '+file)
    with np.load(parent/'inputs.npz', allow_pickle=False) as z:
        require(tuple(z['modes']) == live.MODES and tuple(z['features']) == live.FEATURES,
                'feature alignment')
        rows, geo = z['rows'], z['geometry'][:, LAST]
        cols = z['columns']
        require(np.array_equal(cols[:, FIRST, 0], cols[:, LAST, 0]), 'address prefix')
    with np.load(parent/'receipts.npz', allow_pickle=False) as z:
        measurements = z['paid']
        depth = measurements[:, :, FIRST, 0]
        require(np.array_equal(depth, measurements[:, :, LAST, 0]), 'reading prefix')
    with (parent/'predictions.csv').open() as stream:
        one = [r for r in csv.DictReader(stream) if r['mode']=='near1']
    values, pending = [], []
    for n, r in enumerate(one):
        f, j = divmod(n, len(rows))
        require(r['scene']==live.SCENES[f] and r['nearest_event'] in EVENTS and
                np.array_equal(rows[j], [int(r[k]) for k in ('history','side','prefix')]),
                'first receipt alignment')
        remaining = int(r['left_carry'])
        values.append([float(r['fresh_margin']), remaining, 1-remaining/int(r['reachable']),
                       depth[f,j], depth[f,j]-float(r['nearest_depth']),
                       *(float(r['nearest_event']==k) for k in EVENTS)])
        pending.append(r['carry']=='UNKNOWN')
    feed = np.array(values).reshape(3,len(rows),-1).transpose(1,0,2)
    pending = np.array(pending).reshape(3,len(rows)).T
    require(feed.shape==(189,3,len(FIELDS)) and np.isfinite(feed).all()
            and pending.sum()==435, 'paid input')
    raw = torch.load(parent/'raw.pt', weights_only=True, map_location='cpu')
    require(raw.shape==(108,2,9,4,2,2048) and raw.dtype==torch.bfloat16, 'raw')
    return rows, raw, geo, feed, pending


def labels(parent):
    with np.load(parent/'targets.npz', allow_pickle=False) as z:
        state = z['carry'][:,:,LAST].T
        first = z['carry'][:,:,FIRST].T
        truth = z['truth'].T
    require(np.all((first=='UNKNOWN')|(first==state)), 'lost certificate')
    hazard = truth=='PENETRATION'
    target = np.stack((state=='REJECT', hazard & (state=='UNKNOWN'),
                       state=='PASS', ~hazard & (state=='UNKNOWN')), -1)
    require(np.all(target.sum(-1)==1) and np.all((state!='REJECT')|hazard)
            and not (hazard & (state=='PASS')).any(), 'overlapping labels')
    return target, first, state, truth


class Update(nn.Module):
    """Two reads from the same token bank. Each paid branch is processed in isolation."""
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, 'arm')
        self.arm = arm
        self.layer = nn.Linear(2048, 12, bias=False)
        self.content = nn.Sequential(nn.Linear(26, 24), nn.SiLU(), nn.Linear(24, 24))
        self.anchor = nn.Linear(len(live.FEATURES), 24)
        self.reply = nn.Linear(len(FIELDS), 24)
        self.read = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 4))
        y, x = torch.meshgrid(torch.arange(6), torch.arange(6), indexing='ij')
        layout = torch.stack((x,y), -1).reshape(3,2,3,2,2).transpose(1,2)
        self.register_buffer('xy', layout.reshape(-1,2)/2.5-1.)

    def forward(self, h, g, feedback):
        if self.arm=='geometry':
            h = torch.zeros_like(h)
        old, new = self.layer(h).flatten(1,2).unbind(-2)
        delta = new-old
        if self.arm=='unsigned':
            delta = delta.abs()
        token = self.content(torch.cat(((old+new)/2, delta, self.xy.expand(len(h),-1,-1)), -1))
        q = self.anchor(g)[:, None]
        probes = torch.cat((q, q+self.reply(feedback)), 1)
        read = ((probes@token.transpose(1,2))/24**.5).softmax(-1)@token
        answer = self.read(torch.cat((probes, read, probes*read), -1)).log_softmax(-1)
        return answer[:, :1], answer[:, 1:]


def loss(before, after, y):
    nll = -(y*(before+after)).sum(-1).mean()
    error = after.exp()-y
    return nll+(error-error.mean(1,keepdim=True)).square().sum(-1).mean()


def fit(out, h, g, feedback, y, family, arm, seed):
    estimates = np.full((len(g),4,4), np.nan)
    fits = {}
    full = torch.cat((g[:,None].expand(-1,3,-1), feedback), -1)
    for k in range(3):
        tr, te = np.flatnonzero(family!=k), np.flatnonzero(family==k)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Update(arm).double().cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        stats = future.stats(h[tr], full[tr])
        x, z = future.transform(h[tr], full[tr], stats, arm)
        reply = z[:,:,len(live.FEATURES):]
        if arm == 'rotate':
            reply = reply.roll(1, dims=1)
        trace = []
        for _ in range(24):
            order = rng.permutation(len(tr))
            batch = []
            for t in range(0,len(tr),32):
                ix = order[t:t+32]
                opt.zero_grad(set_to_none=True)
                pred = model(x[ix], z[ix,0,:len(live.FEATURES)], reply[ix])
                cost = loss(*pred, y[tr[ix]])
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                opt.step()
                batch.append(cost.detach())
            trace.append(torch.stack(batch).mean().item())
        path = out/f'{arm}{seed}_{k}.pt'
        with path.open('xb') as f:
            torch.save(dict(stats=stats, state=model.state_dict()), f)
        ck = torch.load(path, weights_only=True, map_location='cuda')
        recovered = Update(arm).double().cuda()
        recovered.load_state_dict(ck['state'])
        require(all(torch.equal(x, z) for x,z in zip(model.parameters(), recovered.parameters())),
                'model reload')
        with torch.no_grad():
            x, z = future.transform(h[te], full[te], ck['stats'], arm)
            pred = recovered.eval()(x, z[:,0,:len(live.FEATURES)], z[:,:,len(live.FEATURES):])
            estimates[te] = torch.cat(pred,1).exp().cpu().numpy()
        fits[k] = dict(weights=digest(path), held=te.tolist(), losses=trace)
    require(np.isfinite(estimates).all() and np.allclose(estimates.sum(-1),1.), 'prediction')
    print(arm, seed, flush=True)
    return estimates, fits


def rank(scores, pending, group):
    require(scores.shape==pending.shape and np.isfinite(scores).all(), 'proposal')
    order = np.zeros_like(scores, dtype=int)
    for k in np.unique(group):
        for f in range(scores.shape[1]):
            ids = np.flatnonzero((group==k) & pending[:,f])
            order[ids[np.argsort(-scores[ids,f], kind='stable')],f] = np.arange(1,len(ids)+1)
    return order


def select(outputs, feedback, pending, group):
    scores = {'few_left':-feedback[...,1], 'removed':feedback[...,2],
              'danger_margin':-feedback[...,0], 'clear_margin':feedback[...,0]}
    for name, v in outputs.items():
        for tag, p in [('before',np.broadcast_to(v[:,:1],v[:,1:].shape)), ('after',v[:,1:])]:
            scores[name+'_'+tag] = p[...,0]+p[...,2]
            scores[name+'_'+tag+'_risk'] = p[...,0]+p[...,1]
    return {k:rank(v,pending,group) for k,v in scores.items()}


def compare(output, pending, y):
    resolution = y[...,0]|y[...,2]
    paired = pending[:,:,None] & pending[:,None,:] & resolution[:,:,None] & ~resolution[:,None,:]
    details = {}
    for tag, v in [('before',np.broadcast_to(output[:,:1],output[:,1:].shape)),('after',output[:,1:])]:
        gain = v[...,0]+v[...,2]
        danger = v[...,0]+v[...,1]
        diff = (gain[:,:,None]-gain[:,None,:])[paired]
        details[tag] = dict(pairs=int(paired.sum()), wins=int((diff>0).sum()), ties=int((diff==0).sum()),
            gain_mse=float(np.mean(((gain-resolution)[pending])**2)),
            hazard_mse=float(np.mean(((danger-(y[...,0]|y[...,1]))[pending])**2)),
            residual_mse=float(np.mean(((v[...,1]-y[...,1])[pending])**2)))
    return details


def evaluate(out, parent, rows, outputs, orders, pending, feedback):
    y, first, state, truth = labels(parent)
    require(np.array_equal(first=='UNKNOWN',pending), 'first mask')
    counts, ceiling = {}, {}
    for cap in CAPS:
        rng, upper, budget = 0., 0, 0
        for k in range(3):
            for f in range(3):
                m = (rows[:,0]//36==k) & pending[:,f]
                n = int(m.sum())
                avail = int((state[m,f]!='UNKNOWN').sum())
                paid = min(cap,n)
                budget += paid
                upper += min(paid,avail)
                if n:
                    rng += paid*avail/n
        ceiling[cap] = dict(calls=budget, random_mean=rng, oracle=upper)
        for name, order in orders.items():
            buy = (order>0) & (order<=cap)
            require(int(buy.sum())==budget, 'spending')
            decision = np.where(buy, state, first)
            require(not ((decision=='PASS') & (truth=='PENETRATION')).any() and
                    not ((decision=='REJECT') & (truth!='PENETRATION')).any(), 'unsafe')
            new = buy & (state!='UNKNOWN')
            counts.setdefault(name,{})[cap] = dict(calls=budget, columns=first.size+31*budget,
                restored=int((new & (state=='PASS')).sum()),
                blocked=int((new & (state=='REJECT')).sum()), total=int(new.sum()),
                pending=int((decision=='UNKNOWN').sum()),
                danger_pending=int(((decision=='UNKNOWN')&(truth=='PENETRATION')).sum()),
                contact_pending=int(((decision=='UNKNOWN')&(truth=='CONTACT')).sum()),
                family=[int(new[rows[:,0]//36==g].sum()) for g in range(3)],
                scenes=[int(n) for n in new.sum(0)])
    policy, ledger = [], []
    for r, (i,s,j) in enumerate(rows):
        for f, scene in enumerate(live.SCENES):
            ref = dict(scene=scene,history=i,side=s,prefix=j)
            policy.append(dict(**ref,first=first[r,f],full=state[r,f],truth=truth[r,f],
                **dict(zip(FIELDS,feedback[r,f])),**{k:v[r,f] for k,v in orders.items()}))
            for name,v in outputs.items():
                row = dict(**ref, model=name)
                for tag, t in [('before',0), ('after',f+1)]:
                    row.update({tag+'_'+k:x for k,x in zip(future.MODES[:4],v[r,t])})
                ledger.append(row)
    files = {k+'.csv':live.d.save_csv(out/(k+'.csv'),v) for k,v in
             [('requests',policy), ('response',ledger)]}
    return dict(queues=counts, ceiling=ceiling,
                paired={k:compare(v,pending,y) for k,v in outputs.items()}), files


def main(out, parent, pin):
    require(torch.cuda.device_count()==1,'worker')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    rows, raw, geo, feedback, pending = inputs(parent,pin)
    i,s,_ = rows.T
    def gpu(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.double)
    outcomes = gpu(labels(parent)[0])
    outputs, fits = {}, {}
    for arm in ARMS:
        h = gpu(raw[i,1-s if arm=='opposite' else s])
        for seed in future.SEEDS:
            key = arm+str(seed)
            outputs[key], fits[key] = fit(out,h,gpu(geo),gpu(feedback),outcomes,i//36,arm,seed)
    orders = select(outputs,feedback,pending,i//36)
    files = dict()
    for key, content in [('models',outputs),('ranks',orders)]:
        files[key+'.npz'] = live.seg.d.seal(out/(key+'.npz'),content)
    summary, tables = evaluate(out,parent,rows,outputs,orders,pending,feedback)
    files.update(tables)
    print(dump(out/'done.json',dict(script=digest(__file__), reader=digest(future.__file__),
          parent=pin,seeds=future.SEEDS,epochs=24,batch=32,columns=future.MODES[:4],
          files=files,peak_reserved=torch.cuda.max_memory_reserved(),
          fits=dump(out/'fits.json',fits),summary=dump(out/'summary.json',summary))),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
