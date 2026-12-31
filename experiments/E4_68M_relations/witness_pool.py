"""M14b. Learn local witness support, keeping the matched history and physical sweep fixed."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.score import check
from . import transport_basis as tb

STEPS = 128
TRAIN = ('action','witness','noid')
MODES = ('median','rank','any',*TRAIN)


def diagonal(bank, normal, base, q):
    """One synchronous sweep per common rank. Return [history, action, centre, rank]."""
    k = q.shape[-1]
    check(k==9 and q.shape==(len(base),2,base.shape[2],k),'two time grids')
    values = []
    for j in range(0,len(q),4):
        rows = slice(j,j+4)
        b = bank.batch(rows)
        n = len(q[rows])
        move = base[rows,None].expand(n,k,-1,-1,-1).clone()
        move[:,:,:2] = q[rows].permute(0,3,1,2)[...,None]*normal[rows,None,None]
        gap = tb.clearance(b.xyz.repeat_interleave(k,0),move.flatten(0,1),
                           b.plane.repeat_interleave(k,0),b.action.repeat_interleave(k,0))
        values.append(gap.view(n,k,*gap.shape[1:]).permute(0,2,3,1))
    result = torch.cat(values)
    check(torch.isfinite(result).all(),'sweep finite')
    return result


class Sites(NamedTuple):
    gap: torch.Tensor
    eligible: torch.Tensor
    idx: tuple
    x: torch.Tensor
    mass: torch.Tensor
    identity: torch.Tensor


def represent(gap, source, valid):
    hits = (gap<-.001) & valid[:,None,:,None]
    mass = hits.float().mean(-1)
    keep = mass>0
    ijk = torch.where(keep)
    h,_,s = ijk
    # The 9 paths stay paired in time until the candidate sweep has been evaluated.
    depths = -torch.asinh(gap[ijk].sort(-1).values/tb.RADIUS)
    x = torch.cat((torch.asinh(source[h,s,None]),mass[ijk][:,None],depths),-1)
    return Sites(gap,keep,ijk,x,mass,source.sigmoid())


def controls(sites):
    p = sites.identity[:,None]
    v = sites.eligible
    return dict(median=p*v*(sites.gap[...,4]<-.001),rank=p*sites.mass,any=p*v)


def supervision(sites, active, label, y):
    """Only confirmed non-membership or certified separation contradicts an active witness."""
    check(label.shape == sites.eligible.shape and active.dtype==torch.bool and
          not ((label>=0)&~active[:,None]).any(),'membership alignment')
    keep = sites.eligible
    known = (label==1) & keep
    other = ((label==0) | ~active[:,None]) & keep
    check(not (known & other).any() and not (known & ~y[:,:,None]).any(),'witness implies event')
    return known,other


class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        # Identical starting point, including the identity ablation.
        self.weight = nn.Parameter(torch.zeros(3,11))
        self.bias = nn.Parameter(torch.zeros(3))
        mask = torch.ones(3,11)
        mask[2,0] = 0.
        self.register_buffer('mask',mask)

    def forward(self, x):
        return F.linear(x,self.weight*self.mask,self.bias)


def padded(sites, active, label, y):
    yes,no = supervision(sites,active,label,y)
    ok = sites.eligible.any(-1)
    both = yes.any(-1) & no.any(-1)
    check(both.any() and ok.any(),'training requires evidence contrasts')
    counts = sites.eligible.sum(-1)[ok]
    starts = torch.cat((counts.new_zeros(1),counts.cumsum(0)[:-1]))
    grid = torch.arange(int(counts.max()),device=y.device)
    valid = grid[None]<counts[:,None]
    gather = torch.where(valid, starts[:,None]+grid[None], 0)
    # No padded entry is visible in the maximum or the gradient.
    x = sites.x[gather]
    p = yes[sites.idx][gather] & valid
    n = no[sites.idx][gather] & valid
    check(torch.equal(p.any(1)&n.any(1),both[ok]),'packed groups')
    return (x,valid,p,n,both[ok],y[ok].float())


def objective(net, batch):
    x,valid,p,n,both,y = batch
    raw = net(x)
    def peak(mask):
        return raw.masked_fill(~mask[...,None], -torch.inf).amax(1)
    risk = peak(valid)
    bce = F.binary_cross_entropy_with_logits(risk,y[:,None].expand_as(risk),
                                             reduction='none').mean(0)
    gap = peak(p)[both]-peak(n)[both]
    rank = F.softplus(-gap).mean(0)
    return bce.sum()+rank[1:].sum(), torch.stack((bce,rank))


def learn(sites,active,label,y):
    batch = padded(sites,active,label,y)
    net = Pool().to(y.device)
    optim = torch.optim.AdamW(net.parameters(),lr=.03,weight_decay=.01)
    traces = []
    for _ in range(STEPS):
        optim.zero_grad(set_to_none=True)
        loss,stats = objective(net,batch)
        loss.backward()
        optim.step()
        traces.append(stats.detach())
    trace = torch.stack(traces)
    check(torch.isfinite(trace).all() and all(torch.isfinite(z).all() for z in net.parameters()),
          'finite pool')
    return net.eval().requires_grad_(False),trace.cpu().tolist(),dict(
        eligible=len(batch[-1]),contrasts=int(batch[-2].sum()),all_actions=y.numel(),
        with_true=int(batch[2].any(1).sum()),with_false=int(batch[3].any(1).sum()))


@torch.no_grad()
def infer(sites,net):
    values = controls(sites)
    local = net(sites.x).sigmoid()
    for j,name in enumerate(TRAIN):
        row = torch.zeros_like(sites.mass)
        row[sites.idx] = local[:,j]
        values[name] = row
    return values
