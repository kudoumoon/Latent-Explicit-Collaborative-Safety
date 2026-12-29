"""Offline algebraic decomposition of the same stored post-encoding Q,K,V."""
import torch

from experiments.E4_52_history_binding.protocol import check
from .pool import N, D, S

TAGS = ("preference", "value", "order", "common_weight", "common_value", "common_order", "condition")


def pooled(row, sl, windows, device):
    """All keys take part in normalization. No candidate conditions the softmax."""
    q, k, v = [row[key][sl].to(device=device, dtype=torch.float64) for key in "qkv"]
    keys = k.transpose(1, 2)
    columns = torch.zeros_like(k[:, -N:, 0])
    parts = []
    for t, w in enumerate(windows):
        a = ((q[:, t*S:t*S+S] @ keys)*(q.size(-1)**-.5)).softmax(-1)
        parts.append(w @ a)
        columns += a[:, :, -N:].sum(1)
        del a
    p = columns/columns.sum(1, keepdim=True)
    pooled_a = torch.cat(parts, dim=1)
    return (pooled_a[:, :, -N:].contiguous(), p, v[:, -N:].contiguous(),
            pooled_a[:, :, :-N].contiguous() @ v[:, :-N])


def products(left, right):
    """Weight state from 'left', value state from 'right'; output [sender,head,window,d]."""
    a, p, _, _ = left
    v = right[2]
    joint = a.unflatten(2, (4, S)).transpose(1, 2) @ v.unflatten(1, (4, S))
    pop = (p.unflatten(1, (4, S)).unsqueeze(2) @ v.unflatten(1, (4, S)))
    common = a.sum(2)[:, None, :, None]*pop
    return torch.stack((joint-common, common), 0).transpose(1, 2)


def changes(left, right, lo, hi):
    """Symmetric allocation and half the difference between the two possible orderings."""
    new_a = products(right, left)
    new_v = products(left, right)
    delta = hi-lo
    diff = new_a-new_v
    a = (delta+diff)*.5
    v = (delta-diff)*.5
    order = (hi+lo-new_a-new_v)*.5
    z = torch.stack([a, v, order], 1).flatten(0, 1)
    cond = torch.zeros_like(z[:1])
    cond[0, 0] = right[3]-left[3]
    return torch.cat([z, cond], 0)


def upstream(g, decoder, t):
    """g[edge,query,quadrature,channel] -> [edge,query,quadrature,readout,phase,band,D]."""
    base = g[..., t*3*D:(t+1)*3*D].unflatten(-1, (3, D))
    if t == 0:
        return torch.stack([base.unsqueeze(-3), torch.zeros_like(base.unsqueeze(-3))], -4)
    d = decoder.unflatten(1, (4, 3))
    adjoint = (d-d.mean(1, keepdim=True))*.25
    color = g[..., 12*D+(t-1)*9:12*D+t*9].unflatten(-1, (3, 3))
    c = torch.einsum("...bj,dfj->...fbd", color, adjoint)
    return torch.stack([base.unsqueeze(-3).expand_as(c)*.25, c], -4)


def pullback(g, decoder, matrix, gate, weight, heads):
    """Adjoint of original head windows, gate, projection and ProPE output transform."""
    out = []
    for t in range(4):
        h = upstream(g, decoder, t)
        h = (h*gate[t]) @ weight
        if matrix is not None:
            h = (h.unflatten(-1, (-1, 4)) @ matrix[t]).flatten(-2)
        out.append(h.unflatten(-1, (heads, D//heads)))
    return out


def contract(delta, adjoint, edge, sl):
    """Return query,head,receiver,sender,term,readout,quadrature."""
    cursor, table = 0, []
    for t, b in enumerate(adjoint):
        count = 18 if t == 0 else 72
        z = delta[:, :, :, cursor:cursor+count].unflatten(-2, (count//18, 6, 3))
        local = b[edge, ..., sl, :]
        # Messages [term,sender,h,phase,q,band,d]. Gradient [q,ord,field,phase,band,h,d].
        table.append(torch.einsum("kshfqbd,qorfbhd->qhskro", z, local))
        cursor += count
    check(cursor == delta.shape[3], "window census")
    return torch.stack(table, dim=2)
