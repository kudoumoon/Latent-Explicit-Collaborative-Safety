"""Linear measurement of exactly the old head inputs on the residual stream."""
import torch
from experiments.E4_52_history_binding.protocol import check
from .manifest import DIMS

S = 30 * 52
N = 4 * S
D = 2048


class Windows:
    """The b33 path uses 4x3 bands. The offset only uses the last 3 time slots."""
    def __init__(self, w, decoder):
        check(w.shape == (13, 2, 3, 3, S) and decoder.shape == (D, 12), "camera and time axes")
        w = torch.as_tensor(w, device=decoder.device, dtype=torch.float64).reshape(13, 18, S)
        w = w - w.mean(-1, keepdim=True)
        self.rows = [w[0]] + [v.flatten(0, 1) for v in w[1:].reshape(3, 4, 18, S)]
        self.decoder = decoder
        self.w4 = torch.stack([w[0], *w[1:].reshape(3, 4, 18, S).mean(1)])

    def measure(self, x):
        """x[native time, token, channel], with centering moved to fixed windows."""
        x = x.reshape(4, S, D).double()
        base = torch.bmm(self.w4, x)
        colors = (x[1:] @ self.decoder).reshape(3, S, 4, 3)
        by_frame = (colors - colors.mean(2, keepdim=True)).permute(0, 2, 1, 3)
        w = torch.stack(self.rows[1:]).reshape(3, 4, 18, S)
        c = (w @ by_frame).mean(1)
        return self.join(base, c)

    @staticmethod
    def join(base, c):
        def rows(z):
            return z.reshape(*z.shape[:-3], -1, 6, 3, z.shape[-1]).transpose(-4, -3).flatten(-3)
        b, v = rows(base), rows(c)
        check((b.shape[-1], v.shape[-1]) == DIMS, "linear feature widths")
        return torch.cat((b, v), dim=-1)

    def summarize(self, blocks):
        """Each list entry is [parts, 18 or 72, D], after output projections and gates."""
        phased = torch.stack(blocks[1:], dim=1).reshape(len(blocks[0]), 3, 4, 18, D)
        b = torch.cat((blocks[0][:, None], phased.mean(2)), dim=1)
        colors = (phased @ self.decoder).unflatten(-1, (4, 3))
        c = colors.diagonal(dim1=2, dim2=4).mean(-1) - colors.mean((2, 4))
        return self.join(b, c)


def split_sources(q, k, v, ref, windows):
    """Reconstruct native AV from the two post-encoding Q,K,V streams separately.

    Work in FP64, over all receiver positions and all keys including conditions.
    Pool AFTER normalization. Process two heads at a time, never truncate a key.
    """
    heads, length, dim = q.shape
    check(length == N and k.shape == v.shape and k.shape[0] == heads
          and k.shape[1] > N and k.shape[2] == dim and heads*dim == D, "native QKV")
    pooled = [torch.empty((9, len(w), heads, dim), device=q.device, dtype=torch.float64)
              for w in windows.rows]
    audit = []
    native = []
    for left in range(0, heads, 2):
        sel = slice(left, min(left+2, heads))
        qq, kk, vv = (u[sel].double() for u in (q, k, v))
        keys = kk.transpose(1, 2)
        mass = torch.zeros_like(kk[:, -N:, 0])
        kept, slot_mass, drift = [], [], []
        for t, w in enumerate(windows.rows):
            r = slice(t*S, (t+1)*S)
            full = ((qq[:, r] @ keys) * (dim**-.5)).softmax(dim=-1)
            ref_t = ref.reshape(N, heads, dim)[r, sel].transpose(0, 1).double()
            change = (full @ vv) - ref_t
            drift.append(torch.stack([change.square().sum((1, 2)), ref_t.square().sum((1, 2)),
                                      change.abs().amax((1, 2))], dim=1))
            # Left-multiplying by the fixed linear windows avoids an N x N trace on disk.
            av = full[:, :, -N:]
            mass += av.sum(1)
            slot_mass.append(av.sum(1).unflatten(-1, (4, S)).sum(2)/S)
            kept.append(w @ full)
            del full, av
        vis = mass.sum(-1)
        p = mass / vis[:, None]
        data = vv[:, -N:].unflatten(1, (4, S))
        mean_v = (p.unflatten(-1, (4, S)).unsqueeze(-2) @ data).squeeze(-2)
        # sum_i D_is = 0 before any projection
        col = (mass - p*vis[:, None]).abs().amax(-1)
        row = []
        for t, wa in enumerate(kept):
            left_a = wa[:, :, -N:]
            m = left_a.sum(2)
            row.append((m - m*p.sum(1)[:, None]).abs().amax(-1))
            joint = left_a.unflatten(2, (4, S)).transpose(1, 2) @ data
            common = mean_v.unsqueeze(2) * m[:, None, :, None]
            cond = wa[:, :, :-N] @ vv[:, :-N]
            vals = torch.cat([joint-common, common, cond[:, None]], dim=1)
            pooled[t][:, :, sel] = vals.permute(1, 2, 0, 3)
        native.append(torch.stack(slot_mass, dim=1))
        drift = torch.stack(drift)
        audit.append(torch.stack([vis, col, torch.stack(row).amax(0),
                                  drift[:, :, 0].sum(0), drift[:, :, 1].sum(0),
                                  drift[:, :, 2].amax(0)], dim=1))
    audit = torch.cat(audit)
    check(bool((audit[:, 0] > 0).all()) and float(audit[:, 1:3].amax()) < 1e-9,
          "absent visual mass or failure of marginal identities")
    y = ref.reshape(4, S, D)
    messages, err, size = [], [], []
    for t, w in enumerate(windows.rows):
        src = pooled[t].flatten(-2)
        actual = w @ y[t].double()
        err.append((src.sum(0)-actual).square().sum())
        size.append(actual.square().sum())
        messages.append(src)
    return messages, torch.cat(native, 0), audit, torch.stack([sum(err), sum(size)])


def map_sources(pooled, layer, gate, matrix, windows):
    """Projection and gate are constant within a receiver time slot. Bias enters once."""
    projected = []
    weight = layer.weight.double()
    bias = layer.bias
    for t, data in enumerate(pooled):
        if matrix is not None:
            data = (data.unflatten(-1, (D//4, 4)) @ matrix[t].double().T).flatten(-2)
        z = data @ weight.T
        # A bias is spatially constant. Keep its exact floating-point window sum.
        b = torch.zeros_like(z[0]) if bias is None else (
            windows.rows[t].sum(1)[:, None] * bias.double()[None, :])
        projected.append(torch.cat([z, b[None]], 0)*gate[t].double())
    return windows.summarize(projected)
