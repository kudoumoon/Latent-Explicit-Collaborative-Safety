"""A conditional redistribution inside the history part of joint attention.

Inputs precede the inverse ProPE transform. The ordinary and camera branches
are independent batch entries. The original SDPA result is never recomputed
or substituted; only specified query rows can receive an additive correction.
"""
from contextlib import contextmanager
from math import sqrt


def require(x, why):
    if not x:
        raise ValueError(why)


def _fp64_reference(row, keys, vh, start, selected, mode):
    """Single-row independent calculation with direct probability reweighting."""
    import torch
    n = vh.size(-2)
    z = torch.einsum('bhc,bhkc->bhk', row.double(), keys.double()) / sqrt(row.size(-1))
    p = (z-z.amax(-1, keepdim=True)).exp()
    p /= p.sum(-1, keepdim=True)
    h = p[..., start:start+n]
    mass = h.sum(-1)
    w = h[..., selected]
    if mode == 'uniform':
        w = torch.ones_like(w)
    replacement = torch.zeros_like(h)
    replacement[..., selected] = w / w.sum(-1, keepdim=True) * mass.unsqueeze(-1)
    contribution = torch.einsum('bhk,bhkc->bhc', h, vh.double())
    diff = torch.einsum('bhk,bhkc->bhc', (replacement-h)*.5, vh.double())
    return mass, contribution, diff


def _verify(actual, expected):
    import torch
    error = (actual.double()-expected).abs()
    require(torch.all(error <= 5e-4+5e-4*expected.abs()).item(), 'FP64 row verification')
    return error.max().item()


def delta_rows(q, keys, vh, start, selected, mode, chunk=16):
    """q [branch, head, row, d], keys [text, history, current], vh only history.

    Return 0.5 * (m * selected_value - original_history_contribution).
    Accumulations use FP32 with no TF32 or active autocast. Padded slots have
    zero probability, never a token from another row.
    """
    import torch
    b, h, r, width = q.shape
    n = vh.size(-2)
    require(keys.shape[:2] == vh.shape[:2] == (b, h) and
            width == keys.shape[-1] == vh.shape[-1] and keys.shape[2] >= start+n
            and start >= 0 and mode in ('qk', 'uniform') and chunk > 0
            and r == len(selected) > 0 and all(s and s == sorted(set(s)) and
            0 <= s[0] <= s[-1] < n for s in selected), 'attention dimensions or support')
    require(not q.is_cuda or not torch.backends.cuda.matmul.allow_tf32, 'TF32 enabled')
    with torch.autocast(device_type=q.device.type, enabled=False):
        k = keys.float().transpose(-1, -2)
        v = vh.float()
        diffs, masses = [], []
        for lo in range(0, r, chunk):
            subset = selected[lo:lo+chunk]
            length = max(map(len, subset))
            idx = torch.tensor([s+[-1]*(length-len(s)) for s in subset], device=q.device)
            mask = idx < 0
            idx = idx.clamp_min(0).expand(b, h, -1, -1)
            logits = (q[:, :, lo:lo+chunk].float() @ k)*(1/sqrt(width))
            require(logits.dtype == torch.float32, 'unexpected logit dtype')
            p = logits.softmax(-1)[..., start:start+n]
            mass = p.sum(-1)
            previous = p @ v
            dist = logits[..., start:start+n].gather(-1, idx)
            if mode == 'uniform':
                dist = torch.zeros_like(dist)
            w = dist.masked_fill(mask, -torch.inf).softmax(-1)
            # A sentinel beyond n ensures a padded slot cannot overwrite token zero.
            cond = p.new_zeros((*p.shape[:-1], n+1))
            cond.scatter_(-1, idx.masked_fill(mask, n), w)
            diff = .5*(mass.unsqueeze(-1)*(cond[..., :n] @ v)-previous)
            if lo == 0:
                expected = _fp64_reference(q[:, :, 0], keys, vh, start, selected[0], mode)
                audit = [_verify(x, y) for x, y in
                         zip((mass[:, :, 0], previous[:, :, 0], diff[:, :, 0]), expected, strict=True)]
            diffs.append(diff)
            masses.append(mass)
        diff, mass = torch.cat(diffs, 2), torch.cat(masses, 2)
        require(torch.isfinite(diff).all().item() and
                ((mass >= 0) & (mass <= 1.00001)).all().item(), 'nonfinite update or mass')
        return diff, mass, audit


def apply_rows(native, q, keys, vh, start, pairs, mode, zero=False):
    """Apply an isolated update to outputs [branch, position, heads*dim]."""
    import torch
    b, h, size, width = q.shape
    require(native.shape == (b, size, h*width), 'output size')
    if not pairs:
        return native, dict(targets=0, zero=zero, nonzero=0, total=0)
    positions, selected = map(list, zip(*pairs, strict=True))
    require(positions == sorted(set(positions)) and 0 <= positions[0] <= positions[-1] < size,
            'invalid target position')
    idx = torch.tensor(positions, device=native.device)
    diff, mass, audit = delta_rows(q.index_select(2, idx), keys, vh, start, selected, mode)
    with torch.autocast(device_type=q.device.type, enabled=False):
        before = native.index_select(1, idx).view(b, len(idx), h, width).transpose(1, 2)
        proposal = (before.float()+diff).to(native.dtype)
        require(torch.isfinite(proposal).all().item(), 'nonfinite rounded output')
        applied = proposal.float()-before.float()
        result = native
        if not zero:
            result = native.clone()
            result.index_copy_(1, idx, proposal.transpose(1, 2).reshape(b, len(idx), h*width))
        info = dict(targets=len(idx), zero=zero, fp64_max=audit,
                    mass_per_head=mass.mean(-1).tolist(), mean_mass=mass.mean().item(),
                    mass_range=[mass.min().item(), mass.max().item()],
                    delta_rms=diff.square().mean().sqrt().item(),
                    rounded_rms=applied.square().mean().sqrt().item(),
                    nonzero=applied.count_nonzero().item(), total=applied.numel(),
                    changed_rows=(applied.abs().amax((0, 1, 3)) > 0).sum().item())
        return result, info


@contextmanager
def intervene(transformer, pairs, mode, zero=False):
    """One HY query only. Restore the imported symbol even if any check fails."""
    import torch
    from hyvideo.commons.parallel_states import get_parallel_state
    from hyvideo.commons.infer_state import get_infer_state
    from hyvideo.models.transformers.modules.attention import sequence_parallel_attention_vision
    previous = transformer.sequence_parallel_attention_vision
    require(previous is sequence_parallel_attention_vision and not get_parallel_state().sp_enabled,
            'unexpected HY dispatch')
    state = get_infer_state()
    require(not state.enable_sageattn or 27 not in state.sage_blocks_range, 'Sage enabled')
    require(not torch.backends.cuda.matmul.allow_tf32, 'unsupported matrix precision')
    events = []

    def wrapped(q, k, v, block_idx=None, kv_cache=None, cache_vision=False):
        outputs = previous(q, k, v, block_idx=block_idx, kv_cache=kv_cache, cache_vision=cache_vision)
        if block_idx != 27:
            return outputs
        a, p, cache = outputs
        require(not cache_vision and not events and not cache and a.shape == p.shape == (1, 6240, 2048)
                and a.dtype == p.dtype == torch.bfloat16, 'unexpected attention branch')
        data = kv_cache[block_idx]
        kh, vh, kt = data['k_vision'], data['v_vision'], data['k_txt']
        require(kh.shape == vh.shape == (2, 16, 6240, 128) and kt.shape[:2] == (1, 16)
                and kt.shape[-1] == 128 and kt.shape[2] > 0 and
                all(t.shape == (1, 6240, 16, 128) for t in (*q, *k, *v)), 'KV layout')
        require(all(t.dtype == torch.bfloat16 for t in (*q, *k, *v, kh, vh, kt)), 'input precision')
        with torch.autocast('cuda', enabled=False):
            query = torch.cat(q, 0).transpose(1, 2)
            keys = torch.cat((kt.expand(2, -1, -1, -1), kh, torch.cat(k, 0).transpose(1, 2)), 2)
            result, record = apply_rows(torch.cat((a, p), 0), query, keys, vh, kt.size(2),
                                        pairs, mode, zero=zero)
            events.append(record)
            if not pairs or zero:
                return outputs
            ordinary, camera = result.chunk(2, 0)
            return ordinary, camera, cache

    transformer.sequence_parallel_attention_vision = wrapped
    try:
        yield events
        require(len(events) == 1, 'missing intervention point')
    finally:
        transformer.sequence_parallel_attention_vision = previous
