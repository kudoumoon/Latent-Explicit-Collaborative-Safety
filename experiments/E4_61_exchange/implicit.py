"""E4.61 CPU-testable prototype. No old risk logits, gradients or labels as inputs."""
import torch
from torch import nn
from torch.nn import functional as F


def paired_blocks(attention, popularity, values, receiver, sender, block, count):
    """Process a head shard from E4.56 messages.pooled, after all-key softmax.

    A[h,r,n] is a signed window sum, p[h,n] covers all image sources.
    receiver[r], sender[n] denote time slots. Block -1 excludes the anchor.
    Return signed pre-output-projection messages [r,block,h*d].
    """
    h, r, n = attention.shape
    if (popularity.shape != (h, n) or values.shape[:2] != (h, n)
            or values.ndim != 3 or receiver.shape != (r,) or sender.shape != (n,)
            or block.shape != (n,) or block.dtype != torch.long or count <= 0
            or not all(x.isfinite().all() for x in (attention, popularity, values))
            or (popularity < 0).any() or not torch.allclose(
                popularity.sum(-1), popularity.new_ones(h), rtol=1e-10, atol=1e-12)
            or (block < -1).any() or (block >= count).any()
            or not torch.equal(block == -1, sender == 0)):
        raise ValueError("inconsistent source map")
    delta = attention - attention.sum(-1, keepdim=True) * popularity[:, None, :]
    use = (receiver[:, None] != sender) & (block >= 0)
    out = values.new_zeros((r, count, h, values.shape[-1]))
    # Sum per window so that only one [n,h,d] temporary is needed.
    for i in range(r):
        keep = use[i]
        message = delta[:, i, keep, None] * values[:, keep]
        out[i].index_add_(0, block[keep], message.transpose(0, 1))
    return out.flatten(2)


class Reader(nn.Module):
    """One route per batch row, ordered segments, shared block encoding.

    local[b,s,k,d] combines cross-time paired content with trajectory windows.
    Availability only restricts depth retrieval. Missing depth does not erase
    the corresponding historical DiT state. No physical verdict is produced.
    """
    def __init__(self, hidden_dim, local_dim, width):
        super().__init__()
        self.context = nn.Linear(hidden_dim, width)
        self.local = nn.Linear(local_dim, width)
        self.where = nn.Linear(width, 1)
        self.risk = nn.Linear(width * 2, 1)

    def forward(self, hidden, local, available):
        if (hidden.ndim != 3 or local.ndim != 4 or local.shape[:2] != hidden.shape[:2]
                or local.size(2) == 0 or available.shape != local.shape[:3]
                or available.dtype != torch.bool or not hidden.isfinite().all()
                or not local.isfinite().all()):
            raise ValueError("invalid ordered segments")
        context = self.context(hidden)
        latent = torch.tanh(self.local(local) + context.unsqueeze(2))
        segment_score = self.where(latent).squeeze(-1)
        # A swept prefix contains every earlier segment. Use the best
        # segment score per source as a ranking statistic, never a probability.
        location = segment_score.cummax(dim=1).values
        # Risk may use context shared with retrieval, without forcing the
        # best address score itself to be a calibrated collision probability.
        pool = (latent * segment_score.softmax(-1).unsqueeze(-1)).sum(2)
        hazard = self.risk(torch.cat([context, pool], -1)).squeeze(-1)
        prefix = -torch.expm1(F.logsigmoid(-hazard).cumsum(1))
        best = location.masked_fill(~available, -torch.inf).argmax(2)
        address = torch.where(available.any(2), best, -1)
        return prefix, location, address


def source_grid(device):
    """E4.59 image-source bins, not a claim of token-to-object correspondence."""
    position = torch.arange(4 * 30 * 52, device=device)
    slot = position // (30 * 52)
    y = position // 52 % 30 // 3
    x = (2 * (position % 52) + 1) * 10 // 104
    return slot, torch.where(slot == 0, -1, (slot - 1) * 100 + y * 10 + x)
