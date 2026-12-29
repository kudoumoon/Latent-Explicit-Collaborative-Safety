"""A small action-conditioned reader for a two-sided, static sweep."""
import torch
from torch import nn


class SideReader(nn.Module):
    def __init__(self, channels, early):
        super().__init__()
        self.kv = nn.Linear(channels, 9)
        self.out = nn.Sequential(nn.Linear(17, 16), nn.Tanh(), nn.Linear(16, 2))
        self.register_buffer('side', torch.tensor([-1., 1.]))
        self.early = early

    def forward(self, x):
        # B×2×4×C -> B×query×side×slot. Both streams survive even in late fusion.
        kv = self.kv(x)
        keys = kv[:, None, ..., 0].expand(-1, 2, -1, -1)
        if self.early:
            keys = keys + self.side[None, :, None, None]*self.side[None, None, :, None]
        p = torch.nn.functional.pad(keys, (0, 1)).softmax(-1)
        z = (p[..., :-1, None]*kv[:, None, ..., 1:]).sum(-2).flatten(2)
        query = self.side[None, :, None].expand(len(x), -1, -1)
        return self.out(torch.cat((z, query), -1)), p


def fit(x, targets, early):
    torch.manual_seed(428)
    model = SideReader(x.shape[-1], early)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    wall, onset = targets.unbind(-1)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        logits, dist = model(x)[0].unbind(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, wall)
        loss = loss + nn.functional.mse_loss(dist[wall.bool()], onset[wall.bool()])
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training')
        loss.backward()
        opt.step()
    return model.eval()


def scale(x, train):
    mean = x[train].mean(0)
    rms = (x[train]-mean).square().mean().sqrt()
    # The deliberately constant action-only control has identically zero content.
    if not rms:
        if x.count_nonzero():
            raise ValueError('no variation in training panel')
        rms = x.new_tensor(1.)
    return (x-mean)/rms, mean, rms
