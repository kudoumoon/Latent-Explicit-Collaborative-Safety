"""C11-B2. Regress relative single-replacement utility from one observed prefix.

Scores are in training RMS units. They rank addresses within each slot and
cannot be summed to estimate the effect of replacing all twelve at once.
"""
import numpy as np
import torch
from torch import nn

from experiments.E4_67C10_evidence.field import MODES, normalize, rgb_visual
from experiments.E4_67C10_evidence.field_fit import content, SEEDS, STEPS
from experiments.E4_67C10_evidence.sparse import TRAIN
from experiments.E4_67C10_evidence.write_fit import Writer
from wms.safemove import require
from .physical_value import allowed as replacement_mask, CELLS, SLOTS


def targets(values, allowed):
    """Centre Brier + interaction per training history and slot. Ignore fixed sites."""
    require(values.shape == (TRAIN, 2, SLOTS, CELLS) and values.dtype == np.float64
            and np.isfinite(values).all(), 'B1 training values')
    require(allowed.dtype == np.bool_ and np.array_equal(allowed, replacement_mask()),
            'B1 replacement mask')
    y = values.sum(axis=1)
    y[:, ~allowed] = 0.
    y -= y.sum(-1, keepdims=True) / allowed.sum(-1, keepdims=True)
    y[:, ~allowed] = 0.
    scale = float(np.sqrt(np.sum(y*y) / (TRAIN * allowed.sum())))
    require(np.isfinite(scale) and scale > 0., 'degenerate B1 training RMS')
    y /= scale
    return y, scale


class ValueWriter(Writer):
    """Same C10-K features, scalar linear readout and a fixed legal address set."""
    def __init__(self, channels):
        super().__init__(channels)
        self.double()
        # A shared offset is unidentifiable after within-slot centring.
        nn.init.zeros_(self.joint[-1].bias).requires_grad_(False)
        self.register_buffer('allowed', torch.from_numpy(replacement_mask()), persistent=False)

    def forward(self, visual, rays, mode):
        require(mode in MODES and rays.shape == (SLOTS*CELLS, 11)
                and rays.dtype == torch.float64 and visual.shape[:3] == (13, 30, 52)
                and visual.ndim == 4, 'writer inputs')
        raw = super().forward(visual, rays, mode).reshape(SLOTS, CELLS)
        mean = (raw * self.allowed).sum(1, keepdim=True) / self.allowed.sum(1, keepdim=True)
        return (raw - mean) * self.allowed


def _visual(sample, mode):
    rays, packet = sample
    require(mode in MODES, 'unknown writer mode')
    if rays.is_cuda:
        return content(packet, mode)
    # C10-K content pins its allocations to CUDA. Use the same transforms for CPU tests.
    if mode == 'ray':
        return rays.new_zeros((13, 30, 52, 1))
    if mode == 'rgb':
        return normalize(rgb_visual(packet['rgb']))
    return normalize(packet['Z' if mode == 'Z' else 'H'])


def fit(samples, y, mode, seed):
    """One AdamW step per prefix in the fixed C10-K epoch order."""
    require(seed in SEEDS and len(samples) == TRAIN and y.shape == (TRAIN, SLOTS, CELLS)
            and y.dtype == torch.float64 and not y.requires_grad and torch.isfinite(y).all().item(),
            'writer training population or targets')
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    channels = _visual(samples[0], mode).shape[-1]
    net = ValueWriter(channels).to(y.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    count = net.allowed.sum()
    log = []
    for _ in range(STEPS):
        losses = []
        for j in generator.permutation(TRAIN):
            sample = samples[j]
            opt.zero_grad(set_to_none=True)
            scores = net(_visual(sample, mode), sample[0], mode)
            loss = ((scores - y[j]) * net.allowed).square().sum() / count
            require(torch.isfinite(loss).item(), 'nonfinite value writer loss')
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        log.append(losses)
    return net.eval(), log


@torch.no_grad()
def predict(net, sample, mode):
    """Return finite signed scores. The caller applies the B1 address constraint."""
    q = net(_visual(sample, mode), sample[0], mode).cpu().numpy()
    require(q.shape == (SLOTS, CELLS) and q.dtype == np.float64 and np.isfinite(q).all(),
            'invalid value scores')
    return q
