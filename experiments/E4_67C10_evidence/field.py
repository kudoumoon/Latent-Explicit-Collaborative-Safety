"""Score a physical observation at a historical image address, conditional on one motion."""
import torch
from torch import nn
import torch.nn.functional as F


MODES = ('ray', 'rgb', 'Z', 'global_H', 'shift_H', 'H')
WIDTH = 16


def motion_frame(origin, direction, actions):
    """Rotate optical rays into the proposed horizontal direction. No depth queries."""
    length = torch.linalg.vector_norm(actions[:, [0, 2]], dim=1)
    unit = actions[:, [0, 2]]/length.clamp(min=1e-10)[:, None]
    ux, uz = unit[:, 0, None], unit[:, 1, None]
    def turn(a):
        x, y, z = a.reshape(-1, 3).T
        return (ux*x+uz*z, uz*x-ux*z, y.expand(len(unit), -1))
    o, d = turn(origin), turn(direction)
    t = torch.linspace(-1., -1/12, len(origin), device=origin.device, dtype=origin.dtype)
    tick = t.repeat_interleave(origin[0].numel()//3).expand_as(o[0])
    feat = torch.stack((*o, *d, tick, d[1].abs(), d[2].abs(),
                        d[0]*o[1]-d[1]*o[0], (d[0]*o[1]-d[1]*o[0]).abs()), -1)
    return feat, length


class Field(nn.Module):
    """Log odds are nondecreasing in length, with all parameters shared over actions."""
    def __init__(self, channels):
        super().__init__()
        self.ray = nn.Linear(11, WIDTH)
        self.joint = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 2))
        self.appearance = nn.Linear(channels, WIDTH, bias=False)
        self.delta = nn.Linear(3*WIDTH, WIDTH, bias=False)
        with torch.no_grad():
            self.joint[-1].bias.copy_(torch.tensor([-7., 1.], dtype=torch.float64))

    def encode(self, visual, mode):
        if mode == 'global_H':
            visual = visual.mean((1, 2), keepdim=True).expand_as(visual)
        elif mode == 'shift_H':
            visual = visual.roll(visual.shape[2]//2, 2)
        h = self.appearance(visual)
        past = h[:-1]
        # The same feature coordinate does not necessarily track the same object.
        x = torch.cat([past, past-h[1:], past-h[-1:]], -1)
        return self.delta(x).reshape(-1, WIDTH)

    def forward(self, visual, origin, direction, actions, mode):
        feat, length = motion_frame(origin, direction, actions)
        loc = self.encode(visual, mode)
        x = F.silu(self.ray(feat)+loc.unsqueeze(0))
        a, b = self.joint(x).unbind(-1)
        return a+length[:, None]*F.softplus(b)


def nominations(logits, actions):
    p = torch.sigmoid(logits)
    score, index = p.max(1)
    result = torch.stack((index.to(score.dtype), score, p.sum(1)), 1)
    return torch.where((actions == 0).all(1, keepdim=True), 0., result)


def rgb_visual(rgb):
    """Native 49 frames. RGB, and absolute change over each intervening four-tick interval."""
    def split(v):
        return v.reshape(13, 30, 12, 52, 12, 3).transpose(2, 3).reshape(13, 30, 52, -1)
    x = rgb.to(torch.float64)/255.
    diff = (x[1:]-x[:-1]).abs().reshape(12, 4, 360, 624, 3).mean(1)
    total = torch.cat((torch.zeros_like(x[:1]), diff))
    return torch.cat((split(x[::4]-.5), split(total)), dim=-1)


def normalize(x):
    # A continuous scale per vector. No fitting on the development histories.
    x = x.to(torch.float64)
    return x/(1.e-8+x.square().mean(-1, keepdim=True)).sqrt()
