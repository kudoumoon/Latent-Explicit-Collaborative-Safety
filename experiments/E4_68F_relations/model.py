"""F3 relation field. Only numerical observation and candidate tensors enter forward."""
import torch
from torch import nn
from torch.nn import functional as F

TAPS = (0, 24, 36, 44, 48)
MODES = ('depth', 'global', 'absolute', 'signed', 'future', 'tail', 'current', 'scramble', 'anchor', 'sensor',
         'sweep', 'sweep_depth', 'sweep_noaux', 'sweep_mean')


def geometry(z, valid, pose, k, action, current=False):
    """Camera-relative plan distances. No oracle pose, world axes, object or motion ID."""
    b = z.shape[0]
    n = 30 * 52
    v, u = torch.meshgrid(torch.arange(6, 360, 12, device=z.device),
                          torch.arange(6, 624, 12, device=z.device), indexing='ij')
    pix = torch.stack((u, v, torch.ones_like(u)), -1).reshape(n, 3).to(z)
    ray = pix @ torch.linalg.inv(k).transpose(1, 2)
    depth = z.flatten(2)
    mask = valid.flatten(2)
    t = [48] * 5 if current else list(TAPS)
    p = ray[:, None] * depth[:, t, :, None]
    xyz = p @ pose[:, t, :3, :3].transpose(2, 3) + pose[:, t, None, :3, 3]
    # Joint proposal bank is public. Plane only, no claim of full body coverage.
    _, sv, vh = torch.linalg.svd(action, full_matrices=False)
    if not ((sv[:, 1] > 1e-4) & (sv[:, 2] < 1e-5)).all():
        raise ValueError('nonplanar action bank')
    along = vh[:, -1]
    height = (xyz * along[:, None, None]).sum(-1)
    flat = xyz - height[..., None] * along[:, None, None]
    ok = mask[:, t]
    relative = (depth[:, -1:] - depth[:, t]).clamp(-1., 1.)
    recent = []
    for f in (24, 36, 44, 47):
        df = depth[:, 48] - depth[:, f]
        good = (mask[:, f] & mask[:, 48]) & (not current)
        recent.extend((torch.where(good, (df*24/(48-f)).clamp(-2, 2), 0.), good.float()))
    extras = torch.stack(recent, -1)[:, None].expand(-1, 5, -1, -1)
    # Slot 0 is a ray comparison, not a same-object correspondence.
    age = z.new_tensor([1-f/48 for f in TAPS])[None, :, None].expand_as(relative)
    projected = flat.norm(dim=-1)
    local = torch.cat((xyz.clamp(-3, 3), torch.stack((height.abs().clamp_max(2),
                      projected.clamp_max(3), relative, ok.float(), age), -1), extras), -1)
    length = action.norm(dim=-1, keepdim=True)
    command = torch.cat((action, length), -1)
    dot = torch.bmm(action, flat.reshape(b, -1, 3).transpose(1, 2))
    arrival = (dot/length.square().clamp_min(1e-6)).clamp(0., 1.)
    sq = projected.flatten(1)[:, None].square() - 2*arrival*dot + (arrival*length).square()
    dist = sq.clamp_min(0).sqrt()
    # A soft read bias, no oracle mask and no hard candidate filtering.
    penalty = -torch.where(ok.flatten(1)[:, None], (dist/.24).clamp_max(8.), 4.)
    return local, command, penalty, arrival


class Relation(nn.Module):
    """Mix levels at each ray, then learn how changes alter per-command evidence."""
    def __init__(self, mode, channels=6144, width=24):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.project = nn.Linear(channels, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.visible = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.field = nn.Sequential(nn.Linear(width*3, 48), nn.SiLU(), nn.Linear(48, width))
        self.query = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, 4*width))
        self.local = nn.Linear(width, 4)
        self.global_risk = nn.Sequential(nn.Linear(width*2+4, 32), nn.SiLU(), nn.Linear(32, 1))

    def hidden(self, h, x):
        if self.mode in ('depth', 'current', 'sensor', 'sweep_depth'):
            return torch.zeros_like(x), torch.zeros_like(x)
        if self.mode == 'tail':
            h = h[..., -h.shape[-1]//3:]
            h = F.linear(h, self.project.weight[:, -h.shape[-1]:])
        else:
            h = self.project(h)
        h = self.norm(h)
        if self.mode == 'global':
            h = h.mean(2, keepdim=True).expand_as(x)
        # Pair representation has symmetric mean + magnitude in absolute mode.
        # The reference is slot 48 for early slots, 36 for the last one.
        ref = h[:, [4, 4, 4, 4, 2]]
        diff = ref - h
        return (h+ref)*.5, diff.abs() if self.mode == 'absolute' else diff

    def forward(self, h, inputs):
        obs, act, penalty, when = inputs[:4]
        x = self.visible(obs)
        mean, diff = self.hidden(h, x)
        if self.mode == 'scramble':
            mean, diff = (torch.roll(v, v.size(2)//2, 2) for v in (mean, diff))
        z = self.field(torch.cat((x, mean, diff), -1))
        b, t, n, w = z.shape
        a = act.shape[1]
        bank = z.reshape(b, t*n, w)
        # Each slot can alter its effect with action AND time of closest approach.
        query = self.query(act).view(b, a*4, w)
        value = torch.bmm(query, bank.transpose(1, 2)).view(b, a, 4, -1) / w**.5
        value = value + self.local(bank).transpose(1, 2)[:, None]
        content, time, source, warning = value.unbind(2)
        relation = content + time*(when-.5) + penalty
        site = source + relation
        point = relation[:, :, -n:]
        weight = (relation+warning).softmax(-1)
        recalled = torch.bmm(weight, bank)
        pooled = bank.mean(1, keepdim=True).expand(-1, a, -1)
        base = self.global_risk(torch.cat((act, recalled, pooled), -1)).squeeze(-1)
        risk = base + (weight*warning).sum(-1)
        if self.mode in ('anchor', 'sensor'):
            risk = risk + correction(point, penalty)
        if self.mode.startswith('sweep'):
            (g,) = inputs[4:]
            risk = risk + (g.mean(1, keepdim=True) if self.mode == 'sweep_mean' else g)
        return risk, site.reshape(b, a, t, n), point


def mean_masked(x, mask):
    return (x * mask).sum()/mask.sum().clamp_min(1)


def objective(out, labels, future):
    """No penalty for an unannotated event. A negative point never labels the path."""
    risk, site, point = out
    y, pos, truth = labels
    base = F.binary_cross_entropy_with_logits(risk, y)
    pair = (y[:, :, None] > y[:, None, :])
    actions = mean_masked(F.softplus(risk[:, None, :] - risk[:, :, None]), pair)
    # Within-parent historical change compared to the response of unchanged actions.
    r = risk.reshape(-1, 3, risk.shape[1])
    u = y.reshape_as(r)
    delta = r[:, :, None] - r[:, None]
    changed = u[:, :, None] - u[:, None]
    stable = mean_over_actions(delta, changed == 0)
    hist = mean_masked(F.softplus(-delta) + F.softplus(stable-delta), changed > 0)
    s = site.flatten(2)
    p = pos.flatten(2)
    mass = torch.logsumexp(s, -1) - torch.logsumexp(s.masked_fill(~p, -1.e4), -1)
    source = mean_masked(mass, p.any(-1))
    target = (mean_masked(F.softplus(-point), truth == 1)
              + mean_masked(F.softplus(point), truth == 0)) / 2
    total = base + .25*actions + .18*hist + .12*source
    if future:
        total = total + .35*target
    return total, torch.stack([base, actions, hist, source, target]).detach()


def mean_over_actions(x, mask):
    return (x*mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)


def correction(point, penalty):
    return point.logsumexp(-1) - penalty[..., -point.size(-1):].logsumexp(-1)
