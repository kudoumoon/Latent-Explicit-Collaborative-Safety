"""One proposed history site, with separate supported and unresolved event outcomes."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_68F_relations.score import check
from . import material_model as mm

ARMS = ('geometry', 'hy', 'shifted')
MODES = ('scalar', 'compact', 'motion', 'content', 'scramble', 'binary')
STEPS = 128
DIM = 1 + 11 + 3 + 3 + 9 + 6


def segment_gaps(xyz, move, plane, action):
    """One action per site. move is (n, paths, three past times, xyz)."""
    pts = xyz[:, None, None]
    path = torch.cat((pts.expand(-1, move.shape[1], -1, -1), pts - move.flip(2)), 2)
    projected = (path.flatten(1, 2) @ plane).reshape_as(path)
    up = path - projected
    offsets = action[:, None, None]*action.new_tensor(mm.TIMES)[None, None, :, None]
    delta = projected - offsets
    return mm._closest(delta[:, :, :-1], delta.diff(dim=2),
                       up[:, :, :-1], up.diff(dim=2)).sqrt() - mm.RADIUS


def observed(point, k, depth):
    projection = torch.einsum('ndc,npc->npd', k, point)
    z = projection[..., 2]
    uv = projection[..., :2] / torch.where(z > 0, z, 1.)[..., None]
    inside = (z > 0) & ((uv >= 0) & (uv < point.new_tensor([624., 360.]))).all(-1)
    xy = (torch.where(inside[..., None], uv, 0.) / 12.).floor().long()
    addr = 52*xy[..., 1]+xy[..., 0]
    prior = depth.gather(1, addr)
    seen = inside & (prior > 0)
    error = torch.where(seen, (prior-z)/mm.RADIUS, 0.)
    return addr, seen, torch.stack((inside, seen, error.asinh()), -1)


def historical_features(tokens, h, site, addr, seen, slot):
    """Centre within each frame per layer, compare old vs new. Control shifts old only."""
    now = tokens[h, 4, site]
    def compare(index):
        old = tokens[h[:, None], slot, index]
        similarity = (old * now[:, None]).sum(-1)
        return torch.where(seen[..., None], similarity, 0.)
    return compare(addr), compare((addr-tokens.shape[2]//2) % tokens.shape[2])


def project_tokens(taps):
    check(taps.ndim == 4 and taps.shape[1:] == (5, 1560, 6144), 'HY cache')
    shaped = taps.unflatten(-1, (3, 2048))
    for i in range(len(shaped)):
        row = shaped[i]
        row.copy_(F.normalize(row-row.mean(1, keepdim=True), dim=-1))
    return shaped


def assemble(score, compact, geometry, visual, shifted):
    mark = torch.ones_like(score)
    zeros = torch.zeros_like
    small = torch.cat((mark, compact), -1)
    scalar = torch.cat((mark, score, zeros(compact[..., 1:])), -1)
    def features(prefix, g, v):
        return torch.cat((prefix[:, None].expand(-1, g.shape[1], -1), g, v), -1)
    content = features(small, geometry, visual)
    return torch.stack((features(scalar, zeros(geometry), zeros(visual)),
                        features(small, zeros(geometry), zeros(visual)),
                        features(small, geometry, zeros(visual)), content,
                        features(small, geometry, shifted), content))


@torch.no_grad()
def examples(bank, base, normal, q, gap, source, support, tokens, k, depth, arm):
    """Only the model-selected address is visible. No owner or collision label here."""
    peak, site = support.max(-1)
    site = torch.where(peak > 0, site, -1)
    h, a = torch.where(site >= 0)
    s = site[h, a]
    check(len(h) > 0 and arm in ARMS, 'positive nomination and input arm')
    out = q.new_zeros((len(MODES), *site.shape, 9, DIM))
    # Chunk HY gathers. No extra images or future observations are used.
    for i in range(0, len(h), 192):
        j = slice(i, i+192)
        r, act, t = h[j], a[j], s[j]
        xyz, n = bank.xyz[r, t], normal[r, t]
        motion = q[r, :, t].transpose(1, 2)[..., None]*n[:, None, None]
        last = base[r, 2, t][:, None, None].expand(-1, 9, 1, -1)
        move = torch.cat((motion, last), 2)
        g = segment_gaps(xyz, move, bank.plane[r], bank.action[r, act])
        original = gap[r, act, t]
        check(torch.allclose(g.amin(-1), original, atol=1.e-6, rtol=1.e-6), 'segment sweep')
        compact = torch.cat((source[r, t, None].asinh(),
                             (original < -.001).float().mean(-1, keepdim=True),
                             (-original.sort(-1).values/mm.RADIUS).asinh()), -1)
        geom = [(-g/mm.RADIUS).asinh(),
                ((move*n[:, None, None]).sum(-1)/mm.RADIUS).asinh()]
        aligned, displaced = [], []
        for slot, frame in enumerate((24, 36, 42)):
            addr, seen, obs = observed(xyz[:, None]+move[:, :, slot], k[r], depth[r, frame])
            geom.append(obs)
            if slot < 2:
                if arm == 'geometry':
                    v = u = torch.zeros_like(obs)
                else:
                    v, u = historical_features(tokens, r, t, addr, seen, slot+1)
                    if arm == 'shifted':
                        v, u = u, v
                aligned.append(v)
                displaced.append(u)
        values = assemble(peak[r, act, None], compact, torch.cat(geom, -1),
                          torch.cat(aligned, -1), torch.cat(displaced, -1))
        out[:, r, act] = values
    check(torch.isfinite(out).all(), 'claim features')
    return site, out


def label_states(chosen, local, code):
    """0 none, 1 demonstrated here, 2 active but not demonstrated here, -1 censored."""
    check(local.shape[:2] == chosen.shape == code.shape, 'same actions')
    selected = local.gather(-1, chosen.clamp_min(0)[..., None]).squeeze(-1)
    y = (code >= 2)
    direct = (chosen >= 0) & (selected == 1)
    check(not (direct & ~y).any(), 'evidence contradicts activity')
    result = torch.where(direct, 1, 2*y.long())
    # A -1 local tag can mean wrong identity OR an unknown active point.
    return result, selected


def targets(chosen, local, member, code):
    labels, evidence = label_states(chosen, local, code)
    belongs = member.gather(1, chosen.clamp_min(0)) & (chosen >= 0)
    check(not ((labels == 1) & ~belongs).any(), 'source identity')
    unknown = belongs & (evidence < 0) & (code >= 2)
    return torch.where(unknown, -1, labels)


class Parallel(nn.Module):
    """Six disjoint models, identical initialisation and data order."""
    def __init__(self):
        super().__init__()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for n, m in ((DIM, 24), (24, 12), (12, 3)):
            layer = nn.Linear(n, m)
            self.weights.append(nn.Parameter(layer.weight.detach().T.repeat(len(MODES), 1, 1)))
            self.biases.append(nn.Parameter(layer.bias.detach().repeat(len(MODES), 1, 1)))

    def forward(self, x, present):
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if i == 2:
                x = x.mean(-2)
            shape = x.shape[:-1]
            x = (torch.bmm(x.flatten(1, -2), w)+b).reshape(*shape, -1)
            if i < 2:
                x = F.silu(x)
        direct = x[..., 1].masked_fill(~present, -torch.inf)
        return torch.stack((x[..., 0], direct, x[..., 2]), -1)


def losses(logits, target):
    logp = logits.log_softmax(-1)
    active = torch.logsumexp(logp[..., 1:], -1)
    marginal = torch.where(target == 0, logp[..., 0], active)
    exact = logp.gather(-1, target.clamp_min(0)[None, :, None].expand(len(MODES), -1, -1))[..., 0]
    use = (target[None] >= 0) & (torch.arange(len(MODES), device=target.device)[:, None] != MODES.index('binary'))
    return -torch.where(use, exact, marginal).mean(-1)


def learn(x, chosen, local, member, code, seed):
    # Only train on known absence of fixed danger. Never use this at inference.
    use = (code % 2 == 0)
    target = targets(chosen, local, member, code)[use]
    check((target == 1).any() and (target == 0).any(), 'conditional support')
    counts = {str(v): int((target == v).sum()) for v in (-1, 0, 1, 2)}
    x, present = x[:, use], chosen[use] >= 0
    torch.manual_seed(seed)
    model = Parallel().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for _ in range(STEPS):
        per = losses(model(x, present), target)
        opt.zero_grad(set_to_none=True)
        per.sum().backward()
        opt.step()
        trace.append(per.detach())
    values = torch.stack(trace)
    check(torch.isfinite(values).all() and all(torch.isfinite(p).all() for p in model.parameters()),
          'fit finite')
    return model.eval(), values.cpu().tolist(), counts
