"""Read the same evidence relation for retrieval and risk. No outcomes in transform."""
import numpy as np
import torch

from experiments.E4_68F_relations.score import check
from .joint import refresh


def local_features(field, edges, valid):
    """Each address has a soft past link and action-specific +/- support in both halves."""
    site = field['site']
    mass = edges['mass'][:, None].expand_as(site)
    local = [field['vote'].tanh(), field['pair'].log1p(), mass, valid.float().expand_as(site)]
    return torch.cat([edges['lift'], torch.stack(local, dim=2)], dim=2)


def tilt(features, site, ids, positive):
    """Train a shared reweighting of sources using only known multi-positive sets.

    Given a supported set, predict an address drawn from the frozen proposal
    conditional on this set. No asserted negative collision labels at other addresses.
    """
    mask = positive.flatten(-2)
    h, a = mask.any(-1).nonzero(as_tuple=True)
    check(len(h) > 0, 'no source supervision')
    loc = ids[h]
    base = site[loc, a].double()
    x = features[loc, a].double()
    target = base.masked_fill(~mask[h, a], -torch.inf).softmax(-1)
    coef = torch.zeros(x.size(1), dtype=x.dtype, device=x.device, requires_grad=True)
    trace = []
    opt = torch.optim.LBFGS([coef], max_iter=50, line_search_fn='strong_wolfe',
                            tolerance_grad=1.e-8, tolerance_change=1.e-12)

    def closure():
        opt.zero_grad()
        s = base+(x*coef[None, :, None]).sum(1)
        value = -(target*s.log_softmax(-1)).sum() + .5*coef.square().sum()
        value.backward()
        trace.append(value.item())
        return value

    opt.step(closure)
    check(torch.isfinite(coef).all() and np.isfinite(trace).all(), 'tilt nonfinite')
    return coef.detach(), trace


def pool(site, content, lift, operation='linked'):
    """Return four half/sign-specific expected contributions, zero for absent support."""
    q = site.softmax(-1)
    peak = lift.amax(-1)
    # Site and content are tied by a source key. The severed control
    # instead integrates content over the unconditioned source distribution.
    if operation == 'sever':
        avg = torch.bmm(content, q[..., None]).transpose(1, 2)
        value = peak[..., None]*avg
    else:
        intensity = q[:, None, :]*lift
        denom = intensity.sum(-1, keepdim=True)
        cond = intensity/torch.where(denom > 0., denom, torch.ones_like(denom))
        value = peak[..., None]*torch.bmm(cond, content.transpose(1, 2))
    return value.flatten(1)


def summarize(site, features, mode):
    n, a, k, t = features.shape
    signal = features[:, :, 4:]
    if mode == 'roll':
        signal = signal.view(n, a, k-4, 5, -1).roll(780, -1).reshape_as(signal)
    if mode == 'sibling':
        signal = signal.view(-1, 3, a, k-4, t).roll(1, 1).reshape_as(signal)
    packed = pool(site.flatten(0, 1), signal.flatten(0, 1),
                  features[:, :, :4].flatten(0, 1), mode)
    return packed.reshape(n, a, -1).double().cpu().numpy()


def fixed_basis(public):
    """Motion-invariant context at the last tap. No scene, dispatch or horizon ID."""
    a = public['action'].astype(float)
    length = np.linalg.norm(a, axis=-1)
    g = public['g'].astype(float)
    sphere = public['sphere'].astype(float)
    valid = public['valid'][:, None, -1560:]
    bias = public['distance'][..., -1560:]
    amount = (valid*np.exp(bias)).mean(-1)
    design = np.stack([np.ones_like(g), length, np.tanh(g), np.tanh(sphere),
                       np.sqrt(amount), length*np.tanh(g)], -1)
    check(np.allclose(design, design[::3].repeat(3, 0), rtol=0., atol=1.e-5),
          'last-frame basis not invariant')
    return design


def receipts(public, book, paid):
    """Update addressed old centre support only. Distinct causes never share a drop bit."""
    old = public['center']
    check(np.array_equal(book['ids'], public['ids']) and
          np.array_equal(book['old'], old[..., :2]) and np.array_equal(book['now'], old[..., 2]),
          'ticket version')
    flags = np.full(book['hit'].shape, paid, dtype=bool)
    retained = refresh(old, book['drop'], flags)
    values = [retained[..., :2].any(-1), retained[..., 2]]
    # Keep the two segments separate, pool across four measured tiles for risk only.
    values += [flags & book[k] for k in ('hit', 'refute', 'unknown', 'fresh_old', 'moving')]
    return np.concatenate([v.mean(2) for v in values], -1), retained


def basis(fixed, center, measured, state, linked):
    """Groups of features share a direction and a half, including interaction terms."""
    strength = center[..., ::2]
    other = measured[..., ::2]
    overlap = np.sqrt(strength*other)
    x = np.concatenate((fixed, center, measured, overlap, state, linked), -1)
    context = np.concatenate((fixed[..., :1], fixed[..., 2:4], strength, overlap,
                              state[..., :4]), -1)
    return x, context
