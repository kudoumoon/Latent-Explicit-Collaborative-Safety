"""C8-C. Readout changes under crossed address and depth weights."""
import numpy as np
from scipy.special import expit, logsumexp, softmax

from experiments.E4_67C2_local.geometry import check
from experiments.E4_67C8B_sources.measure import agrees


def effects(grid):
    (aa, ab), (ba, bb) = grid
    by_address = np.array([ab-bb, aa-ba])  # depth held at b, a
    by_depth = np.array([ba-bb, aa-ab])  # address held at b, a
    interaction = aa-ab-ba+bb
    agrees(by_address[::-1] + by_depth, aa-bb)
    agrees(by_address.mean()+by_depth.mean(), aa-bb)
    return dict(grid=grid.tolist(), address=by_address.tolist(), depth=by_depth.tolist(),
                interaction=float(interaction), mean_address=float(by_address.mean()),
                mean_depth=float(by_depth.mean()), contrast=float(aa-bb))


def cross(log_weights, delta, reverse=False):
    """Rows select reference address weights, columns select local depth responses."""
    check(log_weights.shape == delta.shape and delta.shape[0] == 2 and delta.shape[1] > 0,
          'empty or mismatched common domain')
    check(np.isfinite(log_weights).all() and np.isfinite(delta).all(), 'bad cross inputs')
    ref = log_weights - logsumexp(log_weights, axis=1, keepdims=True)
    sign = -1 if reverse else 1
    return sign * logsumexp(ref[:, None, :] + sign*delta[None, :, :], axis=-1)


def full(logits, shared_mass, outside, grid):
    """Keep each receiver's original scale and its exclusive addresses."""
    score = logits[:, None, None] + np.log(
        shared_mass[:, None, None]*np.exp(grid) + outside[:, None, None])
    check(np.isfinite(score).all(), 'full scores')
    return dict(logit=score.tolist(), prob=expit(score).tolist(),
                alarm=(score >= 0).astype(int).tolist())


def response(z, d, x, base, contributions, support):
    """x has both standardized-H projections before depth weighting."""
    width = d.sum(2)
    live = width > 0
    check(np.array_equal(np.isfinite(z), np.broadcast_to(live, z.shape))
          and np.isneginf(z[:, ~live]).all() and np.isfinite(x).all()
          and (d >= 0).all(), 'masks')
    common = live.all(0)
    check(common.any(), 'no common addresses')
    q = np.divide(d, width[..., None], where=live[..., None], out=np.zeros_like(d, dtype=float))
    delta = np.einsum('rjk,jk->rj', q, x[1] - x[0])
    agrees(delta[live], z[1][live] - z[0][live])
    jdelta = delta[:, common]
    minus = z[0][:, common]
    plus = z[1][:, common]
    forward = cross(minus, jdelta)
    reverse = cross(plus, jdelta, reverse=True)
    direct = logsumexp(plus, axis=1)-logsumexp(minus, axis=1)
    agrees(forward.diagonal(), direct)
    agrees(reverse.diagonal(), direct)
    pi = softmax(z, axis=2)
    mass = pi[:, :, common].sum(2)
    total = base[1] - base[0]
    residual = np.log(mass[0]/mass[1])
    agrees(total, direct + residual)
    agrees(total, logsumexp(z[1], axis=1) - logsumexp(z[0], axis=1))
    outside = (pi[0][:, ~common] * np.exp(delta[:, ~common])).sum(1)
    agrees(outside + mass[0]*np.exp(direct), np.exp(total))
    # Removing the H baseline in the frozen readout leaves camera and width terms.
    no_h = minus - np.einsum('rjk,jk->rj', q[:, common], x[0, common])
    controls = {'uniform': np.zeros_like(minus), 'coverage': np.log(width[:, common]),
                'mean_hidden': no_h}
    control_values = {}
    for name, weight in controls.items():
        diag = cross(weight, jdelta).diagonal()
        control_values[name] = dict(change=diag.tolist(), contrast=float(diag[0]-diag[1]))
    recovered = full(base[0], mass[0], outside, forward)
    for r in range(2):
        agrees(recovered['logit'][r][r][r], base[1, r])
        check(recovered['alarm'][r][r][r] == (base[1, r] >= 0), 'original alarm')
    gain = pi[0] * np.expm1(delta)
    scale = np.divide(total, np.expm1(total), out=np.ones_like(total), where=total != 0)
    agrees(gain * scale[:, None], contributions)
    peaks = []
    for r in range(2):
        c = contributions[r]
        j = int(c.argmax())
        if c[j] <= 0:
            peaks.append(None)
            continue
        replaced = z[1, r].copy()
        replaced[j] = z[0, r, j]
        changed = base[1, r] + logsumexp(replaced)-logsumexp(z[1, r])
        agrees(changed, base[0, r] + np.log(np.exp(total[r])-gain[r, j]))
        peaks.append(dict(common=bool(common[j]), support=bool(support[j]),
                          ties=int((c == c[j]).sum()), count=int(live[r].sum()),
                          positive_share=float(c[j]/c.clip(min=0).sum()),
                          initial_rank=1+int((z[0, r] > z[0, r, j]).sum()),
                          delta_rank=1+int((delta[r, live[r]] > delta[r, j]).sum()),
                          prior=pi[0, :, j].tolist(),
                          local=[float(delta[k, j]) if live[k, j] else None for k in range(2)],
                          removed_logit=float(changed), removed_prob=float(expit(changed)),
                          removed_alarm=int(changed >= 0)))
    return dict(forward=effects(forward), reverse=effects(reverse), controls=control_values,
                shared=int(common.sum()), mass=mass.tolist(), outside=outside.tolist(),
                residual=residual.tolist(), original=base.tolist(), full=recovered, peaks=peaks)
