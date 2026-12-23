"""Paired prefix readout. Arrays have history, direction and length axes."""
import numpy as np


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def design(x, contrast=True):
    if x.ndim != 4 or x.shape[1:3] != (2, 3):
        raise ValueError("paired prefix panel")
    length = np.broadcast_to(np.eye(3), (*x.shape[:3], 3))
    delta = x-x[:, :, :1]
    parts = [length, x, delta]
    if contrast:
        parts.extend((x-x[:, ::-1], delta-delta[:, ::-1]))
    return np.concatenate(parts, axis=-1)


def fit(x, y, ranking=True):
    if x.shape[:3] != y.shape or not np.isfinite(x).all():
        raise ValueError("shape or finite")
    mu, sd = x.mean((0, 1, 2)), x.std((0, 1, 2))
    keep = sd > 1.e-12
    a = (x[..., keep]-mu[keep])/sd[keep]
    a = np.concatenate((np.ones((*y.shape, 1)), a), -1)
    z = (a*(2*y.astype(float)-1)[..., None]).reshape(-1, a.shape[-1])
    weights = np.full(len(z), 1./len(z))
    if ranking:
        diff = y[:, 0].astype(float)-y[:, 1]
        pairs = ((a[:, 0]-a[:, 1])*diff[..., None])[diff != 0]
        if not len(pairs):
            raise ValueError("no discordant pair")
        z = np.vstack((z, pairs))
        weights = np.r_[weights, np.full(len(pairs), 1./len(pairs))]
    reg = np.full(a.shape[-1], .01)
    reg[0] = 0.

    def loss(w):
        return weights @ np.logaddexp(0., -(z @ w))+.5*(reg*w) @ w

    w = np.zeros(a.shape[-1])
    for step in range(60):
        p = sigmoid(-(z @ w))
        grad = reg*w-z.T @ (weights*p)
        if np.abs(grad).max() < 1.e-8:
            return dict(mean=mu.tolist(), scale=sd.tolist(), keep=keep.tolist(),
                        weights=w.tolist(), steps=step, loss=float(loss(w)))
        h = (z.T*(weights*p*(1-p))) @ z+np.diag(reg)
        direction = np.linalg.solve(h, grad)
        for j in range(30):
            move = direction*2.**(-j)
            if loss(w-move) <= loss(w)-.0001*grad @ move:
                w -= move
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("convergence")


def predict(model, x):
    keep = np.array(model["keep"])
    w = np.array(model["weights"])
    z = (x[..., keep]-np.array(model["mean"])[keep])/np.array(model["scale"])[keep]
    return sigmoid(w[0]+z @ w[1:])


def features(terms):
    av, direct, via, ctx, plain, shift, other = np.moveaxis(terms, -1, 0)
    core = [direct, via, ctx]
    full = np.stack(core+[av-plain, av-shift, av-other], -1)
    return dict(action=design(full[..., :0]), single=np.concatenate((design(full[..., :0]), av[..., None]), -1),
                av=design(av[..., None]),
                ctx=design(ctx[..., None]), plain=design(plain[..., None]),
                no_pair=design(np.stack([direct, ctx, plain], -1)),
                core=design(full[..., :3]), solo=design(full, False),
                no_rank=design(full), joint=design(full))


def choose(allowed, priority, scores):
    """At most one candidate per history. Fixed semantic direction tie break."""
    if not (allowed.shape == priority.shape == scores.shape and scores.shape[1:] == (2, 3)):
        raise ValueError("actions")
    if not np.isfinite(scores).all():
        raise ValueError("scores")
    ids = np.arange(6)
    key = lambda x: x.reshape(-1, 6)
    order = np.lexsort((np.broadcast_to(-(ids//3), key(scores).shape),
                        np.broadcast_to(ids%3, key(scores).shape),
                        key(scores), key(priority), key(allowed)), axis=-1)
    return np.where(allowed.any((1, 2)), order[:, -1], -1)
