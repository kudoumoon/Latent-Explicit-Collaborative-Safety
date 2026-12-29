"""Exact frozen kernels and straight-line attribution in their linear input space."""
import numpy as np

from experiments.E4_52_history_binding.protocol import check


class Field:
    """One part of a fixed logit. No probing classifiers or hyperparameter fits."""
    def __init__(self, train, test, alpha, act=None):
        self.weight = .5 if act is not None else 1.
        self.factor = .5 if act is not None else .125
        self.mean = train.mean(0)
        self.scale = np.sqrt(np.square(train-self.mean).sum(1).mean())
        check(self.scale > 0. and train.dtype == test.dtype == np.float64, "training scale")
        self.train = (train-self.mean)/self.scale
        self.test = (test-self.mean)/self.scale
        self.alpha = alpha.copy()
        self.derivative = alpha if act is not None else alpha-alpha.mean()
        tx, hx = self.train, self.test
        if act is not None:
            t, h = act
            center = t.mean(0)
            rms = np.sqrt(np.square(t-center).sum(1).mean())
            self.action = (h-center)/rms
            tx = np.column_stack((tx, (t-center)/rms))
            hx = np.column_stack((hx, self.action))
        else:
            self.action = None
        tr, _ = self.kernel(tx, tx)
        te, self.dist = self.kernel(hx, tx)
        if act is None:
            self.col, self.grand = tr.mean(0), tr.mean()
            for arr in (tr, te):
                arr += self.grand-arr.mean(1, keepdims=True)-self.col
        else:
            tr += 1.
            te += 1.
        self.gram, self.scores = tr, te @ alpha

    def kernel(self, x, y):
        dots = self.weight*(x @ y.T)
        d = self.weight*(np.einsum("ij,ij->i", x, x)[:, None] +
                         np.einsum("ij,ij->i", y, y)[None, :])-2*dots
        check(d.min() >= -1e-8, "negative distance")
        return self.factor*(dots+np.exp(-.5*np.maximum(d, 0.))), d

    def integral(self, i, j, order):
        """Integrate both RBF moments before multiplying by the high-dimensional features."""
        if self.action is not None:
            check(np.array_equal(self.action[i], self.action[j]), "action changes along path")
        left, right = self.test[i], self.test[j]
        steps, w = np.polynomial.legendre.leggauss(order)
        u = ((steps+1)*.5)[:, None, None]
        norm = self.weight*np.square(left-right).sum(1)[:, None]
        dist = ((1-u)*self.dist[i]+u*self.dist[j]-u*(1-u)*norm)
        check(dist.min() >= -1e-8, "path metric")
        exp = np.exp(-.5*np.maximum(dist, 0.))*(.5*w[:, None, None])
        a = self.derivative
        mass = exp.sum(0)*a
        first = (exp*u).sum(0)*a
        g = ((a+mass) @ self.train - (mass-first).sum(1)[:, None]*left -
             first.sum(1)[:, None]*right)
        return g*(self.factor*self.weight/self.scale)

    def dual(self, x, i, j):
        coarse = self.integral(i, j, 32)
        full = self.integral(i, j, 64)
        diff = np.max(abs(full-coarse), axis=1)
        change = x[j]-x[i]
        check(np.isfinite(full).all() and np.isfinite(coarse).all(), "nonfinite gradient")
        error = np.einsum("ij,ij->i", full, change)-(self.scores[j]-self.scores[i])
        return full, full-coarse, diff, abs(error)


def interventions(panel, layout, query):
    """All 12 single-post changes for a given path. X means off both paths."""
    other = {"U": "V", "V": "U"}[query]
    for slot, name in enumerate(("near", "far")):
        for end, move in ((query, "on"), (other, "off")):
            for bg, col in (("X", "X"), ("q", query), ("r", other)):
                state = ["X", "X"]
                state[1-slot] = col
                before = "".join(state)
                state[slot] = end
                yield dict(panel=panel, layout=layout, query=query, post=name,
                           move=move, bg=bg, before=before, after="".join(state))
