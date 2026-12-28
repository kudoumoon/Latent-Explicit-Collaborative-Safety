"""C21-D3. Hold the proof, padding and number of reserved columns fixed."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from . import cover as c


def scores(initial, pred):
    """Weight a prospective free proof. The coarse deadline is a time, not a probability."""
    deadline = np.asarray(initial).reshape(2, 3)
    pending = deadline <= c.b.AGE
    require(np.isfinite(deadline).all(), 'coarse receipt')
    h = 1. - pred['H_risk']
    w = dict(cover=np.ones_like(h), pending=pending.astype(float),
             short=pending / np.array(c.d.LENGTHS),
             margin=pending * np.maximum(c.b.AGE - deadline, 0.),
             side_swap=h[::-1], side_mean=np.broadcast_to(h.mean(0), h.shape),
             length_mean=np.broadcast_to(h.mean(1, keepdims=True), h.shape))
    for mode in ('H', 'E', 'opposite_H'):
        v = 1. - pred[mode+'_risk']
        require(v.shape == (2, 3) and ((v >= 0.) & (v <= 1.)).all(), 'risk')
        w[mode] = v
        w['pending_'+mode] = v * pending
    return {k: v.ravel() for k, v in w.items()}


def plan(data, initial):
    selected, trace = {'u832_0': np.tile(np.arange(832), (108, 1))}, {}
    for clock, age in enumerate((c.b.AGE, 0.)):
        prefix = f't{clock}_'
        for i, (axes, before, ids, pred) in enumerate(data):
            banks, prices, lost = c.menu(tuple(axes.ravel()), age)
            trace.setdefault(prefix+'price', []).append(prices)
            trace.setdefault(prefix+'unreachable', []).append(lost)
            for tag, w in scores(initial[i], pred).items():
                key = prefix+tag
                idx = c.opt(prices, w, 208)
                chosen = c.complete(c.b.THETA, banks[idx], 208)
                require(len(np.unique(chosen)) == 208 and chosen.min() >= 0
                        and chosen.max() < 832, 'column budget')
                trace.setdefault(key, []).append([idx, prices[idx], *w])
                selected.setdefault(key, []).append(chosen)
    return {k: np.asarray(v) for k, v in selected.items()}, {k: np.asarray(v) for k, v in trace.items()}


if __name__ == '__main__':
    output = Path(sys.argv[1])
    seals, report = c.wide(*map(Path, sys.argv[1:]), planner=plan)
    dump(output/'done.json', dict(**seals, summary=dump(output/'summary.json', report)))
