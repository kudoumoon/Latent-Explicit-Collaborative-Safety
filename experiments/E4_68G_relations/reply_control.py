"""Frozen F3-train reply attribution. Scoring only, never a permission or policy input.

python -B -m experiments.E4_68G_relations.reply_control OUT PUBLIC TARGETS REPLIES PRED ...
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.closest import geometry
from .feedback import CHANNELS, SHAPE, digest, targets


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x.astype(float)))


def center_signals(center, k, end):
    """No purchased pixels. Match the shared F first ticket with a single-ray proxy."""
    basis = f.motion_basis(end)
    actions = end @ basis
    y, x = np.divmod(np.arange(f.PATCHES), 52)
    ray = f.rays(12*x+6, 12*y+6, k, basis)
    hints = f.priorities(center, ray, actions, np.ones(len(end)), np.zeros((len(end), f.PATCHES)))
    patch, _ = f.choose('geometry', hints, [], None, None)
    old, mid, hit = (f.projected(z, ray, actions) for z in center)
    refute = ((old & (center[2] > center[0]+f.PASS_M)) |
              (mid & (center[2] > center[1]+f.PASS_M)))
    # Old projected centers can predict border exposure. This is not a measured gap.
    gap = (center[2] == 0) | old | mid
    return patch, np.stack((hit, refute, gap), -1)


def public_inputs(path):
    import torch
    from experiments.E4_68F_relations import learn

    torch.set_num_threads(2)
    with np.load(path, allow_pickle=False) as data:
        g = geometry(data['z'], data['valid'], data['k'], data['action'])
        z = data['z'][:, f.FRAMES].astype(float).reshape(39, 3, -1)
        first, proxy = zip(*(center_signals(*args) for args in zip(z, data['k'], data['action'])))
        # Same FP32 geometry path as training, CPU. Small device-rounding differences are possible.
        penalty = learn.geometry(*learn.arrays(data, torch.device('cpu')))[2][..., -f.PATCHES:]
        local = (penalty + .199/.24)*1.2
        prior = torch.as_tensor(g, dtype=torch.float32).unsqueeze(-1).expand_as(local)
        offset = torch.stack((local, penalty, local*0., prior), -1).numpy()
    return np.asarray(first), np.stack(proxy), offset, sigmoid(g)


def factorized(risk, center, hit):
    return (risk * ~center)[..., None] * (1.-hit)


def controls(truth, proxy, offset, risk):
    """Fit only frequencies, on the same parent-disjoint folds as G.learn."""
    freq = np.empty((len(truth), 1, 1, 4), float)
    conditioned = np.empty_like(truth, dtype=float)
    for fold in range(4):
        val = np.arange(len(truth))//3 % 4 == fold
        train = truth[~val]
        freq[val] = train.mean((0, 1, 2))
        for channel in range(3):
            flag = proxy[..., channel]
            bit = flag[~val]
            counts = np.bincount(bit.ravel().astype(int), minlength=2)
            positives = np.bincount(bit[train[..., channel]].astype(int), minlength=2)
            f.check((counts > 0).all(), 'unrepresented training proxy stratum')
            conditioned[val, ..., channel] = (positives/counts)[flag[val].astype(int)]
    center = proxy[..., 0].any(2)
    conditioned[..., 3] = factorized(risk, center, conditioned[..., 0])
    p = np.clip(freq.astype(np.float32), 1.e-6, 1.-1.e-6)
    fixed = sigmoid(offset + np.log(p/(1.-p)))
    return dict(frequency=np.broadcast_to(freq, truth.shape), frequency_bias=fixed,
                center_geometry=conditioned)


def chosen(values, first):
    return values[np.arange(len(first)), :, first]


def variability(field):
    """One comparison per parent, dispatch and address across its three histories."""
    t = field.reshape(-1, 3, *field.shape[1:])
    changed = t.any(1) & ~t.all(1)
    return dict(triplets=changed.size, different=int(changed.sum()),
                parent_actions=int(changed.any(2).sum()), parents=int(changed.any((1, 2)).sum()))


def evaluate(truth, y, center, first, methods):
    """Count hazards once per action. Average the full grid within each action first."""
    f.check(truth.shape[:2] == y.shape == center.shape and
            np.array_equal(truth[..., 3], (y & ~center)[..., None] & ~truth[..., 0]),
            'residual definition')
    after = chosen(truth[..., 3], first)
    groups = {'all': np.ones_like(y), 'center': center, 'no_center': ~center}
    summary = {}
    for name, mask in groups.items():
        summary[name] = dict(actions=int(mask.sum()), block=int(y[mask].sum()),
                             block_unhinted_before=int((y & ~center & mask).sum()),
                             block_unhinted_after=int(after[mask].sum()),
                             block_new_hint=int((y & ~center & mask & ~after).sum()))
    scores = {}
    for method, (pred, risk) in methods:
        f.check(pred.shape == truth.shape and np.isfinite(pred).all(), 'reply predictions')
        channels = {k: pred[..., i] for i, k in enumerate(CHANNELS)}
        if risk is not None:
            f.check(risk.shape == center.shape and ((risk >= 0) & (risk <= 1)).all(), 'risk')
            channels['factorized'] = factorized(risk, center, pred[..., 0])
        scores[method] = {}
        for field, value in channels.items():
            i = 3 if field == 'factorized' else CHANNELS.index(field)
            squared = (truth[..., i] - value)**2
            grid = squared.mean(2)
            one = chosen(squared, first)
            scores[method][field] = {
                k: dict(grid_brier=float(grid[m].mean()), first_brier=float(one[m].mean()))
                if m.any() else None for k, m in groups.items()}
    return dict(actions=summary, scores=scores,
                same_address={k: variability(truth[..., i]) for i, k in enumerate(CHANNELS[:2])})


def main(out, public, labels, bank, *predictions):
    files = dict(public=digest(public), targets=digest(labels), replies=digest(bank))
    f.check(files['public'] == '4c92345ce3c101508e6085e6be28bfb63a9804305a0b9b7d8713101de2fe02bb'
            and files['targets'] == '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333',
            'F3 training edition')
    first, proxy, offset, g = public_inputs(public)
    with np.load(labels, allow_pickle=False) as data, np.load(bank, allow_pickle=False) as replies:
        y, center = data['y'], replies['center']
        truth = targets(replies, np.arange(39), y)
    f.check(y.sum() == 345 and truth.shape == (*SHAPE, 4)
            and np.array_equal(center, proxy[..., 0].any(2)), 'replay alignment')
    baselines = controls(truth, proxy, offset, g)
    names = [p.stem for p in predictions]
    f.check(names and len(names) == len(set(names)) and not set(names) & baselines.keys(),
            'unique prediction filenames')

    def methods():
        for name, value in baselines.items():
            yield name, (value, None)
        for path in predictions:
            files[path.name] = digest(path)
            with np.load(path, allow_pickle=False) as p:
                yield path.stem, (sigmoid(p['reply']), p['risk'].astype(float))

    result = evaluate(truth, y, center, first, methods())
    out.mkdir(parents=True, exist_ok=True)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(files=files, **result,
                       scope='F3 train. 13 parents, 1326 actions. First ticket from center geometry.',
                       center_geometry='Train-fold rates by local center flag. Residual uses sigmoid(G).',
                       frequency_bias='G explicit offsets plus train-fold logit rates, CPU FP32.',
                       grid_brier='Mean across addresses within each action, then across actions.'),
                  fp, allow_nan=False, indent=2)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
