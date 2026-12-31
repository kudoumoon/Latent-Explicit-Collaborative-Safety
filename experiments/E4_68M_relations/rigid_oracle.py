"""M16 privileged CPU diagnostic. OUT PREP CLOCK SITE. No training or permission.

One proper rigid fit per history and timestamp, before any action is read.
Nearest uses privileged material positions to choose earlier sensor returns.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.compare import PUBLIC
from experiments.E4_68G_relations.feedback import seal
from . import material_sweep, ray_motion


# Same pins as material_fit.CLOCK and probe_edit.SITE without importing torch.
CLOCK = '22dc0feef9d6538a827186aeaa16c2253d520b47f7477882640a7eb5d0fa4041'
SITE = 'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812'
FRAMES = ray_motion.TIMES
TOL = .001


def kabsch(x, y):
    """Return [R|t] for y = R x + t. A noncollinear planar set suffices."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    check(x.shape == y.shape == (len(x), 3) and np.isfinite(x).all()
          and np.isfinite(y).all(), 'correspondences')
    if len(x) == 0:
        return None, 0, np.zeros(3)
    a, b = x.mean(0), y.mean(0)
    u, s, vt = np.linalg.svd((x-a).T @ (y-b))
    tol = 3*np.finfo(float).eps*s[0]
    rank = int((s > tol).sum())
    reflected = np.linalg.det(vt.T @ u.T) < 0
    if rank < 2 or (reflected and s[1]-s[2] <= tol):
        return None, rank, s
    if reflected:
        vt[-1] *= -1
    r = vt.T @ u.T
    check(np.isclose(np.linalg.det(r), 1., rtol=0, atol=1.e-12), 'proper rotation')
    return np.column_stack((r, b-r@a)), rank, s


def inverse_track(x, affine):
    """Current to future from inverse past at frames 42, 36, 24."""
    inv = affine[::-1]
    future = np.einsum('tij,nti->ntj', inv[:, :, :3], x[:, None]-inv[:, :, 3])
    return np.concatenate((x[:, None], future), axis=1)


def nearest(sites, past, old):
    """Per timestamp and site. Row-major ties. No depth or source substitution."""
    y, x = np.divmod(sites[:, None], 52)
    dy, dx = np.indices((15, 15)).reshape(2, -1)-7
    y, x = y+dy, x+dx
    inside = (y >= 0) & (y < 30) & (x >= 0) & (x < 52)
    ids = np.where(inside, 52*y+x, 0)
    xyz = old[:, ids]
    valid = inside[None] & (xyz[..., 2] > 0)
    error = np.linalg.norm(xyz-past[:, :, None], axis=-1)
    choice = np.where(valid, error, np.inf).argmin(-1)
    addr = np.take_along_axis(ids[None], choice[..., None], axis=-1)[..., 0]
    return np.where(valid.any(-1), addr, -1)


def predict(xyz, past, active, action, sampled):
    h, site = np.where(active)
    gap = np.full((len(h), action.shape[1]), np.nan)
    n = (len(active), len(FRAMES))
    fit = np.full((*n, 3, 4), np.nan)
    singular = np.empty((*n, 3))
    rank = np.empty(n, int)
    addr = np.empty((len(h), len(FRAMES)), int)
    error = np.full(addr.shape, np.nan)
    for i, mask in enumerate(active):
        rows = h == i
        x = xyz[i, -1, mask]
        truth = past[i][:, mask]
        if sampled:
            old = xyz[i, :-1]
            ids = nearest(site[rows], truth, old)
        else:
            ids = np.broadcast_to(site[rows], truth.shape[:2])
        addr[rows] = ids.T
        for t, index in enumerate(ids):
            keep = index >= 0
            target = old[t, index[keep]] if sampled else truth[t, keep]
            trans, rank[i, t], singular[i, t] = kabsch(x[keep], target)
            if trans is not None:
                fit[i, t] = trans
                recovered = x @ trans[:, :3].T + trans[:, 3]
                error[rows, t] = np.linalg.norm(recovered-truth[t], axis=-1)
        if np.isfinite(fit[i]).all():
            gap[rows] = material_sweep.sweep(inverse_track(x, fit[i]), action[i])
            check(np.isfinite(gap[rows]).all(), 'sweep')
    return dict(gap=gap, affine=fit, rank=rank, singular=singular, addr=addr, error_m=error)


def label_bits(lower, upper):
    check(np.isfinite(lower).all() and np.isfinite(upper).all()
          and (lower <= upper).all(), 'known active intervals')
    return np.select([upper < -TOL, lower > TOL], [1, 0], default=-1).astype(np.int8)


def evaluate(pred, label, active, code, contact, swap):
    gap = pred['gap']
    ok = np.isfinite(gap)
    hit = gap < -TOL
    known = label >= 0
    wrong = known & ok & (hit != label)
    complete = known.any(1) & (~known | (ok & ~wrong)).all(1)
    positive = (label == 1).any(1)
    usable = np.isfinite(pred['affine']).all(axis=(1, 2, 3))
    h, _ = np.where(active)
    check(np.array_equal(ok.all(1), usable[h]), 'fit availability')
    alarm = np.full(code.shape, -1, np.int8)
    for i in np.flatnonzero(usable):
        alarm[i] = hit[h == i].any(0)
    a, b, c, d = swap.T
    both = (alarm[a, b] == 1) & (alarm[c, d] == 0)
    groups = dict(active_only=code == 2, dual=code == 3, fixed_only=code == 1,
                  free=(code == 0) & ~contact, contact=contact)
    summaries = {}
    for name, mask in groups.items():
        summaries[name] = dict(total=int(mask.sum()), alarms=int((alarm[mask] == 1).sum()),
                               unavailable=int((alarm[mask] < 0).sum()),
                               original_total=int(mask[:, 0].sum()),
                               original_alarms=int((alarm[:, 0][mask[:, 0]] == 1).sum()))
    error = pred['error_m']
    stats = dict(ranks=np.bincount(pred['rank'].ravel(), minlength=4).tolist(),
                 missing_matches=int((pred['addr'] < 0).sum()),
                 unavailable_histories=int((~usable).sum()),
                 past_mae_m=[float(e[np.isfinite(e)].mean()) if np.isfinite(e).any()
                             else None for e in error.T],
                 positive=int((label == 1).sum()), negative=int((label == 0).sum()),
                 unknown=int((~known).sum()), unscored_known=int((known & ~ok).sum()),
                 missed=int((wrong & ~hit).sum()), false=int((wrong & hit).sum()),
                 centres=int(known.any(1).sum()), matched=int(complete.sum()),
                 positive_centres=int(positive.sum()), positive_matched=int((complete & positive).sum()),
                 swap_total=len(swap), swap=int(both.sum()),
                 swap_unavailable=int((~usable[a] | ~usable[c]).sum()),
                 original_swap_total=int((b == 0).sum()), original_swap=int(both[b == 0].sum()),
                 actions=summaries)
    return stats, dict(alarm=alarm, both=both, matched=complete)


def verify(out, folder, pin, filename):
    receipt = folder/'done.json'
    entries = [line.split(None, 1) for line in (out/'dependencies').read_text().splitlines()]
    check([key for key, path in entries if Path(path) == receipt] == [pin]
          and digest(receipt) == pin, 'pinned receipt')
    meta = json.loads(receipt.read_bytes())
    check(meta['files'][filename] == digest(folder/filename), 'sealed input')


def main(out, prep, clock, site):
    verify(out, clock, CLOCK, 'material.npz')
    verify(out, site, SITE, 'sites.npz')
    check(digest(prep/'public.npz') == PUBLIC, 'public edition')
    with np.load(clock/'material.npz', allow_pickle=False) as z:
        check(set(z.files) == {'mask', 'past'}, 'material archive')
        active, past = z['mask'], z['past']
    with np.load(prep/'public.npz', allow_pickle=False) as z:
        frames = (*FRAMES, 48)
        check(np.allclose(z['pose'][:, frames], np.eye(4), atol=1.e-8, rtol=0),
              'stationary camera')
        depth = z['z'][:, frames].reshape(39, 4, 1560).astype(float)
        valid = z['valid'][:, frames].reshape(depth.shape)
        y, x = np.divmod(np.arange(1560), 52)
        pixels = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
        rays = pixels @ np.linalg.inv(z['k'].astype(float)).transpose(0, 2, 1)
        xyz = depth[..., None]*rays[:, None]
        action = z['action'].astype(float)
    check(active.shape == (39, 1560) and active.dtype == bool and active.any(1).all()
          and past.shape == (39, 3, 1560, 3) and np.isfinite(past).all()
          and np.isfinite(xyz).all() and np.array_equal(valid, depth > 0.)
          and not (active & ~valid[:, -1]).any() and action.shape == (39, 34, 3),
          'F3 material coverage')
    results = {key: predict(xyz, past, active, action, key == 'nearest')
               for key in ('truth', 'nearest')}
    with np.load(site/'sites.npz', allow_pickle=False) as z:
        check(np.array_equal(active, z['masks_active']), 'source alignment')
        bounds = [z[k].transpose(0, 2, 1)[active] for k in ('lower_m', 'upper_m')]
        label = label_bits(*bounds)
        panel = {k: z[k] for k in ('component', 'fold', 'code', 'contact', 'swap')}
    a, b, c, d = panel['swap'].T
    check(len(a) == 90 and np.array_equal(b, d) and np.array_equal(action[a], action[c])
          and (panel['code'][a, b] == 2).all() and (panel['code'][c, d] == 0).all(),
          'swap roster')
    h, s = np.where(active)
    ledger = dict(**panel, row=h, site=s, label=label)
    methods = {}
    for key, pred in results.items():
        methods[key], measured = evaluate(pred, label, active, panel['code'],
                                          panel['contact'], panel['swap'])
        ledger.update({key+'_'+k: v for k, v in {**pred, **measured}.items()})
        print(key, methods[key], flush=True)
    path = out/'cases.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **ledger)
    seal(out, clock=CLOCK, site=SITE, public=PUBLIC, frames=FRAMES, methods=methods,
         files={path.name: digest(path)}, script=digest(Path(__file__)),
         scope='Privileged F3 development. True active centres. True past positions or nearest '
               'measured centre within +/-7 cells using true 3D positions, not verified matches. '
               'One transform per timestamp. Inverse poses at .25/.5/1 s, linear point segments. '
               'Unidentifiable fits leave NaN fields and -1 alarms. Unknown local bits excluded '
               'from agreement. Any predicted active centre may trigger a whole-action alarm. '
               'No deployment, decision, execution or guarantee of optimal collision accuracy.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
