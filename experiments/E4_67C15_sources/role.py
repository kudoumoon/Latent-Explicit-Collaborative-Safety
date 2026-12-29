"""C15-D1. Freeze two per-address readouts. Never open development targets."""
from pathlib import Path
import io
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import KEYS, PINS, _canonical, _checked, _npz
from experiments.E4_67C14_relations import affinity, targets, transport
from experiments.E4_67C14_relations.link import proximity
from .tokens import FIELD, MOVE, NAMES, DIMS, layout

N = transport.TRAIN
HEADS = ('role', 'proof')
MODES = ('base', 'geo', *NAMES[:-1])
RIDGE = transport.RIDGE


def supervision(role, gap, proof):
    """Address events. Absent/ambiguous proxies cannot be a positive source."""
    require(role.ndim == 2 and gap.shape == (len(role), 2, proof.shape[1])
            and proof.shape == (len(role), gap.shape[-1], role.shape[1])
            and proof.dtype == bool and np.isin(role, [-1, 0, 1]).all()
            and (np.isfinite(gap) | np.isposinf(gap)).all(), 'role target layout')
    hit = gap < -.001
    source = ((role[:, None, :] == 0) & hit[:, 0, :, None]
              | (role[:, None, :] == 1) & hit[:, 1, :, None])
    require(not (proof & ~source).any(), 'direct evidence without its penetrating role')
    return np.stack((source, proof), -1).transpose(0, 2, 1, 3)


def training(folder, ids):
    stamp = check(folder, transport.A)
    require(stamp['prep'] == PINS['prep1'] and stamp['archive'] == targets.G2, 'A provenance')
    x = _npz(folder/'train.npz', stamp['train']['data'], targets.FIELDS)
    require(ids.shape == (N, 144) and x['proof'].shape == (N, 34, 2340)
            and x['proof'].dtype == np.uint8
            and np.take_along_axis(x['valid'], ids, 1).all(), 'A training addresses')
    role = np.take_along_axis(x['role'], ids, 1)
    byte = np.take_along_axis(x['proof'], ids[:, None]//8, 2)
    proof = (byte & (128 >> (ids[:, None] % 8))) != 0
    y = supervision(role, x['gap'], proof)
    count = y.sum((0, 1, 2))
    require(((count > 0) & (count < y[..., 0].size)).all(), 'empty train class')
    return y, dict(pairs=y[..., 0].size, positives=count.tolist(),
                   proxies=[int((role == j).sum()) for j in (0, 1)])


def column(folder, records, ids, name):
    """Read one FP64 block at a time, checking the same bytes used for inference."""
    d = DIMS[NAMES.index(name)]
    result = np.empty((*ids.shape, d))
    for i, key in enumerate(KEYS):
        blob = _checked(folder/(key+'.npz'), records[key])
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            require(sorted(f.files) == sorted(('ids', *NAMES))
                    and np.array_equal(f['ids'], ids[i]), 'C15 token address')
            block = f[name]
            require(block.shape == (144, d) and block.dtype == np.float64
                    and np.isfinite(block).all(), 'C15 block '+name)
            result[i] = block
    return result


def design(x, z):
    """One history. Dimensions [address, action, feature]. No access to role labels."""
    pos = x['xyz']
    actions = x['actions'][:, (0, 2)].astype(float)
    offset = z[:, :10].reshape(-1, 5, 2)
    support = z[:, 10, None]
    speed = np.linalg.norm(actions, axis=1)
    shape = (len(pos), len(actions))
    ax, az, length = (np.broadcast_to(a, shape) for a in (*actions.T, speed))
    height = abs(pos[:, 1, None])
    context = (x['score'][:, None], x['time'][:, None], height/(1.+height), support)
    features = [ax, az, length, *[np.broadcast_to(c, shape) for c in context]]
    kernels = []
    for j, path in enumerate((x['cv'], x['quad'], np.zeros_like(offset), offset)):
        known = x['support'][:, j, None] > 0 if j < 2 else np.ones((len(pos), 1), bool)
        dist = proximity(pos, path, actions).transpose(1, 0, 2)
        near = known[..., None]/(1.+(dist/.2)**2)
        peak = near.max(2)
        broad = known/(1.+(dist.min(2)/.6)**2)
        features.extend([*np.moveaxis(near, -1, 0), peak, peak**2, broad, support*peak])
        if j < 2:
            features.append(np.broadcast_to(known, shape))
        kernels.append(broad)
    delta = pos[:, None, (0, 2)]+offset[:, -1, None]-actions
    direc = delta/(.2+np.linalg.norm(delta, axis=2, keepdims=True))
    dx, dz = np.moveaxis(direc*kernels[-1][..., None], -1, 0)
    features.extend([dx, dz, *[c*kernels[-1] for c in context]])
    # A small fixed basis for the 34 responses of an individual address.
    basis = np.stack([np.ones(shape), ax, az, length, *kernels, dx, dz], -1)
    return np.stack(features, -1), basis


def normalize(block, count):
    """In-place C14 trace normalization with statistics from training rows only."""
    train = block[:count]
    mu = train.mean(0)
    block -= mu
    scale = np.sqrt(np.einsum('ij,ij->', train, train)/count)
    require(np.isfinite(scale) and scale > 0., 'degenerate training block')
    block /= scale
    return np.r_[mu, scale]


def ridge(x, y):
    """Independent columns share only a positive definite design matrix."""
    train = x[:len(y)]
    centre = y.mean(0)
    lhs = train.T @ train/len(train)+RIDGE*np.eye(train.shape[1])
    rhs = train.T @ (y-centre)/len(train)
    coef = np.linalg.solve(lhs, rhs)
    err = np.max(abs(lhs @ coef-rhs))
    require(np.isfinite(err) and err < 1.e-10, 'ridge residual')
    return x @ coef+centre, dict(coef=coef, centre=centre, error=err)


def moments(basis, residual):
    """Per-address regularized projection, retaining all action responses."""
    require(basis.shape[:-1] == residual.shape[:-1], 'response axes')
    left = basis.swapaxes(-1, -2)/basis.shape[-2]
    lhs = left @ basis+RIDGE*np.eye(basis.shape[-1])
    rhs = left @ residual
    coef = np.linalg.solve(lhs, rhs)
    require(np.max(abs(lhs @ coef-rhs)) < 1.e-10, 'moment residual')
    return coef


def baseline(x, z, y):
    n, k, m, _ = y.shape
    for i in range(len(z)):
        row = {key: x[key][i] for key in ('xyz', 'actions', 'score', 'time', 'cv',
                                        'quad', 'support')}
        f, b = design(row, z[i])
        if i == 0:
            raw = np.empty((len(z), *f.shape))
            basis = np.empty((len(z), *b.shape))
        raw[i], basis[i] = f, b
    flat = raw.reshape(-1, raw.shape[-1])
    scale = normalize(flat, n*k*m)
    scores, params = ridge(flat, y.reshape(-1, len(HEADS)))
    scores = scores.reshape(len(z), k, m, len(HEADS))
    target = moments(basis[:n], y-scores[:n])
    return scores[n:], basis[n:].copy(), target, dict(scale=scale, **params)


def readout(context, source, target, basis):
    """Map history features to response coefficients. No dev statistics."""
    n = target.shape[0]*target.shape[1]
    blocks = [*context, *([] if source is None else [source])]
    width = sum(b.shape[-1] for b in blocks)
    x = np.empty((blocks[0].shape[0]*blocks[0].shape[1], width))
    start, params = 0, {}
    for i, block in enumerate(blocks):
        end = start+block.shape[-1]
        view = x[:, start:end]
        view[:] = block.reshape(-1, end-start)
        params['scale_'+str(i)] = normalize(view, n)
        start = end
    coef, weights = ridge(x, target.reshape(n, -1))
    forecast = coef[n:].reshape(*basis.shape[:2], *target.shape[2:])
    return basis @ forecast, dict(**params, **weights)


def main(out, bank, move, target, tokens, pin):
    info = check(tokens, pin)
    require(info['bank'] == FIELD and info['pins'] == PINS
            and info['dims'] == dict(zip(NAMES, DIMS)) and sorted(info['records']) == list(KEYS),
            'C15 token provenance')
    meta = check(move, MOVE)
    require((meta['bank'], meta['train'], meta['folds']) == (FIELD, transport.A, transport.MARGIN)
            and meta['methods'] == list(affinity.METHODS), 'C14 motion provenance')
    z = _npz(move/'pred.npz', meta['pred'], affinity.METHODS)['geo']
    x = transport.read_bank(bank, FIELD)
    ids = x['id']
    require(z.shape == (len(KEYS), 144, 11) and z.dtype == np.float64 and np.isfinite(z).all()
            and ids.shape == z.shape[:2] and x['valid'].all(), 'shared geometry')
    for i in range(len(ids)):
        layout(ids[i])
        _canonical(x['actions'][i])
    y, audit = training(target, ids[:N])
    base, basis, response, weights = baseline(x, z, y)
    address = column(tokens, info['records'], ids, 'address')
    blocks = transport.blocks(x)
    context = [blocks['common'], blocks['geo'], address, z]
    scores = [base]
    for mode in MODES[1:]:
        source = None if mode == 'geo' else column(tokens, info['records'], ids, mode)
        residual, params = readout(context, source, response, basis)
        del source
        scores.append(base+residual)
        weights.update({mode+'_'+k: v for k, v in params.items()})
        print(mode, flush=True)
    rank = np.stack(scores).transpose(0, 4, 1, 3, 2)
    require(rank.shape == (len(MODES), 2, 90, 34, 144) and np.isfinite(rank).all(),
            'complete readout')
    with (out/'weights.npz').open('xb') as f:
        np.savez(f, **weights)
    with (out/'scores.npz').open('xb') as f:
        np.savez(f, ids=ids[N:], actions=x['actions'][N:], rank=rank)
    dump(out/'done.json', dict(tokens=pin, field=FIELD, motion=MOVE, train=transport.A,
                               ridge=RIDGE, audit=audit, modes=MODES, heads=HEADS,
                               weights=digest(out/'weights.npz'), data=digest(out/'scores.npz')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:-1]), sys.argv[-1])
