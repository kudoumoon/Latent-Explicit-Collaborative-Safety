"""C10-F. Action-only training priors and weighted set coverage, no dev labels."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, vstack

from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from .separability import records, read
from .sparse import CELLS, COST, SIGMA, SLOTS, TOTAL, TRAIN, action_rows, audit

N = SLOTS*CELLS
WIDTHS = {'prior_block': 1, **{kind+'_'+key: 144//cost for kind in ('prior', 'greedy')
                              for key, cost in COST.items()}}


def commands(row, key):
    p = row[0]/'blind'/(key+'.npz')
    require(sha(p) == row[1], 'blind digest')
    with np.load(p, allow_pickle=False) as f:
        return action_rows({k: f[k] for k in ('actions_m', 'ticks')})


def training(rows):
    bank, sources = [], {k: [] for k in ('count', *COST)}
    for j in range(TRAIN):
        key = f'{j:03d}'
        keep, a = commands(rows[key], key)
        bank.append(a)
        data = read(rows[key], key, 'targets')
        for k in sources:
            sources[k].append(csr_matrix(data[k][keep].reshape(33, N) > 0))
    return np.stack(bank), {k: vstack(s, format='csr') for k, s in sources.items()}


def greedy(trials, weight, quota, order, marginal):
    """Maximize incremental covered history weight across slots, with a quota per slot."""
    cols = trials.tocsc()
    transpose = trials.T
    uncovered = weight.copy()
    picks = [[] for _ in range(SLOTS)]
    gain = marginal.copy()
    for _ in range(quota*SLOTS):
        for slot, selected in enumerate(picks):
            if len(selected) == quota:
                gain[slot*CELLS:(slot+1)*CELLS] = 0.
        best = gain.max()
        if best <= 0.:
            break
        tied = np.flatnonzero(gain == best)
        addr = int(tied[np.argmax(marginal[tied])])
        picks[addr//CELLS].append(addr)
        reached = cols.indices[cols.indptr[addr]:cols.indptr[addr+1]]
        uncovered[reached] = 0.
        gain = transpose @ uncovered

    # When no feasible address has positive gain, the secondary key alone orders all ties.
    for slot, selected in enumerate(picks):
        for addr in order[slot]:
            if len(selected) == quota:
                break
            if addr not in selected:
                selected.append(int(addr))
    return np.asarray(picks, dtype=np.int32).ravel()


def query(bank, sources, action):
    require(action.shape == (3,) and np.isfinite(action).all() and np.any(action),
            'expected one non-STOP candidate')
    diff = bank-action
    dist2 = np.einsum('ijk,ijk->ij', diff, diff)
    nearest = dist2.argmin(1)
    idx = np.arange(len(bank))
    weight = np.exp(-dist2[idx, nearest]/(2*SIGMA**2))
    require(weight.sum() > 0. and np.isfinite(weight).all(), 'training weights')
    weight /= weight.sum()
    lookup = bank.shape[1]*idx + nearest
    full = sources['count'][lookup].T @ weight
    result = {'prior_block': np.array([full.argmax()], dtype=np.int32)}
    for key, pixels in COST.items():
        quota = 12//pixels
        trials = sources[key][lookup]
        marginal = trials.T @ weight
        order = np.argsort(-marginal.reshape(SLOTS, CELLS), axis=1, kind='stable')
        order += np.arange(SLOTS)[:, None]*CELLS
        result['prior_'+key] = order[:, :quota].astype(np.int32).ravel()
        result['greedy_'+key] = greedy(trials, weight, quota, order, marginal)
    return result


def propose(bank, sources, keep, actions):
    pred = {k: np.zeros((34, size), dtype=np.int32) for k, size in WIDTHS.items()}
    for j, action in zip(keep, actions, strict=True):
        for name, values in query(bank, sources, action).items():
            pred[name][j] = values
    full = pred['prior_block'][keep]
    require(full.shape == (33, 1) and ((full >= 0) & (full < N)).all(), 'block proposal')
    for name in ('prior', 'greedy'):
        for key, cost in COST.items():
            audit(pred[name+'_'+key][keep], cost)
    return pred


def main(out, *parts):
    with open('docs/goal/E4_67C10/D/runs.csv') as f:
        pins = {r['task']: r['evidence_sha256'] for r in csv.DictReader(f)}
    hashes = [sha(p/'done.json') for p in parts]
    require(hashes == [pins[f'cx27part{i}'] for i in range(3)], 'C10-D provenance')
    rows = records(parts)
    bank, sources = training(rows)
    forecasts = []
    for j in range(TRAIN, TOTAL):
        key = f'{j:03d}'
        forecasts.append(propose(bank, sources, *commands(rows[key], key)))
        if len(forecasts) % 10 == 0:
            print('proposed', len(forecasts), flush=True)
    path = out/'addresses.npz'
    with path.open('xb') as f:
        np.savez(f, **{k: np.stack([x[k] for x in forecasts]) for k in WIDTHS})
    save(out/'done.json', dict(addresses=sha(path), parts=hashes, sigma_m=SIGMA,
                              train=TRAIN, dev=TOTAL-TRAIN, widths=WIDTHS))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
