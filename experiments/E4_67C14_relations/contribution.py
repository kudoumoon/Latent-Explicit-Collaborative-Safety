"""C14-B. Decompose four frozen C13-B2 H readouts at their exact probe cells.

The only cross-history operation is the offline donor contrast after extracting
all single-history terms. No outcome, mesh or actor-motion inputs.
"""
import io
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.umask(0o077)

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray import COLS, ROWS, TILE, addresses
from experiments.E4_67C11_value.ray_extract import (
    CAL, PINS, _canonical, _checked, _npz, _state, admission)
from experiments.E4_67C13_applicability.content import SEEDS, load_weights
from wms.safemove import require

B4 = 'b68b2ef8dc097be4fccab4b5472ce1ba9e203d107241054c3720d76e7ad9ae57'
D3 = '85cab39236ba362888043f1e2806750c553b94e1dfb6f15d16f36c67633744c8'
B1 = '9693749b3dd1bf801ab66e1fc2a99181c18f52bac1d6f9aff5b074f8d2e6d784'
B2 = '246a2306dd92cd7916ef4d4268c89d14df1b054aadea036dd05734a4343ccf92'
MODELS = tuple(f'{mode}_H_{seed}' for mode in ('across', 'dual') for seed in SEEDS)
FIELDS = ('address', 'count', 'probe', 'delta', 'logits', 'donors')
CELLS = ROWS * COLS
TOL = 1.e-10


def donor_order(groups):
    """D3 uses increasing blinded C9 row indices within each three-arm group."""
    require(groups.ndim == 2 and groups.shape[1] == 3 and groups.dtype.kind in 'iu'
            and np.array_equal(np.sort(groups.ravel()), np.arange(groups.size)), 'D3 partition')
    arms = np.sort(groups, axis=1)
    donors = np.empty((2, arms.size), dtype=np.int64)
    for j in (1, 2):
        donors[j-1, arms] = np.roll(arms, -j, axis=1)
    return donors


def coefficients(w, scale):
    """Undo the training transform in logit space, preserving zeroed constants."""
    require(w.ndim == 1 and w.size > 576 and scale.shape == (2, 576)
            and w.dtype == scale.dtype == np.float64 and np.isfinite(w).all()
            and np.isfinite(scale).all(), 'B2 readout schema')
    beta = w[-576:] * scale[1]
    return beta.reshape(2, 9, 2, 16), -np.sum(beta * scale[0])


def read_fit(fit, bridge):
    ref, roster = check(fit, B2), check(bridge, D3)
    require(ref['bank'] == B1 and ref['roster'] == D3 and ref['upstream'][0] == PINS['prep1']
            and roster['writer'] == B4, 'B2 feature provenance')
    table = _npz(bridge/'roster.npz', roster['roster'], ('groups', 'donors', 'scenes', 'actions'))
    donors = donor_order(table['groups'])
    require(donors.shape == (2, 90) and np.array_equal(donors, table['donors'])
            and table['actions'].shape == (90, 34, 3)
            and all(np.array_equal(table['actions'], table['actions'][d]) for d in donors),
            'D3 donor alignment')
    audit = json.loads(_checked(fit/'fits.json', ref['audit']))['stats']
    params = []
    with np.load(io.BytesIO(_checked(fit/'weights.npz', ref['weights'])), allow_pickle=False) as f:
        for model in MODELS:
            block = model.split('_', 1)[1]
            require(audit[model]['inputs'] == ['action', 'past', 'rays', 'static', 'position',
                                               'velocity', block], 'B2 joint design')
            params.append(coefficients(f[model], f['scale_'+block]))
    beta, offset = map(np.stack, zip(*params))
    with np.load(io.BytesIO(_checked(fit/'components.npz', ref['components'])), allow_pickle=False) as f:
        part = np.stack([f[m] for m in MODELS])
    with np.load(io.BytesIO(_checked(fit/'logits.npz', ref['logits'])), allow_pickle=False) as f:
        scores = np.array([[f[m+s] for s in ('', '_donor1', '_donor2')] for m in MODELS])
    require(scores.shape == (4, 3, 90, 34) and part.shape == (4, 90, 34)
            and scores.dtype == part.dtype == np.float64
            and np.isfinite(scores).all() and np.isfinite(part).all(), 'B2 treatment schema')
    return table['actions'], donors, beta, offset, part, scores


def probe_ids(rays):
    """C13-G flat index. A visible probe is in-frustum, independent of depth."""
    visible = rays.visible[..., :12]
    row, col = (z[..., :12]//TILE for z in (rays.row, rays.col))
    ids = np.arange(12)*CELLS + row*COLS + col
    return np.where(visible, ids, -1).astype(np.int32)


def contributions(probe, code, beta):
    """Sum each address's weighted reads, with the original 2 x 6 denominator."""
    require(probe.shape[1:] == (4, 9, 12) and probe.dtype.kind == 'i'
            and ((probe == -1) | (probe//CELLS == np.arange(12))).all()
            and code.shape == (2, 12, ROWS, COLS, 16) and beta.shape == (4, 2, 9, 2, 16)
            and code.dtype == beta.dtype == np.float64
            and np.isfinite(code).all() and np.isfinite(beta).all(), 'C14 probe layout')
    address = np.full((len(probe), 432), -1, dtype=np.int32)
    count = np.zeros_like(address, dtype=np.int16)
    terms = np.zeros((len(beta), *address.shape), dtype=np.float64)
    code = code.reshape(2, -1, 16)
    for a, grid in enumerate(probe):
        arrival, velocity, slot = np.nonzero(grid >= 0)
        ids = grid[arrival, velocity, slot]
        unique, inverse, times = np.unique(ids, return_inverse=True, return_counts=True)
        address[a, :len(unique)] = unique
        count[a, :len(unique)] = times
        for m, w in enumerate(beta):
            # Both modes use the same ordered pair of B4 seeds.
            v = code[m % len(SEEDS), ids]
            weights = w[arrival//2, velocity, slot//6]
            np.add.at(terms[m, a], inverse, np.sum(v*weights, axis=1)/12.)
    return address, count, terms


def extract(job, nets, actions):
    import torch
    from experiments.E4_67C10_evidence.field import normalize

    _canonical(actions)
    name = job.key+'.npz'
    with np.load(io.BytesIO(_checked(job.prep/'geo'/name, job.geo)), allow_pickle=False) as g:
        cal = {k: g[k] for k in CAL}
        require(np.array_equal(g['actions_m'], actions), 'C9 canonical alignment')
    with np.load(io.BytesIO(_checked(job.prep/'vision'/name, job.vision)), allow_pickle=False) as v:
        require(all(np.array_equal(v[k], cal[k]) for k in CAL), 'C9 camera alignment')
    with torch.inference_mode():
        h = normalize(_state(job, cal['K_rgb'])['H'])
        code = np.stack([nets[f'H_{seed}'].encode(h, 'H').numpy() for seed in SEEDS])
    return probe_ids(addresses(**cal, actions_m=actions)), code.reshape(2, 12, ROWS, COLS, 16)


def exchange(probe, terms, donors, offset, part, scores):
    require(all(np.array_equal(probe, probe[d]) for d in donors), 'donor probe mismatch')
    recovered = terms.sum(-1) + offset[:, None, None]
    delta = terms[:, donors] - terms[:, None]
    replay = scores[:, :1] + delta.sum(-1)
    require(np.allclose(recovered, part, atol=TOL, rtol=0), 'C13 component mismatch')
    require(np.allclose(replay, scores[:, 1:], atol=TOL, rtol=0), 'C13 donor logit mismatch')
    errors = dict(component=float(np.max(abs(recovered-part))),
                  treatment=float(np.max(abs(replay-scores[:, 1:]))))
    return delta, errors


def main(out, prep, pilot, full, writer, fit, bridge):
    import torch

    torch.set_num_threads(1)
    actions, donors, beta, offset, part, scores = read_fit(fit, bridge)
    mapping, jobs = admission(prep, pilot, full)
    require(all(mapping[j.key]['split'] == 'dev' for j in jobs[231:]), 'C9 split')
    nets = load_weights(writer)
    codes = {}
    (out/'codes').mkdir(mode=0o700)
    probe = np.empty((90, 34, 4, 9, 12), dtype=np.int32)
    address = np.empty((90, 34, 432), dtype=np.int32)
    count = np.empty_like(address, dtype=np.int16)
    terms = np.empty((len(MODELS), *address.shape), dtype=np.float64)
    for i, job in enumerate(jobs[231:]):
        probe[i], code = extract(job, nets, actions[i])
        address[i], count[i], terms[:, i] = contributions(probe[i], code, beta)
        file = out/'codes'/(job.key+'.npz')
        with file.open('xb') as f:
            np.savez(f, code=code)
        codes[job.key] = digest(file)
        if (i+1) % 10 == 0:
            print(i+1, flush=True)
    delta, errors = exchange(probe, terms, donors, offset, part, scores)
    require(np.array_equal(count.sum(-1), (probe >= 0).sum((2, 3, 4)))
            and np.array_equal(count == 0, address == -1), 'sparse multiplicity')
    with (out/'contribution.npz').open('xb') as f:
        np.savez(f, address=address, count=count, probe=probe, delta=delta,
                 logits=scores[:, 0], donors=donors)
    dump(out/'done.json', dict(pins=PINS, writer=B4, bridge=D3, bank=B1, fit=B2,
                               models=MODELS, codes=codes, data=digest(out/'contribution.npz'),
                               max_error=errors))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
