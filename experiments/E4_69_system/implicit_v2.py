"""Frozen P1 adapter. The caller binds an aligned public history to one movement."""
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np
import torch

from wms.implicit_v2 import SEEDS, Reading, addresses, summarise, validate_request
from . import hycore, reader, trails
from .core import require

t = hycore.t


@dataclass(frozen=True)
class Prediction:
    reading: Reading
    history: dict
    # For bands.policy. No assumed surface identity or permission to write to memory.
    fields: dict


def _matches(obs, arm, pair, sites):
    delta = obs.offset[0][:, sites]
    look = torch.zeros_like(delta)
    if arm != 'geometry':
        look[:2] = getattr(obs, arm)[0][:, sites]
    x = t.density.match_features(obs.geometry[0][:, sites], delta, look)
    return t.rf.normalise(x.double() @ pair, obs.visibility[0][:, sites]).numpy()


def _score(fixed, support, laws):
    values = []
    for row, law in zip(support, laws, strict=True):
        peak = t.calibrated(row.max(), law).item()
        values.append(fixed + (1. - fixed) * peak)
    return np.array(values)


def _predict(request, bank, obs, fixed, checkpoints, fold, arm, audit):
    valid = bank.valid & obs.visibility.any(-1).all(1)
    require(valid.any().item(), 'no supported neighbourhood')
    fields, hard, soft, laws, pairs = {}, [], [], [], []
    mm = t.rf.mm
    for seed, (source, ck) in zip(SEEDS, checkpoints, strict=True):
        model = t.density.Density(arm, **ck['density'])
        motion, vote = model.weights(obs, source, bank.xyz, np.arange(1))
        q = t.rf.support(bank, source, motion, valid)[0, 0]
        gap = mm.clearance(bank.xyz, motion, bank.plane, bank.action)[:, 0]
        weight = source.sigmoid() * (-gap / mm.RADIUS).sigmoid() * valid
        name = f'{fold}_{seed}_{arm}'
        fields[name] = trails.knots(bank.xyz[0].double().numpy(), motion[0].double().numpy())
        mass = np.stack((weight[0].double().numpy(), vote[0].mean(0).numpy()))
        fields[name + '_mass'] = mass
        hard.append(q)
        soft.append(mass[0] * mass[1])
        laws.append(ck['law'])
        pairs.append(model.pair)
    support = torch.stack(hard)
    result = summarise(_score(fixed, support, laws), support.double().numpy(), np.stack(soft))
    sites = sorted(set((*result.soft_sites, result.hard_site, *result.seed_sites)) - {None})
    history = addresses(sites, t.rf.me.align.window('cpu')[0].numpy(),
                        np.stack([_matches(obs, arm, p, sites) for p in pairs]), request['z'])
    if audit is not None:
        # Computational dependence after the hard gate. No simulated removal of objects.
        audit['fixed'] = fixed
        audit['empty'] = float(_score(fixed, torch.zeros_like(support), laws).mean())
        for key, drop in [('soft4', result.soft_sites),
                          ('rolled4', [(i + 780) % 1560 for i in result.soft_sites]),
                          ('hard1', [result.hard_site] if result.hard_site is not None else [])]:
            remaining = support.clone()
            remaining[:, list(drop)] = 0
            audit[key] = float(_score(fixed, remaining, laws).mean())
    return Prediction(result, history, fields)


@torch.no_grad()
def infer(request, rgb, hidden, weights, extra, fold, *, controls=False):
    """Yield (name, prediction, optional diagnostics). Only HY in normal use."""
    validate_request(request)
    require(type(fold) is int and 0 <= fold < 4, 'checkpoint fold')
    require(rgb.shape == (49, 30, 52, 3) and rgb.dtype == np.uint8, 'rgb grid')
    require(hidden.shape == (1, 5, 1560, 6144) and hidden.dtype == torch.bfloat16
            and hidden.device.type == 'cpu' and torch.isfinite(hidden).all(), 'HY taps')
    p = reader.public_input(request)
    p['rgb'] = rgb[None]
    bank, obs = t.model_inputs(p, hidden, np.arange(1), 'cpu')
    with np.load(weights / 'fixed.npz') as f:
        fixed = float(t.tb.score_fixed(t.tb.stable(p), f, fold)[0, 0])
    base = []
    for seed in SEEDS:
        ck = torch.load(weights / f'geometry_{seed}_{fold}.pt', weights_only=True, map_location='cpu')
        net = t.sf.tb.Transport('geometry').eval()
        net.load_state_dict(ck['identity'])
        base.append((net(None, bank)[0], ck))
    for name in (('hy', 'geometry', 'shifted', 'hy_roll') if controls else ('hy',)):
        arm = 'hy' if name == 'hy_roll' else name
        data = obs._replace(hy=obs.shifted) if name == 'hy_roll' else obs
        models = base if arm == 'geometry' else [
            (src, torch.load(extra / f'{arm}_{seed}_{fold}.pt', weights_only=True, map_location='cpu'))
            for seed, (src, _) in zip(SEEDS, base, strict=True)]
        audit = {} if controls else None
        yield name, _predict(request, bank, data, fixed, models, fold, arm, audit), audit


def worker(fold):
    import io
    import json
    torch.manual_seed(0)
    with np.load('/request.npz') as f:
        request = dict(f)
    hidden = torch.load('/item/history.pt', weights_only=True, map_location='cpu')
    info, fields = {}, {}
    for name, pred, checks in infer(request, np.load('/item/rgb.npy'), hidden, Path('/weights'),
                                    Path('/extra'), fold, controls=True):
        info[name] = dict(**asdict(pred.reading), history=pred.history, checks=checks)
        if name != 'hy_roll':
            fields.update(pred.fields)
    buf = io.BytesIO()
    np.savez_compressed(buf, record=json.dumps(info, allow_nan=False), **fields)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == '__main__':
    worker(int(sys.argv[1]))
