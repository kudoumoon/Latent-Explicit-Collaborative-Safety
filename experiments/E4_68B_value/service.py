"""E4.68-B set, split and survival on C5. No change to the Movement or the frozen A decision rule.

svc = Service.from_run(training_folder, done_sha, outputs_root, cache, seg)
svc.read(34, 1, 1, center=True)  # 0.6 m with one fixed center purchase first
svc.future(34, 1)               # raw nominations at 0.4 m, no purchase
svc.future(34, 1, gap=True)     # use V3 extension coverage at the same pose
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_67C11_value.intake import digest
from experiments.E4_68A_relation import contrast, replay, service as old
from wms.safemove import require
from . import learn


class Service(old.Service):
    """Reuse the single-Movement controller. Each model.read returns log-odds increments."""

    def __init__(self, raw, geom, ids, checkpoints, bank):
        require(len(checkpoints) == 6 and all(
            model.arm == checkpoints[0][0].arm and model.arm in ('set', 'split', 'survival')
            and not model.training for model, _ in checkpoints),
            'expected six held-family readers for one arm')
        require(ids.shape == (168, 2, 9) and np.array_equal(ids, bank['ids']) and
                bank['base'].shape == contrast.SHAPE and
                np.isin(bank['base'], ('PASS', 'REJECT')).all(), 'C5 action binding')
        self.raw, self.geom, self.ids, self.models = raw, geom, ids, checkpoints
        self.bank, self.base = bank, bank['base']

    @classmethod
    def from_run(cls, folder, pin, outputs_root, cache, seg, arm='set'):
        folder, outputs_root, cache, seg = map(Path, (folder, outputs_root, cache, seg))
        meta = replay.m.check(folder, pin)
        require(arm in ('set', 'split', 'survival') and meta['seed'] in learn.a.SEEDS
                and arm in meta['arms'] and
                meta['epochs'] == learn.a.EPOCHS and meta['cache'] == learn.a.s.CACHE and
                meta['capture'] == learn.prior(outputs_root, 'a68capture3')[1] and
                meta['seg'] == learn.a.SEG and meta['fits'] == digest(folder/'fits.json') and
                meta['script'] == digest(learn.__file__) and meta['parent'] == digest(learn.a.__file__)
                and meta['module'] == digest(learn.a.net.__file__), 'sealed reader')
        fits = json.loads((folder/'fits.json').read_bytes())
        models = []
        for k in range(6):
            path = folder/f'{arm}{k}.pt'
            record = fits[f'{arm}{k}']
            require(record['weights'] == digest(path) and
                    record['held'] == np.flatnonzero(learn.a.s.chosen.old.FOLD == k).tolist(),
                    'held-family receipt')
            model, ck = learn.reload(path)
            require(model.arm == arm and (ck['seed'], ck['fold'], ck['epochs']) ==
                    (meta['seed'], k, learn.a.EPOCHS),
                    'wrong checkpoint')
            models.append((model, ck['stats']))
        raw, geom, ids = learn.observations(outputs_root, cache)
        bank = learn.a.physical(seg, ids)
        seal = replay.m.check(cache, meta['cache'])
        bank['base'], = learn.a.s.fit.cf.b.select(cache/'panel.npz', seal['panel'], ('base',))
        return cls(raw, geom, ids, models, bank)

    @torch.no_grad()
    def future(self, history, side, gap=False):
        """Separate advisory request. No ground truth or high-resolution reply is used."""
        require(type(history) is int and 0 <= history < 168 and type(side) is int
                and side in (0, 1) and type(gap) is bool, 'C5 direction')
        row = 2*history + side
        model, stats = self.models[learn.a.s.chosen.old.FOLD[history]]
        raw = self.raw[row:row+1].double()
        state = model.observe(*learn.a.normalize(raw, self.geom[row:row+1, :1], stats))
        scores = model.future(state)[0, 0].sigmoid().numpy()
        # All C5 .4 m prefixes have zero observed strict supports. Hence the
        # next-novel head is a .6 m support forecast in this panel only.
        values = scores[:, [1, 0]].T
        allowed = self.base[history, side, 1:] == 'PASS' if gap else np.ones(2, bool)
        weights = values[allowed].sum(0) if allowed.any() else values.sum(0)
        ids = self.ids[history, side]
        pos = int(np.lexsort((ids, replay.d.DX**2+replay.d.DY**2, -weights))[0])
        # Like memory.queues, keep the raw address at priority -1 for a
        # declared exhaustive audit. The suggestion never charges a query.
        return dict(history=history, side=side, gap=gap, value=values.tolist(),
                    eligible=allowed.tolist(), position=pos, tile=int(ids[pos]),
                    priority=float(weights[pos]) if allowed.any() else -1.)


def reference(service, pred):
    """Decode GPU logits with a survival product independent of CPU log-odds summation."""
    base, bank = service.base, service.bank
    center = replay.pay(base == 'PASS', np.full(contrast.SHAPE, replay.CENTER), bank)
    miss = center[1] == 0
    visible = np.logical_or.accumulate(miss[..., ::-1], axis=-1)[..., ::-1]
    refute = visible & bank['refuted'][..., replay.CENTER]
    decoded, plans = {}, {}
    for prefix, col, stage, active in [('', 0, 'self', base == 'PASS'),
                                       ('post_', 1+replay.CENTER, 'post', miss)]:
        for name in ('event', 'source', 'q'):
            array = pred['neutral_'+name][:, :, col]
            array = array.reshape(*contrast.SHAPE, *array.shape[2:])
            if col:
                flag = refute if name == 'event' else refute[..., None]
                other = pred['refute_'+name][:, :, col].reshape(array.shape)
                array = np.where(flag, other, array)
            if name == 'event':
                decoded[prefix+'risk'] = (expit(np.logaddexp.accumulate(array, axis=2))
                                           if service.models[0][0].arm == 'split' else
                                           1-expit(-array).cumprod(2))
            elif name == 'source':
                decoded[prefix+'site'] = np.logaddexp.accumulate(array, axis=2)
            else:
                decoded[prefix+'q'] = expit(array)
        info, masks = replay.plan(decoded, decoded, stage, active, ())
        plans[stage+'__both__site'] = info['site']
        plans[stage+'__both__buy_union'] = masks['union']
    return decoded, replay.charge(plans, base, bank, center), center


def run(out, raw, geom, ids, checkpoints, pred, bank, truth):
    """Compare all 2,016 truncated requests and 336 forecasts with sealed GPU outputs."""
    service = Service(raw, geom, ids, checkpoints, bank)
    rows, offers = [], []
    trace = Path(out)/'requests.jsonl'
    with trace.open('x') as stream:
        for i, side in np.ndindex(168, 2):
            forecasts = [service.future(i, side, gap) for gap in (False, True)]
            for record in forecasts:
                stream.write(json.dumps(record, allow_nan=False)+'\n')
            offers.append(forecasts)
            for j in range(3):
                for center in (False, True):
                    row = service.read(i, side, j, center=center)
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    rows.append(row)
    hashes = {trace.name: digest(trace)}
    ref = reference(service, pred)
    for row in rows:
        old.verify(row, service, ref)
    for i, (initial, gap) in enumerate(offers):
        expected = expit(pred['future'][i, 0])[:, [1, 0]].T
        for proposal in (initial, gap):
            np.testing.assert_allclose(proposal['value'], expected, atol=1e-9, rtol=1e-8,
                                       equal_nan=False)
    result = old.report(rows, service, truth)
    result.update(requests=len(rows), forecast_directions=len(offers),
                  gap_no_uncovered=sum(b['priority'] < 0 for _, b in offers),
                  gap_changes=sum(a['tile'] != b['tile'] for a, b in offers),
                  arm=checkpoints[0][0].arm,
                  scope='C5 CPU replay. Raw and gap forecasts are separate, unpurchased '
                        'advice. Every executed read is charged per independent simulated request.')
    return result, hashes
