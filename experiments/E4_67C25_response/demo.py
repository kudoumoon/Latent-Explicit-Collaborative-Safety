"""Load six C5 fold-specific models and replay one chosen movement at a time."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from wms.safemove import require
from . import fit, chosen
from .network import posterior


@torch.no_grad()
def one(model, x, base, query, center, static, initial):
    """Two logical purchases at most. No unpurchased reply enters the policy."""
    require(base in chosen.d.OUTCOMES and x['mask'].shape == (1, 1, 9)
            and x['mask'].all(), 'C5 request')
    r, q, state = model(**x)
    result = dict(risk=float(r.sigmoid()), base=str(base), final=str(base),
                  reads=[], stop='already rejected')
    if base == 'REJECT':
        return result
    first = 4 if center else int(q.argmax())
    def pay(pos):
        n = query(pos)
        require(isinstance(n, (int, np.integer)) and 0 <= n <= 1024, 'C5 count')
        result['reads'].append(dict(position=pos, points=int(n)))
        if n > 0:
            result.update(final='REJECT', stop='proved')
        return n
    if pay(first):
        return result
    missed = torch.zeros_like(q, dtype=torch.bool)
    missed[..., first] = True
    after = model.conditional(q, state, missed)
    second = int((q if static else after).masked_fill(missed, -torch.inf).argmax())
    signal = float((q if initial else after)[..., second].sigmoid())
    result.update(after=float(posterior(r, q[..., first]).sigmoid()), next_site=second,
                  initial_q=float(q[..., second].sigmoid()), updated_q=float(after[..., second].sigmoid()))
    if signal < .5:
        result['stop'] = 'no trigger'
    elif not pay(second):
        result['stop'] = 'budget'
    return result


class Replay:
    def __init__(self, folder, pin, cache):
        stamp = check(folder, pin)
        require(stamp['panel'] == 'c5' and digest(folder/'training.json') == stamp['training'],
                'training receipts')
        self.data, meta = fit.observations(cache, stamp['cache'])
        self.ids, self.base, self.count = fit.cf.b.select(
            cache/'panel.npz', meta['panel'], ('ids', 'base', 'counts'))
        require(self.count.shape == (168, 2, 9, 3) and self.base.shape == (168, 2, 3), 'bank')
        train = json.loads((folder/'training.json').read_text())
        self.models = []
        for k in range(6):
            key = 'early'+str(k)
            path = folder/(key+'.pt')
            require(digest(path) == train[key]['weights'], 'weights')
            self.models.append(fit.restore(path))

    def request(self, i, action, center, static, initial):
        require(0 <= i < 168 and 0 <= action < 6, 'C5 movement')
        s, j = divmod(action, 3)
        x = {k: v[i:i+1] if k == 'h' else v[i:i+1, action:action+1] for k, v in self.data.items()}
        model = self.models[chosen.old.FOLD[i]]
        row = one(model, fit.train.batch(x, np.array([0]), 'cpu'), self.base[i, s, j],
                  lambda pos: self.count[i, s, pos, j], center, static, initial)
        for item in row['reads']:
            item['tile'] = int(self.ids[i, s, item['position']])
        return dict(history=i, side=s, length=chosen.old.fb.LENGTH[j],
                    movement=x['moves'][0, 0].tolist(), **row)


def verify(out, panel, trained_pin, controller, chosen_pin, stop, stop_pin):
    runs = {}
    for center in (False, True):
        for static in (False, True):
            arm = 'early'+('_center' if center else '')+('_static' if static else '')
            for initial in (False, True):
                runs[arm+'__'+('initial' if initial else 'proof')] = [
                    panel.request(i, a, center, static, initial)
                    for i in range(168) for a in range(6)]
    seal = dump(out/'replay.json', runs)
    runs = json.loads((out/'replay.json').read_text())
    parent, ref = check(controller, chosen_pin), check(stop, stop_pin)
    require(ref['inputs'][:2] == [trained_pin, chosen_pin], 'same run')
    truth, base = fit.cf.b.select(controller/'private.npz', parent['private'], ('truth', 'base'))
    tables = {}
    for key, rows in runs.items():
        arm, rule = key.split('__')
        state = np.array([m['final'] for m in rows]).reshape(base.shape)
        reads = np.array([len(m['reads']) for m in rows]).reshape(base.shape)
        require((reads >= 1).sum() == 640, 'first reads')
        if rule == 'proof':
            final, = fit.cf.b.select(stop/'decisions.npz', ref['decisions'], (key,))
            paid, = fit.cf.b.select(stop/'triggers.npz', ref['triggers'], (key,))
            require(np.array_equal(state, final) and np.array_equal(reads == 2, paid), 'replay')
        results = chosen.d.counts(truth, base, state)
        results.update(reads=int(reads.sum()), second=int((reads == 2).sum()),
                       second_hits=sum(len(r['reads']) == 2 and r['reads'][1]['points'] > 0
                                       for r in rows))
        tables[key] = results
    examples = [dict(**runs['early_center__proof'][6*i+3*s+l],
                     truth=str(truth[i, s, l])) for i in (28, 34, 49, 55)
                for s in (0, 1) for l in (1, 2)]
    dump(out/'done.json', dict(script=digest(__file__), inputs=[trained_pin, chosen_pin, stop_pin],
         replay=seal, summary=dump(out/'summary.json', dict(tables=tables, examples=examples))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'cache'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--pin', required=True)
    choice = parser.add_subparsers(dest='cmd', required=True)
    one_cli = choice.add_parser('one')
    one_cli.add_argument('history', type=int)
    one_cli.add_argument('action', type=int)
    for key in ('center', 'static', 'initial'):
        one_cli.add_argument('--'+key, action='store_true')
    audit = choice.add_parser('verify')
    audit.add_argument('out', type=Path)
    audit.add_argument('controller', type=Path)
    audit.add_argument('chosen_pin')
    audit.add_argument('stop', type=Path)
    audit.add_argument('stop_pin')
    args = parser.parse_args()
    fit.train.settings('cpu')
    torch.set_num_threads(1)
    panel = Replay(args.model, args.pin, args.cache)
    if args.cmd == 'one':
        print(json.dumps(panel.request(args.history, args.action, args.center, args.static, args.initial),
                         allow_nan=False, indent=2))
    else:
        verify(args.out, panel, args.pin, args.controller, args.chosen_pin, args.stop, args.stop_pin)
