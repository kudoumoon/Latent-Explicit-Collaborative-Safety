"""Read one history, propose an action and return risk and ordered sites only."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from wms.safemove import require
from . import calibrate, multi, train
from .dynamic import b, e, s
from .score import location
from experiments.E4_67C11_value.intake import digest


def restore(folder, pin):
    receipt = s.check(folder, pin)
    require(digest(folder/'training.json') == receipt['training'], 'training receipt')
    specs = json.loads((folder/'training.json').read_bytes())
    require(digest(folder/'H.pt') == specs['H']['weights'], 'reader weights')
    return train.load(folder/'H.pt')


def dynamic_input(field, bank, history, action=None, dxz=None):
    """One CF development history. Inputs are projected physical observations and H."""
    require(0 <= history < 90 and ((action is None) != (dxz is None)), 'choose column or movement')
    key = b.KEYS[b.N+history]
    record = s.check(field, b.tokens.FIELD)['records'][key]
    row = s.read(field, key, record, e.FIELDS)
    hidden = s.check(bank, b.TOKENS)
    require(hidden['bank'] == b.tokens.FIELD, 'feature parent')
    raw = s.read(bank, key, hidden['records'][key], ('ids', 'H', 'address'))
    require(np.array_equal(row['id'], raw['ids']), 'observation alignment')
    if action is not None:
        require(0 <= action < 34, 'column')
        movement = row['actions'][[action]]
    else:
        movement = np.array([[dxz[0], 0., dxz[1]]])
    require(np.isfinite(movement).all() and movement.any(), 'one finite movement, no STOP')
    near, context, _ = e.geometry(row, movement)
    g = np.column_stack([context, raw['address'][:, b.RAY_COLS]])
    return dict(h=raw['H'][None, :, None], index=np.arange(144)[None, None],
                moves=movement[:, [0, 2]][None],
                segment=near.reshape(1, 1, 144, 3, 4).mean(-2),
                geo=np.concatenate([near, g[None]], -1)[None],
                mask=np.ones((1, 1, 144), bool)), raw['ids']


def single(model, data, ids, panel, params=None):
    train.validate(data)
    require(data['mask'].shape[:2] == (1, 1) and data['mask'].any(), 'single supported movement')
    r, z, idx, _ = train.infer(model, data, np.array([0]), 4, 'cpu')
    locations = []
    for j in idx[0, 0]:
        if j < 0:
            continue
        addr = int(ids[j])
        if panel == 'cf':
            point = location(addr)
        elif panel == 'v11':
            slot, tile = divmod(addr, 390)
            point = dict(old_slot=slot, id=addr, row=tile//26, column=tile % 26)
        else:
            raise ValueError(panel)
        locations.append(dict(point, initial_logit=float(z[0, 0, j])))
    result = dict(panel=panel, movement=data['moves'][0, 0].tolist(),
                  risk=float(expit(r[0, 0])), alert=bool(r[0, 0] >= 0),
                  sites_if_previous_miss=locations)
    if params is not None:
        require(panel == 'cf', 'CF only')
        values = calibrate.predict(r, z, idx, params)
        result.update(calibrated_risk=float(expit(values['calibrated'][0, 0])),
                      calibrated_alert=bool(values['calibrated'][0, 0] >= 0),
                      review_score=float(expit(values['value'][0, 0])))
    return result


def run(args):
    train.settings('cpu')
    if args.panel == 'cf':
        x, ids = dynamic_input(args.field, args.bank, args.history, args.action, args.dxz)
        model = restore(args.model, calibrate.A)
        params = None
        if args.calibration:
            receipt = s.check(args.calibration, args.cal_pin)
            require(receipt['inputs'][0] == calibrate.A, 'calibration parent')
            params = s.read(args.calibration, 'params', receipt['params'], ('risk', 'value'))
        return single(model, x, ids, 'cf', params)
    model = restore(args.model, args.pin)
    meta = s.check(args.model, args.pin)
    receipt = s.check(args.cache, meta['cache'])
    data = multi.read(args.cache/'dev.npz', receipt['files']['dev']['sha'])
    multi.validate(data, 'dev')
    i, j = args.history, args.action
    require(0 <= i < 23 and 0 <= j < 34 and j != 1, 'V11 movement')
    x = {k: data[k][[i]] if k == 'h' else data[k][i:i+1, j:j+1] for k in train.FIELDS}
    return single(model, x, data['ids'][i, j], 'v11')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='panel', required=True)
    c, v = sub.add_parser('cf'), sub.add_parser('v11')
    for p in (c, v):
        p.add_argument('--history', type=int, required=True)
        p.add_argument('--model', type=Path, required=True)
    choice = c.add_mutually_exclusive_group(required=True)
    choice.add_argument('--action', type=int)
    choice.add_argument('--dxz', type=float, nargs=2)
    for key in ('bank', 'field'):
        c.add_argument('--'+key, type=Path, required=True)
    c.add_argument('--calibration', type=Path)
    c.add_argument('--cal-pin')
    v.add_argument('--action', required=True, type=int)
    v.add_argument('--cache', type=Path, required=True)
    v.add_argument('--pin', required=True)
    opts = parser.parse_args()
    if opts.panel == 'cf' and bool(opts.calibration) != bool(opts.cal_pin):
        parser.error('calibration folder and pin must be supplied together')
    print(json.dumps(run(opts), allow_nan=False, indent=2))
