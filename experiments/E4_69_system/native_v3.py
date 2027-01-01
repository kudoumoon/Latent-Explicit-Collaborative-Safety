"""E4.69-C4. Rebuild V3 from native training-side sensor archives before grading."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value import intake, v3_adapter
from experiments.E4_68M_relations import expand
from wms import smb, smb_diverse
from .core import require
from .static import pinned

TRAIN = '344195ac317ed5209e3b100030a339b5828d47a7de1e9019ee0c0f4f67910249'


def run_one(args):
    i, root, row, item, out = args
    raw = smb_diverse.load(root, item, depth=True)
    x = smb.checked(raw, 'diverse', True)
    expand.check_plan(x)
    cal = Path(row['path'])/'calibration.json'
    spec = json.loads(pinned(cal, row['calibration_sha256']))
    require(spec['intact'] and spec['query_index']==48, 'native query')
    expand.verify_arrays(x, spec['fields'])
    _, centers = expand.sensor_views(x)
    for key, values in centers.items():
        require(np.array_equal(values, REF[key][i]), 'sensor mismatch '+key)
    for key in ('t_s','request_cv','request_index'):
        require(np.array_equal(x[key], PLANS[key][i]), 'plan mismatch '+key)
    del x['rgb']
    gravity = intake.calibrate(x, 'diverse')
    result = dict(index=i, calibration=gravity)
    for arm in ('last','v3'):
        log, decisions = v3_adapter.replay(x, up_cv=gravity['up'], protocol='diverse',
                                           current_only=arm=='last', archived=True)
        require(len(decisions)==34, 'proposal count')
        result[arm] = dict(log=log, rows=decisions)
    with (out/f'{i:03}.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False, default=lambda x:x.tolist(), sort_keys=True)
    return intake.digest(out/f'{i:03}.json')


def main(root, p0, archive, out):
    config = json.loads(pinned(Path('configs/spatial_memory/V3.json'),
                               'bb7abdf57b7a899fe14c4cb26709f87dc14dde57c48ff5527844fc96e2cbec3d'))
    for name, pin in config['sha256'].items():
        pinned(Path(name),pin)
    data = archive/'data'
    require((archive/'exit').read_text().strip()=='0', 'train intake exit')
    info = json.loads(pinned(data/'done.json', TRAIN))
    rows, eligible = expand.roster(p0, root)
    require(expand.order(rows)==info['order'] and
            json.loads(pinned(data/'private.json',info['private']))['rows']==rows, 'history keys')
    with np.load(data/'plans.npz') as plans:
        require(intake.digest(data/'plans.npz')==info['plans']
                and plans['duration_s'].shape==(195,34) and (plans['duration_s']==1).all(),
                'one second proposals')
    global PLANS, REF
    with np.load(data/'plans.npz') as f:
        PLANS = dict(f)
    require(intake.digest(data/'public.npz')==info['public'], 'centre inputs')
    with np.load(data/'public.npz') as f:
        REF = dict(f)
    tasks = [(i,root,r,eligible[r['trial']],out) for i,r in enumerate(rows)]
    pins = []
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, pin in enumerate(pool.map(run_one,tasks)):
            pins.append(pin)
            if (i+1)%10==0 or i==194:
                print('sealed histories',i+1,flush=True)
    require(len(pins)==195, 'census')
    with (out/'v3_seal.json').open('x') as stream:
        json.dump(dict(input=TRAIN, order=info['order'], files=pins),stream)


if __name__=='__main__':
    main(*map(Path, sys.argv[1:]))
