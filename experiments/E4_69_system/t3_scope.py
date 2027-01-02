"""C60. Reread a single block, never copy one movement verdict to another."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.review_scope import physical_scope, nominate, authorize_update
from experiments.E4_67C17_intent import feedback
from .window import checked, require, write

PARENT = '5b1982268330b0e88b4d972a4fff97b07d10f59821f98707faf641517c128e18'
BANK = 'c75339eb409f35ad1e70fd5f0a3377133350e0833aae0eb48e0b836e279f1865'


def read(path, pin, *keys):
    with np.load(io.BytesIO(checked(path.read_bytes(), pin)), allow_pickle=False) as f:
        return {key:f[key] for key in keys}


def prepare(out, src, manifest):
    a = read(src/'observed.npz', manifest['observed'], 'old', 'base', 'ids', 'wide',
             'low', 'H', 'Z', 'RGB', 'c16')
    q = read(src/'requests.npz', manifest['requests'],
             *(s+'_'+k for s in ('E','H') for k in ('alert','risk','tile','conflict','request','rank')))
    for name in ('E','H'):
        result = feedback.nominate(q[name+'_risk'], q[name+'_tile'], a['old'], a['base'])
        require(all(np.array_equal(q[name+'_'+k], v) for k,v in result.items()), 'C17 signals')
    require(np.array_equal(q['H_request'], q['E_request']), 'different gates')
    require(q['H_request'].sum()==86, 'C17 triggers')
    orders = []
    for i in range(168):
        for side in range(2):
            ix = i, side
            key = f'{i}/{side}'
            passed = a['base'][ix] == 'PASS'
            h = a['H'][ix]
            trig = q['H_request'][ix]
            scopes = [physical_scope(key, a['ids'][ix], a['low'][ix], passed, b)
                      for b in (False, True)]
            sources = dict(center=np.zeros(9), H=h, Z=a['Z'][ix], RGB=a['RGB'][ix],
                           shifted=np.roll(h.reshape(3,3),1,1).ravel(), opposite=a['H'][i,1-side])
            plans = {prefix+m:nominate(scope, x) for prefix,scope in zip(('', 'geo_'), scopes)
                     for m,x in sources.items()}
            for name in ('E', 'H'):
                tiles = q[name+'_tile'][ix]
                plans[name+'_asked'] = int((tiles*trig).sum(-1).argmax())
                plans[name+'_pass'] = int((tiles*passed).sum(-1).argmax())
            wide = side == a['wide'][i]
            if wide:
                require(a['ids'][ix][plans['geo_RGB']] == a['c16'][i], 'C16 address')
            orders.append(dict(i=i, side=side, key=key, passed=passed.tolist(),
                               tiles=a['ids'][ix].tolist(), tied=list(scopes[1].admissible),
                               wide=bool(wide), trigger=trig.tolist(), rank=q['H_rank'][ix].tolist(),
                               alert=(q['H_alert'][ix] & passed).tolist(),
                               conflict=q['H_conflict'][ix].tolist(), picks=plans))
    write(out/'orders.json', orders)
    return orders, a


def serve(out, orders, a, bank):
    m = json.loads(checked((bank/'done.json').read_bytes(), BANK))
    ids = read(bank/'schedule.npz',m['schedule'],'ids')['ids']
    require(np.array_equal(a['ids'],ids), 'alignment')
    counts = read(bank/'measurements.npz',m['measurements'],'counts')['counts']
    require(counts.shape==(168,2,9,3) and (counts>=0).all(), 'measurements')
    for row in orders:
        ix = row['i'], row['side']
        passed = np.array(row['passed'])
        trigger = np.array(row['trigger'])
        row['original'] = [int(counts[ix][k,j]) if trigger[j] else None
                           for j,k in enumerate(row['rank'])]
        # The wide arm is a separate experiment. Never consume its orders on untriggered sides.
        row['receipts'] = {}
        if not (row['wide'] or trigger.any()):
            continue
        for name,k in row['picks'].items():
            scope = physical_scope(row['key'], ids[ix], a['low'][ix], passed,
                                   name.startswith('geo_'))
            actual = counts[ix][k]
            # C5 is stationary since frame 7; all three prefixes share that snapshot.
            update = authorize_update(scope, row['key'], int(ids[ix][k]), actual>0, passed)
            require(np.array_equal(update, passed & (actual>0)), 'scoped effect')
            row['receipts'][name] = actual.tolist()
    write(out/'receipts.json', orders)


def run(out, src, bank):
    manifest = json.loads(checked((src/'done.json').read_bytes(), PARENT))
    require(manifest['bank']==BANK and all((x/'exit').read_text().strip()=='0'
                                         for x in (src,bank)), 'inputs')
    orders,a = prepare(out, src, manifest)
    serve(out, orders, a, bank)
    y = read(src/'private.npz', manifest['private'], 'truth','H_joint')
    require(np.isin(a['base'],['PASS','REJECT']).all(), 'unexpected base')
    for row in orders:
        ix = row['i'],row['side']
        truth = y['truth'][ix]
        row['truth'] = truth.tolist()
        old = np.array([bool(x) for x in row['original']])
        require(np.array_equal(np.where(old,'REJECT',a['base'][ix]), y['H_joint'][ix]), 'C17')
        for reply in row['receipts'].values():
            require(not np.any((np.array(reply)>0) & (truth!='PENETRATION')), 'false veto')
    write(out/'reuse.json', orders)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

