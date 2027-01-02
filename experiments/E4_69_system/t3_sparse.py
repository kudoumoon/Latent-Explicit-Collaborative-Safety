"""C62. One candidate, one lattice phase, no free depth from other requests."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from .t3_prefix import fx, tr, read, first_entry, physical_scope, nominate, plan, PARENT, BANK
from .window import require, write


def requests(a, q):
    rows = []
    for i in range(len(a['base'])):
        for s in range(2):
            ix = i,s
            ref = plan(a,q,ix)
            for j in range(3):
                if a['base'][ix][j] != 'PASS':
                    continue
                scope = physical_scope('query', a['ids'][ix], a['low'][ix], np.arange(3)==j)
                cols = {m:ref['user_corridor_'+m][j] for m in ('center','H','RGB')}
                require(all(k is not None for k in cols.values()), 'corridor assumption')
                shifted = np.roll(a['H'][ix].reshape(3,3),1,1).ravel()
                cols.update(old=4, shifted=nominate(scope,shifted), C17=int(q['H_rank'][ix][j]))
                rows.append(dict(i=i, side=s, j=j, cols=cols, trigger=bool(q['H_request'][ix][j])))
    return rows


def raster(image, tile, pose, axis, key, counts):
    # The 16 phases are batched independently. No minimum over other phases.
    y, x = np.indices((8,8))
    parity = (x+y).ravel()%2
    u = (tile%26)*32+4*x.ravel()+np.arange(16)[:,None]%4
    v = (tile//26)*32+4*y.ravel()+np.arange(16)[:,None]//4
    require(len(np.unique(v*832+u)) == 1024, 'phase partition')
    rays = np.stack(((u-415.5)/fx.F,(v-239.5)/fx.F,np.ones_like(u)), -1)
    xyz = (rays*image[v,u,None]).reshape(-1,3)@pose[:3,:3].T+pose[:3,3]
    _, lower = first_entry(key, xyz-[0.,0.,1.], axis)
    hits = lower.reshape(16,64,1) < np.array(fx.LENGTHS)
    require(np.array_equal(hits.sum((0,1)),counts), 'unmatched native depth')
    return np.stack([hits[:,parity==p].sum(1) for p in range(2)], axis=1)


def replay(out, root, static):
    tag = 'c5' if static else 'c4'
    src = root/'E4_67C17_intent'/('run_20261228_054833_927269' if static else 'run_20261228_055239_631813')
    m = tr.check(src, PARENT if static else 'ec09731bab70bde3fbe736e07c0fef46422ae696f5fa4ba4ee11782365012acf')
    extra = () if static else ('i','axes','pose')
    a = read(src/'observed.npz',m['observed'],'base','ids','H','RGB','old','low','wide',*extra)
    q = read(src/'requests.npz',m['requests'],'H_request','H_rank','H_alert')
    rows = requests(a,q)
    write(out/(tag+'_orders.json'),rows)
    if static:
        bank = root/'E4_67C16_value/run_20261228_050405_204519'
        b = tr.check(bank,BANK)
        panel = tr.d.Archive(root,'panel')
        data = read(bank/'schedule.npz',b['schedule'],'axes','pose','ids')
        require(np.array_equal(data['ids'],a['ids']), 'bank')
        a.update(data)
        counts = read(bank/'measurements.npz',b['measurements'],'counts')['counts']
    else:
        panel = tr.Archive(root,'s67c4scene1')
        counts = read(src/'replies.npz',m['replies'],'counts')['counts']
    for i in range(len(a['base'])):
        n = i if static else int(a['i'][i])
        if static:
            image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        else:
            with np.load(io.BytesIO(panel.read(f'{n:03d}.npz')),allow_pickle=False) as f:
                image = f['high'][1]
        results = {}
        for row in rows:
            if row['i'] != i:
                continue
            s,j = row['side'],row['j']
            row['history'] = n
            for k in set(row['cols'].values()):
                if (s,k) not in results:
                    results[s,k] = raster(image,int(a['ids'][i,s,k]),a['pose'][i],a['axes'][i,s],
                                          f'{tag}/{n}/{s}/{k}',counts[i,s,k])
            row['hits'] = {str(k):results[s,k][:,:,j].tolist() for k in set(row['cols'].values())}
    write(out/(tag+'_responses.json'), rows)
    y = read(src/'private.npz',m['private'],'truth')['truth']
    for row in rows:
        row['truth'] = str(y[row['i'],row['side'],row['j']])
        require(row['truth']=='PENETRATION' or not any(np.any(v) for v in row['hits'].values()),
                'incorrect proof')
    write(out/(tag+'_sparse.json'),rows)


if __name__ == '__main__':
    for panel_id in (True,False):
        replay(Path(sys.argv[1]),Path(sys.argv[2]),panel_id)
