"""C63. Cross the cause of an order with the tile that actually gets measured."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from . import t3_sparse as sparse
from .t3_prefix import fx, tr, read, PARENT, BANK
from .window import require, write


def transfer(old, anchor, axis, pose):
    # Shift the old support, not the entire background plane.
    y, x = np.indices((32,32))
    x = x.ravel()+32*(anchor%26)
    y = y.ravel()+32*(anchor//26)
    z = old[y,x]
    xyz = tr.d.unproject(x,y,z,pose)
    mask = tr.d.support(xyz,axis,.8)
    require(mask.any(), 'no historic support')
    counts = []
    for dx,dy in zip(tr.d.DX,tr.d.DY):
        trial = tr.d.unproject(x[mask]+32*dx, y[mask]+32*dy, z[mask], pose)
        counts.append([int(tr.d.support(trial,axis,length).sum()) for length in fx.LENGTHS])
    return np.array(counts)


def choose(row, votes):
    distance = tr.d.DX**2+tr.d.DY**2
    rank = np.lexsort((np.arange(9),distance,-votes))
    top = next(int(k) for k in rank if k != 4)
    possible = bool(votes[top]>0)
    address = dict(G=top, **{m:row['cols'][m] for m in ('H','RGB','shifted')})
    demand = dict(base=False, any=possible, full=True)
    for m, k in address.items():
        if m != 'G':
            demand[m+'_changed'] = k != 4
            demand[m+'_cross'] = bool(k != 4 and votes[k]>0)
    return address, demand


def run(out, root, c62, static):
    tag = 'c5' if static else 'c4'
    src = root/'E4_67C17_intent'/('run_20261228_054833_927269' if static else 'run_20261228_055239_631813')
    m = tr.check(src,PARENT if static else 'ec09731bab70bde3fbe736e07c0fef46422ae696f5fa4ba4ee11782365012acf')
    a = read(src/'observed.npz',m['observed'],'ids','old',*(() if static else ('i','axes','pose')))
    if static:
        bank = root/'E4_67C16_value/run_20261228_050405_204519'
        b = tr.check(bank,BANK)
        panel = tr.d.Archive(root,'panel')
        schedule = read(bank/'schedule.npz', b['schedule'],'axes','pose','ids')
        require(np.array_equal(a['ids'],schedule['ids']), 'C5 slate')
        a.update(schedule)
    else:
        panel = tr.Archive(root,'s67c4scene1')
    rows = json.loads((c62/(tag+'_orders.json')).read_bytes())
    for i in range(len(a['ids'])):
        n = i if static else int(a['i'][i])
        old = (panel.numeric(f'{i:03d}.npz',('dep','old','axes','loc'))['old'] if static
               else tr.old_observation(panel.read(f'{n:03d}.npz'))['old'])
        for s in range(2):
            table = transfer(old,a['ids'][i,s,4],a['axes'][i,s],a['pose'][i])
            require(np.array_equal(table[4], a['old'][i,s,4]), 'anchor audit')
            for row in rows:
                if row['i']==i and row['side']==s:
                    votes = table[:,row['j']]
                    address, demand = choose(row,votes)
                    row.update(history=n,address=address,ask=demand,votes=votes.tolist())
    write(out/(tag+'_book.json'),rows)
    counts = (read(bank/'measurements.npz',b['measurements'],'counts')['counts'] if static else
              read(src/'replies.npz',m['replies'],'counts')['counts'])
    for i in range(len(a['ids'])):
        n = i if static else int(a['i'][i])
        if static:
            image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        else:
            with np.load(io.BytesIO(panel.read(f'{n:03d}.npz')),allow_pickle=False) as f:
                image = f['high'][1]
        for row in rows:
            if row['i'] != i:
                continue
            s,j = row['side'],row['j']
            row['result'] = {}
            for name,k in row['address'].items():
                block = int(a['ids'][i,s,k])
                bits = sparse.raster(image, block, a['pose'][i], a['axes'][i,s],
                                     f'{tag}/{n}/{s}/{k}', counts[i,s,k])
                row['result'][name] = bits[:,:,j].sum(1).tolist()
    prior = json.loads((c62/(tag+'_sparse.json')).read_bytes())
    for r, ref in zip(rows,prior,strict=True):
        require(all(r[k]==ref[k] for k in ('history','j','side','cols','trigger')), 'C62 orders')
        for name in ('H','RGB','shifted'):
            col = ref['cols'][name]
            require(r['result'][name]==np.sum(ref['hits'][str(col)],1).tolist(), 'C62 depth')
        r['truth'] = ref['truth']
        require(r['truth']=='PENETRATION' or not any(map(any,r['result'].values())), 'false proof')
    write(out/(tag+'_change.json'),rows)


if __name__ == '__main__':
    for panel_id in (True,False):
        run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), panel_id)
