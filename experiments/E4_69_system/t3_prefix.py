"""C61. Match a static entry interval against every raw pixel and swept prefix."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C17_intent import transfer as tr
from experiments.E4_67C4_safety import fixtures as fx
from wms.review_scope import physical_scope, nominate
from wms.static_prefix import first_entry
from .t3_scope import read, PARENT, BANK
from .window import require, write


def plan(a, q, ix):
    i, s = ix
    passed = a['base'][ix] == 'PASS'
    trigger = q['H_request'][ix]
    conflict = (a['old'][ix] > 0).any(0)
    alert = q['H_alert'][ix]
    require(np.array_equal(trigger, passed & (conflict | alert)), 'trigger')
    plans = {}

    def pick(mask, source):
        scope = physical_scope('proposal', a['ids'][ix], a['low'][ix], mask)
        return nominate(scope, np.zeros(9) if source == 'center' else a[source][ix])

    for source in ('center', 'H', 'RGB'):
        chosen = pick(passed, source)
        for group, active in [('reuse', trigger.any()),
                              ('wide', trigger.any() and a['wide'][i]==s),
                              ('old', (conflict & passed).any())]:
            plans[group+'_'+source] = [chosen] if active else []
        for mode in ('current','corridor','union'):
            picks = []
            for j in range(3):
                on = {'current':trigger[j], 'corridor':conflict[2],
                      'union':conflict[2] or alert[j]}[mode]
                picks.append(pick(np.arange(3)==j, source) if on and passed[j] else None)
            plans['user_'+mode+'_'+source] = picks
    plans['user_C17'] = [int(k) if flag else None
                         for k,flag in zip(q['H_rank'][ix], trigger, strict=True)]
    plans['dedup'] = sorted({k for k in plans['user_C17'] if k is not None})
    return plans


def inspect(image, tile, pose, axis, scope, counts):
    """Independent unprojection and pointwise comparison against the historical sweep."""
    v, u = np.indices((32,32))
    u = (u+32*(tile%26)).ravel()
    v = (v+32*(tile//26)).ravel()
    z = image[v,u]
    require(np.all(np.isfinite(z) & (z>0)), 'invalid acquisition')
    xyz = np.column_stack(((u-415.5)/fx.F, (v-239.5)/fx.F, np.ones(len(v))))*z[:,None]
    points = xyz@pose[:3,:3].T+pose[:3,3]
    entry, lower = first_entry(scope, points-[0.,0.,1.], axis)
    flags = []
    for j, length in enumerate(fx.LENGTHS):
        gap = fx.distances(points, fx.path(axis,length), fx.Body.half)-fx.Body.radius
        measured = gap < -fx.EPS
        flags.append(entry.supports(scope, length, applicable=True))
        require(np.array_equal(measured, length>lower) and measured.sum()==counts[j]
                and flags[-1]==measured.any(), 'pointwise prefix disagreement')
    return dict(hit=flags, pixel=entry.pixel, start=entry.start if entry.pixel is not None else None)


def replay(out, root, static):
    tag = 'c5' if static else 'c4'
    src = root/'E4_67C17_intent'/('run_20261228_054833_927269' if static else 'run_20261228_055239_631813')
    pin = PARENT if static else 'ec09731bab70bde3fbe736e07c0fef46422ae696f5fa4ba4ee11782365012acf'
    m = tr.check(src,pin)
    require(m['bank']==BANK, 'parent')
    extra = () if static else ('i','axes','pose','all_base','seen')
    a = read(src/'observed.npz',m['observed'],'base','ids','H','RGB','old','low','wide',*extra)
    q = read(src/'requests.npz',m['requests'],'H_request','H_rank','H_alert')
    orders = [plan(a, q, (i,s)) for i in range(len(a['base'])) for s in range(2)]
    write(out/(tag+'_orders.json'), orders)
    if static:
        bank = root/'E4_67C16_value/run_20261228_050405_204519'
        b = tr.check(bank, BANK)
        panel = tr.d.Archive(root, 'panel')
        schedule = read(bank/'schedule.npz', b['schedule'], 'axes','pose','ids')
        require(np.array_equal(a['ids'],schedule['ids']), 'C5 order')
        a.update(schedule)
        counts = read(bank/'measurements.npz', b['measurements'], 'counts')['counts']
    else:
        panel = tr.Archive(root, 's67c4scene1')
        counts = read(src/'replies.npz',m['replies'],'counts')['counts']
        require(np.array_equal(np.flatnonzero(a['seen']),a['i']), 'C4 alignment')
    rows = []
    for i in range(len(a['base'])):
        n = i if static else int(a['i'][i])
        if static:
            image = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        else:
            with np.load(io.BytesIO(panel.read(f'{n:03d}.npz')), allow_pickle=False) as f:
                image = f['high'][1]
        for s in range(2):
            scanned = []
            for j, tile in enumerate(a['ids'][i,s]):
                item = inspect(image, int(tile), a['pose'][i], a['axes'][i,s],
                               f'{tag}/{n}/{s}/{tile}/8', counts[i,s,j])
                scanned.append(item)
            rows.append(dict(i=n, side=s, tiles=a['ids'][i,s].tolist(), base=a['base'][i,s].tolist(),
                             plans=orders[2*i+s], scans=scanned))
    write(out/(tag+'_measured.json'), rows)
    y = read(src/'private.npz',m['private'],'truth',*(() if static else ('unseen',)))
    for j,row in enumerate(rows):
        row['truth'] = y['truth'][j//2,j%2].tolist()
        for block in row['scans']:
            require(all(not h or actual=='PENETRATION' for h,actual in
                        zip(block['hit'],row['truth'],strict=True)), 'false proof')
    result = dict(rows=rows)
    if not static:
        result['no_revisit'] = tr.unseen_summary(y['unseen'], a['all_base'][~a['seen']])
    write(out/(tag+'.json'),result)
    print(tag, len(rows), flush=True)


if __name__ == '__main__':
    for flag in (True, False):
        replay(Path(sys.argv[1]), Path(sys.argv[2]), flag)
