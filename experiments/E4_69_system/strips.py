"""C32. Paired strip purchases on C25's frozen residential requests."""
from pathlib import Path
import importlib.util
import io
import json
import sys
import zipfile

import numpy as np

from .window import TICKS, checked, left_edge, require, write

INDEX = '63f047d3ac96b3790752fcc9eb7e183b7e2a170c16ac55d6dc3d3c6f5209fb05'
BENCH = '4f514f27a875eb17b3d7ba85f2f7eb287edbdce12d6f97715cc4226203e0d98b'
ARCHIVE = 'f6f5da5f65bd4d9fc329cf00ad9033fd8baa10aa9275af7032e7b26b0db53e8f'
CORE = '1ba9504d4076fae75e91d75d7441622d4af9fa6b58697a376ea5c1901d85f1b5'


def routes(outputs, fold):
    """Freeze targets and quotas before opening the replay data."""
    base = 'geometry'+fold if outputs is not None else 'end'
    result = dict(core=[], original=[(base, 32)], center=[('center', 32)],
                  end=[('end', 32)], spread=[('spread', 32)])
    if outputs is not None:
        for tag in ('hy', 'shifted'):
            result[tag] = [(tag+fold, 32)]
        for name, risk, site in [('e_e','geometry','geometry'), ('h_h','hy','hy'),
                                 ('s_s','shifted','shifted'), ('h_e','hy','geometry'),
                                 ('e_h','geometry','hy')]:
            p = outputs[risk]['prob']
            require(0 <= p <= 1, 'risk')
            n = round(32*p)
            result[name] = [(site+fold, n), ('end', 32-n)]
    return base, result


def purchase(left, base, extra):
    """Bill each column once. Log duplicate intentions separately."""
    cols = list(range(left[base]+16, left[base]+48))
    occupied = np.zeros(624, bool)
    occupied[cols] = True
    duplicate = 0
    for key, n in extra:
        if key == 'spread':
            free = np.flatnonzero(~occupied)
            add = free[((2*np.arange(n)+1)*len(free))//(2*n)]
        else:
            order = np.argsort(abs(np.arange(624)-left[key]-31.5), kind='stable')
            duplicate += int(occupied[order[:n]].sum())
            add = order[~occupied[order]][:n]
        cols.extend(add.tolist())
        occupied[add] = True
    require(len(cols)==int(occupied.sum())==(64 if extra else 32), 'column budget')
    return cols, duplicate


def capture(blob, camera, k, points, plans, supplements=None):
    with np.load(io.BytesIO(blob)) as data:
        frame = data['camera'][:18]
        depth = data['depth_m'][:18]
        valid = data['valid_mask'][:18]
        require(np.array_equal(data['tick'][:18], np.arange(18)) and
                depth.shape == valid.shape == (18,360,624) and
                np.allclose(frame[0], camera, atol=1.e-6, rtol=0), 'post stream')
    output = {fold:{name:[] for name in arms} for fold, (_,arms) in plans.items()}
    for t in TICKS:
        relative = np.linalg.solve(frame[t], frame[0])
        left = {name:left_edge(p,k,relative)[0] for name,p in points.items()}
        for fold, (base, arms) in plans.items():
            for name, extra in arms.items():
                cols, duplicate = purchase(left, base, extra)
                z, mask = depth[t][:,cols], valid[t][:,cols]
                output[fold][name].append((cols,duplicate,z,mask))
            if supplements is not None:
                core = output[fold]['core'][-1][0]
                for name, cols in supplements(fold,t,k,relative,core).items():
                    require(len(set(cols))==len(cols)==64 and cols[:32]==core,'extra bill')
                    output[fold].setdefault(name,[]).append(
                        (cols,0,depth[t][:,cols],valid[t][:,cols]))
    return output


def windows(times, issue):
    return sorted(t for t in times if t-1 in times and t+4 in issue)


def outcome(first, second, issue):
    a, b = windows(first,issue), windows(second,issue)
    joint = windows(first | second, issue)
    kind = ('both' if a and b else 'first' if a else 'second' if b else
            'complement' if joint else 'neither')
    return dict(primary=sorted(first), added=sorted(second), timely=joint,
                first_tick=joint[0] if joint else None, kind=kind)


def measure(paid, note, old):
    result = {}
    for name, stream in paid.items():
        first, second = set(), set()
        for point in note['witness']:
            t, x, y = [int(point[k]) for k in ('t','x','y')]
            if t not in TICKS:
                continue
            cols, _, z, mask = stream[t-1]
            if x in cols:
                j = cols.index(x)
                require(mask[y,j] and abs(float(z[y,j])-point['depth']) <= 1.e-6,
                        'returned witness')
                (first if j < 32 else second).add(t)
        metrics = outcome(first, second, note['issue'])
        metrics.update(columns=[p[0] for p in stream], overlap=sum(p[1] for p in stream),
                       paid=sum(p[2].size for p in stream))
        if name == 'original':
            require(all(sorted(cols)==list(range(start,start+64))
                        for cols,start in zip(metrics['columns'],old['left'],strict=True))
                    and sorted(first | second)==sorted(old['hits'])
                    and bool(metrics['timely'])==old['timely'], 'C25 parity')
        result[name] = metrics
    require(all(v['primary']==result['core']['primary'] for v in result.values()), 'core parity')
    return result


def changed(a, b):
    return any(set(x)!=set(y) for x,y in zip(a['columns'],b['columns'],strict=True))


def summarize(rows):
    result = {}
    for name in rows[0]['detail']:
        actions = [r['detail'][name] for r in rows]
        block = [r for r in rows if r['label']=='BLOCK']
        group = [r['detail'][name] for r in block]
        def gain(reference):
            old = [bool(r['detail'][reference]['timely']) for r in block]
            return dict(add=sum(bool(v['timely']) and not a for v,a in zip(group,old,strict=True)),
                        lose=sum(not v['timely'] and a for v,a in zip(group,old,strict=True)),
                        changed=sum(changed(r['detail'][name], r['detail'][reference]) for r in rows),
                        changed_block=sum(changed(r['detail'][name], r['detail'][reference]) for r in block))
        ref = 'e_e' if name in ('e_e','e_h','h_e','h_h','s_s') else 'original'
        require(all(v['paid']==len(TICKS)*360*(32 if name=='core' else 64) for v in actions), 'cost')
        result[name] = dict(n=len(rows), block=len(block), paid=sum(v['paid'] for v in actions),
                            overlap=sum(v['overlap'] for v in actions),
                            any=sum(bool(v['primary'] or v['added']) for v in group),
                            timely=sum(bool(v['timely']) for v in group),
                            pairs=sum(len(v['timely']) for v in group),
                            first_ticks=sorted(v['first_tick'] for v in group if v['timely']),
                            kind={k:sum(v['kind']==k for v in group)
                                  for k in ('both','first','second','complement','neither')},
                            vs_original=gain('original'), vs_core=gain('core'),
                            vs_reader=gain(ref))
    return result


def run(out, root, bank, factory=None):
    history = bank/'archive_c2228/e469window1'
    points = json.loads(checked((history/'plans.json').read_bytes(),
        '5355f1f73504a02c671846013fb8f46d378da1d96d9e0af978ff7a4fdfca5c99'))
    pred = json.loads(checked((bank/'archive_c23/e469hy1/sealed.json').read_bytes(),
        'd5d710a93c3c4f945f114b1ee70b74d166158994583503f7aaf9a0f4e5ba9874'))
    require(len(points)==len(pred)==40 and sum(p is not None for p in pred)==16, 'coverage')
    plans = [{str(j):routes(v,str(j)) for j,v in enumerate(p)} if p is not None else
             {'missing':routes(None,'')} for p in pred]
    write(out/'plans.json',dict(points=points, orders=plans))
    prior = json.loads(checked((history/'ledger.json').read_bytes(),
        '3d1e5e1a9edd33a70847f77f2c9e8f7b4309dffebfb6b8b48384a0cd4c0f177f'))
    keys = json.loads(checked((bank/'archive_c1/e469prepare2/keys.json').read_bytes(),
        'ae0277f919556332b7d0a591912004954bfd07005d658391c35b5ede08aa5fa4'))
    checked((root/'samples.csv').read_bytes(), INDEX)
    checked((root/'bench.py').read_bytes(), BENCH)
    spec = importlib.util.spec_from_file_location('bench',root/'bench.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    panel = bench.select('main',direction='P1',protocol='core')
    require(len(panel)==10 and all(r['pool']=='v1_main' for r in panel),'core')
    with zipfile.ZipFile(io.BytesIO(checked((root/'P1/records.zip').read_bytes(), ARCHIVE))) as z:
        inventory = json.loads(z.read('inventory.json'))
    pins = {r['id']: inventory[r['id']]['sha256'] for r in panel}
    checked(json.dumps(pins, sort_keys=True).encode(), CORE)
    ledger = {k:[] for k in ('0','1','2','3','missing')}
    if factory is not None:
        del ledger['missing']
    for g,row in enumerate(panel):
        uid = row['id']
        with zipfile.ZipFile(io.BytesIO(checked(bench.get(uid)[1].read_bytes(),pins[uid]))) as bundle:
            notes = sorted(json.loads(bundle.read('notes.json')),key=lambda r:r['i'])
            require(len(notes)==4,'four cells')
            for j,note in enumerate(notes):
                i = 4*g+j
                if factory is not None and pred[i] is None:
                    continue
                meta = keys[i]
                require((meta['group'],meta['history'],meta['action'])==(g,j//2,j%2)
                        and prior[i]['i']==i and note['i']==j,'alignment')
                raw = checked(bundle.read('inputs/history%d.npz'%(j//2)),meta['fingerprint'])
                with np.load(io.BytesIO(raw)) as x:
                    camera, k = x['camera'][-1], x['K']
                blob = checked(bundle.read(note['file']),note['sha'])
                purchases = capture(blob, camera, k, points[i], plans[i],
                                    None if factory is None else factory(i))
                require(note['label']==meta['truth']==prior[i]['label'],'label join')
                for fold, paid in purchases.items():
                    old = prior[i]['detail'][plans[i][fold][0]]
                    detail = measure(paid,note,old)
                    ledger[fold].append(dict(i=i,label=note['label'],detail=detail))
        print('group',g,flush=True)
    write(out/'ledger.json',ledger)
    for fold,rows in ledger.items():
        require(len(rows)==(24 if fold=='missing' else 16)
                and sum(r['label']=='BLOCK' for r in rows)*2==len(rows),'cohort')
    write(out/'summary.json',{f:summarize(r) for f,r in ledger.items()})


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
