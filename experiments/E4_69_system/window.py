"""C25. Frozen strip commitments and separate trusted-side coverage audit."""
from pathlib import Path
import hashlib
import importlib.util
import io
import json
import sys
import zipfile

import numpy as np

from .core import require

INDEX = '5600120752e6f99a2d63150674a1894f64aec7518b07d713494d39d281484275'
BENCH = '03a3655bc42058a8a45c87960e5c9e72c955315cdfb79de9b661ea94efea4bc2'
TICKS = range(1, 18)


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)


def checked(b, digest):
    require(hashlib.sha256(b).hexdigest() == digest, 'input digest')
    return b


def targets(request, readers):
    end = request['action']
    plan = dict(center=None, end=end.tolist())
    if readers is None:
        return plan
    for fold, outputs in enumerate(readers):
        for name in ('geometry', 'hy', 'shifted'):
            site = outputs[name]['site']
            key = name+str(fold)
            if site is None:
                plan[key] = end.tolist()
            else:
                v, u = divmod(site, 52)
                z = request['z'][-1, v, u]
                require(0 <= site < 1560 and z > 0, 'source')
                plan[key] = (np.linalg.solve(request['k'], [12*u+6,12*v+6,1])*z).tolist()
    return plan


def left_edge(point, k, relative):
    if point is None:
        return 280, "center"
    x, _, z = (relative @ np.r_[point,1.])[:3]
    if z <= 0:
        return (560 if x >= 0 else 0), "behind"
    u = k[0,0]*x/z + k[0,2]
    return int(np.clip(np.rint(u-31.5), 0, 560)), ("outside" if u < 0 or u >= 624 else "visible")


def timely(times, issue):
    return any(k-1 in times and k+4 in issue for k in times)


def collect(blob, plan, k):
    # Only the trusted scoring instrument receives the recorded camera stream.
    with np.load(io.BytesIO(blob)) as f:
        camera = f['camera'][:18]
        depth = f['depth_m'][:18]
        mask = f['valid_mask'][:18]
        require(np.array_equal(f['tick'][:18], np.arange(18))
                and depth.shape == mask.shape == (18,360,624), 'shared interval')
    data = {key: [] for key in plan}
    for tick in TICKS:
        relative = np.linalg.solve(camera[tick], camera[0])
        for key, point in plan.items():
            left, region = left_edge(point, k, relative)
            sl = np.s_[tick, :, left:left+64]
            data[key].append((left, depth[sl].copy(), mask[sl].copy(), region))
    return data


def score(data, notes):
    answer = {}
    for key, frames in data.items():
        hits = []
        for w in notes['witness']:
            t, u, v = (int(w[c]) for c in ('t','x','y'))
            if t not in TICKS:
                continue
            left, depth, mask, _ = frames[t-1]
            if left <= u < left+64:
                require(mask[v,u-left] and abs(float(depth[v,u-left])-w['depth']) <= 1.e-6,
                        'witness depth')
                hits.append(t)
        answer[key] = dict(hits=hits, timely=timely(hits, notes['issue']),
                           left=[f[0] for f in frames], regions=[f[3] for f in frames], cost=sum(f[1].size for f in frames))
    return answer


def run(out, root, bank):
    prefix = bank/'archive_c1/e469prepare2'
    frozen = bank/'archive_c23/e469hy1/sealed.json'
    pred = json.loads(checked(frozen.read_bytes(),
        'd5d710a93c3c4f945f114b1ee70b74d166158994583503f7aaf9a0f4e5ba9874'))
    inventory = checked((prefix/'inventory.sha256').read_bytes(),
        'da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b')
    pins = dict(line.split('  ')[::-1] for line in inventory.decode().splitlines())
    plans, intrinsics = [], []
    for i, readers in enumerate(pred):
        path = 'requests/%03d.npz'%i
        with np.load(io.BytesIO(checked((prefix/path).read_bytes(), pins[path]))) as x:
            plans.append(targets(x, readers))
            intrinsics.append(x['k'])
    require(len(plans)==40 and sum(q is not None for q in pred)==16, 'C3 coverage')
    write(out/'plans.json', plans)
    keys = json.loads(checked((prefix/'keys.json').read_bytes(), pins['manager/keys.json']))
    checked((root/'samples.csv').read_bytes(), INDEX)
    checked((root/'bench.py').read_bytes(), BENCH)
    spec = importlib.util.spec_from_file_location('bench', root/'bench.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    panel = bench.select('main', direction='P1', protocol='core')
    require(len(panel)==10, 'core')
    ledger = []
    for g, row in enumerate(panel):
        with zipfile.ZipFile(bench.get(row['id'])[1]) as bundle:
            notes = sorted(json.loads(bundle.read('notes.json')), key=lambda r:r['i'])
            require(len(notes)==4, 'four cells')
            for j, note in enumerate(notes):
                i = 4*g+j
                meta = keys[i]
                require((meta['group'],meta['history'],meta['action'])==(g,j//2,j%2)
                        and meta['truth']==note['label'] and note['i']==j, 'alignment')
                checked(bundle.read('inputs/history%d.npz'%(j//2)), meta['fingerprint'])
                with np.load(io.BytesIO(bundle.read("inputs/history%d.npz"%(j//2)))) as x:
                    require(np.array_equal(intrinsics[i], x["K"]), "intrinsics")
                    origin = x["camera"][-1]
                blob = checked(bundle.read(note['file']), note['sha'])
                with np.load(io.BytesIO(blob)) as x:
                    require(np.allclose(x["camera"][0], origin, atol=1e-6, rtol=0), "frame origin")
                receipts = collect(blob, plans[i], intrinsics[i])
                scores = score(receipts, note)
                potential = [w['t'] for w in note['witness'] if w['t'] in TICKS]
                ledger.append(dict(i=i, label=meta['truth'], matched=pred[i] is not None,
                                   possible=timely(potential, note['issue']), detail=scores))
        print(g, flush=True)
    write(out/'ledger.json', ledger)
    summary = {}
    for matched in (True, False):
        rows = [r for r in ledger if r['matched']==matched]
        block = [r for r in rows if r['label']=='BLOCK']
        require(len(block)*2==len(rows), 'balanced')
        table = {}
        for name in rows[0]['detail']:
            score_rows = [r['detail'][name] for r in block]
            billed = [r['detail'][name]['cost'] for r in rows]
            require(set(billed)=={17*360*64}, 'paid')
            table[name] = dict(any=sum(bool(s['hits']) for s in score_rows),
                               timely=sum(s['timely'] for s in score_rows), paid=sum(billed),
                               changed=sum(r['detail'][name]['left'] != r['detail']['end']['left']
                                           for r in rows))
            for status in ("outside", "behind"):
                table[name][status] = sum(r["detail"][name]["regions"].count(status) for r in rows)
            if name not in ('center','end'):
                f = int(name[-1])
                table[name]['nominated'] = sum(pred[r['i']][f][name[:-1]]['site'] is not None
                                               for r in rows)
        summary['paired' if matched else 'missing'] = dict(n=len(rows), block=len(block),
            possible=sum(r['possible'] for r in block), measures=table)
    write(out/'summary.json', summary)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
