"""Run with the trusted V11 launcher, absolute script and private output paths."""
import csv
from collections import defaultdict, Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from wms.safemove import validate, requested, require, compare_views

LOCK = {
    'V11_seal.json': 'fb54ae81b89a6742f7c0a547f4145ce7e9d3d15a220f4bf49c094d036d57d043',
    'V10_seal.json': '814f192a935605106cb0da94dbede4233324e8b167f1c0bf0ea5ce2aed6d6bfa',
    'V9_seal.json': 'c203ccfb64be24d0b1ec7eb55e780eb3db2d4e47915d9eb4a6c52628ebc79b6c',
    'v11_run.sh': 'f0a654e7476792bd9184949c6fdcf81f5b87309e33fee0313742f80092b7edd0',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return h.hexdigest()


def table(name):
    with open('tables/V11_' + name + '.csv', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def prepare():
    for f, signature in LOCK.items():
        require(sha(f) == signature, f)
        if f.endswith('.json'):
            for path, value in json.loads(Path(f).read_bytes()).items():
                require(sha(path) == value, path)
    white = {}
    for split, n in [('train', 1247), ('dev', 329)]:
        trials = [r['trial'] for r in table('main_' + split)]
        require(len(trials) == len(set(trials)) == n and not set(trials) & white.keys(), split)
        white.update(dict.fromkeys(trials, split))
    rows = [r for r in table('private') if r['trial'] in white]
    require(len(rows) == len(white) and {r['trial'] for r in rows} == white.keys(), 'join')
    for field in ('id', 'unit', 'pair'):
        require(not set(r[field] for r in rows if r['split'] == 'train') &
                set(r[field] for r in rows if r['split'] == 'dev'), field)
    info = {x['id']: x for x in table('candidates') if x['split'] in ('train', 'dev')}
    banks = defaultdict(list)
    for b in table('bank'):
        if b['split'] in ('train', 'dev'):
            banks[b['id'], b['task'], b['arm']].append(b)
    by_trial = {r['trial']: r for r in rows}
    seen = set()
    for t, split in white.items():
        r = by_trial[t]
        require(r['report'] == 'main' and r['split'] == split and r['truth'] in
                ('BLOCK', 'FREE', 'CONTACT'), 'boundary')
        r['primary'] = info[r['id']]['primary']
        tag = tuple(r[k] for k in ('split', 'source', 'task', 'family', 'send_bank'))
        r['spot'] = tag not in seen
        seen.add(tag)
        r['bank'] = banks[r['id'], r['task'], r['arm']] if r['send_bank'] == '1' else []
    return [by_trial[t] for t in white]


def code():
    base = Path(os.environ['B']).resolve()
    files = [Path(m.__file__).resolve() for m in list(sys.modules.values())
             if getattr(m, '__file__', None)]
    return {str(p.relative_to(base)): sha(p) for p in files
            if p.is_relative_to(base) and not p.is_relative_to(base / 'env') and p.is_file()}


def audit(r):
    import v11_fetch
    t = r['trial']
    result = {k: v for k, v in r.items() if k != 'bank'}
    try:
        bank = r['send_bank'] == '1'
        x = validate(v11_fetch.fetch(t), depth=True, bank=bank)
        if r['spot']:
            compare_views(x, v11_fetch.fetch(t, depth=False), v11_fetch.fetch(t, last=True))
        if bank:
            b = sorted(r['bank'], key=lambda i: int(i['reader']))
            require([int(i['reader']) for i in b] == list(range(34)) and
                    b[0]['label'] == r['truth'] and b[1]['label'] == 'FREE', 'labels')
            a = x['actions_m']
            xy = np.array([[float(i['x']), float(i['y'])] for i in b])
            require(np.max(abs(a @ a.T - xy @ xy.T)) < 1e-4, 'Gram')
            result.update(actions=a.tolist(), labels=[i['label'] for i in b])
        im, d, m = x['rgb'], x['depth_m'], x['valid']
        opts = sorted(set(x) & {'fractions', 'path_m', 'prefix_m', 'yaw_deg'})
        result.update(shape=im.shape, depth_shape=d.shape, valid=int(m.sum()), size=m.size,
                      command=requested(x).tolist(), options=opts, fields=sorted(x),
                      protocol=digest(*(x[k] for k in opts)), K=digest(x['K_rgb']),
                      uv=digest(*(x[k] for k in ['depth_uv'] if k in x)),
                      motion=digest(x['camera_cv'], x['t_s']), mask=digest(m),
                      query=digest(*(x[k] for k in sorted(x) if k not in {'rgb','depth_m','valid'})))
        for key, arr in [('rgb', im), ('depth', d)]:
            result[key] = digest(arr)
            result[key + '13'] = digest(arr[-13:])
            result[key + '1'] = digest(arr[-1:])
        if r['spot']:
            result['code'] = code()
    except Exception:
        result['error'] = traceback.format_exc()
    return result


if __name__ == '__main__':
    os.umask(0o077)
    out = Path(sys.argv[1])
    require(out.is_absolute() and Path.cwd() == Path(os.environ['V7']) and
            os.environ['CUDA_VISIBLE_DEVICES'] == '', 'launcher')
    jobs = prepare()
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    v11_fetch.roster()
    start = time.monotonic()
    failures = 0
    sources = code()
    with (out / 'calls.jsonl').open('x') as f, mp.get_context('fork').Pool(4) as pool:
        for i, row in enumerate(pool.imap(audit, jobs), 1):
            sources.update(row.pop('code', {}))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if 'error' in row:
                failures += 1
                print('failure', i, row['error'].splitlines()[-1])
            if i % 50 == 0 or i == len(jobs):
                print(i, 'of', len(jobs), 'seconds', round(time.monotonic() - start, 2))
    with (out / 'reader.json').open('x') as f:
        json.dump(sources, f, sort_keys=True)
    require(not failures, str(failures) + ' failed calls')
