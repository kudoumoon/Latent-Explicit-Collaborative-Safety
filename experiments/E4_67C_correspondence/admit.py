"""Trusted CPU-only C0 gate. Never exports source data or pair identities."""
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_66_admission.run import prepare, sha, digest, require, validate
from experiments.E4_66C_hy.calibration import calibrate, path_cv
from experiments.E4_67C_correspondence.geometry import geometry


def run(job):
    import v11_fetch
    import read7
    i, info, c, meta = job
    x = validate(v11_fetch.fetch(meta['trial']), depth=True, bank=False)
    for key, name in [('rgb', 'rgb'), ('depth_m', 'depth'), ('K_rgb', 'K'), ('valid', 'mask')]:
        require(digest(x[key]) == c[name], name)
    require(digest(x['camera_cv'], x['t_s']) == c['motion'] and
            digest(*(x[k] for k in sorted(x) if k not in {'rgb', 'depth_m', 'valid'}))
            == c['query'], 'motion or query')
    n, h, w = info['shape']
    require(x['rgb'].shape == (n, h, w, 3), 'shape')
    _, edge, native = calibrate(x['K_rgb'], w, h)
    require(np.allclose(native, info['native']), 'projection')
    path_cv(x['camera_cv'], x['t_s'])
    row = dict(i=i, n=n, split=meta['split'], family=meta['primary'], source=meta['source'],
               sparse='depth_uv' in x, views=[], action='unchecked')
    row['halves'] = [digest(x['rgb'][z:z+13], x['K_rgb'],
                            path_cv(x['camera_cv'][z:z+13], np.arange(13)/24))
                     for z in [0, n-13]] if n > 13 else []
    if n == 13:
        return dict(row, reason='short')
    if 'depth_uv' in x:
        require(digest(x['depth_uv']) == c['uv'], 'sparse mapping')
        return dict(row, reason='sparse_under_50pct')
    # Only use a confirmed original straight command and a verified vertical axis.
    wm = None
    if c['task'] == 'native' and not {'prefix_m', 'path_m', 'yaw_deg'} & set(x):
        import v8_read
        origin = v8_read.index8('V8_src_V7_all', 'id')[meta['id']]['origin']
        read = read7.ue if origin == 'ue' else read7.standard
        k, world, tm, bank, _, _, _ = read(meta['id'], int(meta['arm']), n, False, False)
        inv = np.linalg.inv(world[-1].astype(float))
        require(np.allclose(inv @ world, x['camera_cv'], atol=1e-6) and
                np.allclose(k, x['K_rgb']) and np.allclose(tm, x['t_s']) and
                np.allclose(inv[:3, :3] @ np.r_[bank[0], 0.], x['command_m'], atol=1e-6),
                'native motion')
        if np.linalg.norm(bank[0]) > 0:
            wm = world.astype(float), bank[0].astype(float)
            row['action'] = 'native'
    elif meta['trial'] in v11_fetch.roster()[1] and c['task'] == 'ue_light':
        require(np.allclose(x['command_m'][1], 0), 'UE motion')
        T = np.eye(4)
        T[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        if np.linalg.norm(x['command_m']) > 0:
            wm = T @ x['camera_cv'], x['command_m'][[0, 2]]
            row['action'] = 'ue_light'
    views = geometry(x, edge, native, wm)
    return dict(row, views=views, reason='paired' if any(r['pairs'] for r in views) else 'unpaired')


def groups(meta, calls):
    ids = list(range(len(meta)))
    seen = {}
    for i, (m, c) in enumerate(zip(meta, calls, strict=True)):
        for v in [('unit', m['unit']), ('parent', m['id']), ('input', c['rgb'], c['motion'], c['K'])]:
            j = seen.setdefault(v, i)
            a, b = ids[i], ids[j]
            ids = [b if x == a else x for x in ids]
    return ids


def summarize(records):
    report = {}
    for split in ('train', 'dev'):
        rows = [r for r in records if r['split'] == split]
        eligible = [r for r in rows if r['reason'] == 'paired' and r['use']]
        def pairs(r):
            return [p for v in r['views'] for p in v['pairs']]
        pp = [p for r in eligible for p in pairs(r)]
        def hard(p):
            return p[2] <= 0 and p[3]+p[4] <= 0
        def active(p):
            return p[5] is not None and any('sweep' in s for s in p[5])
        views = [v for r in eligible for v in r['views']]
        report[split] = dict(calls=len(rows), reasons=dict(Counter(r['reason'] for r in rows)),
            scope=dict(Counter(r['use'] or r['excluded'] for r in rows)),
            paired=len(eligible), units=len({r['group'] for r in eligible}),
            views=len(views), matches=sum(v['matches'] for v in views),
            all_hard=sum(v['all_hard'] for v in views), possible=sum(v['eligible'] for v in views), pairs=len(pp),
            shifted=sum(v['metres'] > .001 for v in views),
            pos_correct=sum(p[2] > 0 for p in pp), rotation_correct=sum(p[3]+p[4] > 0 for p in pp),
            hard=sum(hard(p) for p in pp), active=sum(active(p) for p in pp),
            hard_units=len({r['group'] for r in eligible if any(map(hard, pairs(r)))}),
            active_units=len({r['group'] for r in eligible if any(map(active, pairs(r)))}),
            action_paths=dict(Counter(r['action'] for r in eligible)))
    report['proceed'] = bool(report['train']['units'] and report['dev']['units'] and report['dev']['hard'])
    return report


def main(out, root, old, diag):
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    require(sha(root/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
            and sha(root/'panel.json') == '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
            and sha(old/'calls.jsonl') == '138b42dc41aa8f96ce264bc9ac49bca1f53edf9553e228fc0a0ffb633e1a9364'
            and sha(diag/'arrival.jsonl') == '7ffda1cda94a993a4454ed47c7142db390d26ebfd3abb6dd2fb841597ac3691c'
            and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4',
            'pinned tables')
    for path, pin in json.loads((old/'reader.json').read_bytes()).items():
        require(sha(Path(os.environ['B'])/path) == pin, 'reader')
    raw = {r['trial']: r for r in map(json.loads, (old/'calls.jsonl').read_text().splitlines())}
    require([r['trial'] for r in prepare()] == list(raw), 'scope')
    raw.update({r['trial']: r for r in map(json.loads, (diag/'arrival.jsonl').read_text().splitlines())})
    meta = json.loads((root/'private.json').read_bytes())
    panel = json.loads((root/'panel.json').read_bytes())['inputs']
    calls = [raw[m['trial']] for m in meta]
    require(len(calls) == len(panel) == 125, 'panel')
    ids = groups(meta, calls)
    seen = set()
    records = []
    v11_fetch.roster()
    with mp.get_context('fork').Pool(4) as pool, (out/'private.jsonl').open('x') as f:
        for i, row in enumerate(pool.imap(run, zip(range(len(panel)), panel, calls, meta))):
            require(row['i'] == i and meta[i]['split'] == calls[i]['split'], 'order')
            key = tuple(calls[i][k] for k in ('rgb', 'motion', 'K'))
            cross = len({m['split'] for j, m in enumerate(meta) if ids[i] == ids[j]}) > 1
            row.update(group=ids[i], use='include' if not cross and key not in seen else '',
                       excluded='cross' if cross else 'repeat' if key in seen else '')
            seen.add(key)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(i, row['reason'], sum(len(v['pairs']) for v in row['views']), flush=True)
            records.append(row)
    halves = [{k for r in records if r['use'] and r['split'] == split for k in r['halves']}
              for split in ('train', 'dev')]
    result = summarize(records)
    result['cross_split_clips'] = len(halves[0] & halves[1])
    if result['cross_split_clips']:
        result['proceed'] = False
    print(result)
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
