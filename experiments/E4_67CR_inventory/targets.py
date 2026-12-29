"""Trusted V11 process. Re-observe labels and numeric controls, never touch HY."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_66_admission.run import prepare, sha, digest, validate, require
from experiments.E4_67C_correspondence.admit import groups
from experiments.E4_66C_hy.calibration import path_cv


def inverse_depth(x, frame):
    d = x['depth_m'][frame].astype(np.float64)
    h, w = x['rgb'].shape[1:3]
    if 'depth_uv' in x:
        u, v = np.moveaxis(x['depth_uv'], -1, 0)
        tile = (v >= h/2).astype(int)*2 + (u >= w/2)
    else:
        tile = 2*(np.arange(h)[:, None] >= h/2) + (np.arange(w) >= w/2)
    output = []
    for j in range(4):
        values = d[(d > 0) & (tile == j)]
        output.append(float(np.mean(1./values)) if values.size else None)
    return output


def appearance(x):
    h, w, _ = x.shape
    return np.asarray([c.mean((0, 1)) for row in np.array_split(x, 6)
                       for c in np.array_split(row, 8, axis=1)]).ravel().tolist()


def collect(i, meta, record, group, source, extra):
    import v11_fetch
    x = validate(v11_fetch.fetch(meta['trial']), depth=True, bank=False)
    for k, name in [('rgb', 'rgb'), ('K_rgb', 'K'), ('depth_m', 'depth'), ('valid', 'mask')]:
        require(digest(x[k]) == record[name], 'data drift '+name)
    require(digest(x['camera_cv'], x['t_s']) == record['motion'] and
            digest(*(x[k] for k in sorted(x) if k not in {'rgb', 'depth_m', 'valid'}))
            == record['query'], 'movement')
    n = len(x['rgb'])
    time = x['camera_cv'].astype(float)
    path_cv(time, x['t_s'])
    pose = time[[0, 4, 8, n//2, n-5, n-1], :3]
    k = x['K_rgb']
    h, w = x['rgb'].shape[1:3]
    command = x['command_m'].astype(float)
    require(record['truth'] in ('FREE', 'BLOCK', 'CONTACT') and
            record['split'] == meta['split'], 'label')
    key = record['rgb']+record['motion']+record['K']
    return dict(index=i, group=int(group), split=meta['split'], n=n, family=meta['primary'][:2],
                source=source, key=key, query=record['query'], depth=record['depth'],
                sparse='depth_uv' in x, f1=extra, label=record['truth'],
                first=inverse_depth(x, 0), early=inverse_depth(x, 8) if n > 13 else None,
                now=inverse_depth(x, -1), origin=time[0, :3, 3].tolist(),
                forward=time[0, :3, 2].tolist(), command=command.tolist(),
                rgb0=appearance(x['rgb'][0]), rgb1=appearance(x['rgb'][-1]),
                cam=np.r_[pose.ravel(), k[0, 0]/w, k[1, 1]/h, n/45].tolist())


def main(out, root, old, diag, aligned, c0):
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    require(sha(root/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
            and sha(root/'panel.json') == '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
            and sha(old/'calls.jsonl') == '138b42dc41aa8f96ce264bc9ac49bca1f53edf9553e228fc0a0ffb633e1a9364'
            and sha(diag/'arrival.jsonl') == '7ffda1cda94a993a4454ed47c7142db390d26ebfd3abb6dd2fb841597ac3691c'
            and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4'
            and sha(aligned/'pairs.json') == 'fdc29916903938a7d3c0986ae9b80d19916eaababbf7de406b9fb49207c430ec'
            and sha(c0/'private.jsonl') == 'b5c61983bdc53547a252845b952e6f8f21e740702a2179efcf78b015eeb22e9e',
            'pinned tables')
    for path, pin in json.loads((old/'reader.json').read_bytes()).items():
        require(sha(Path(os.environ['B'])/path) == pin, 'reader')
    raw = {r['trial']: r for r in map(json.loads, (old/'calls.jsonl').read_text().splitlines())}
    require([r['trial'] for r in prepare()] == list(raw), 'scope')
    raw.update({r['trial']: r for r in map(json.loads, (diag/'arrival.jsonl').read_text().splitlines())})
    meta = json.loads((root/'private.json').read_bytes())
    panel = json.loads((root/'panel.json').read_bytes())['inputs']
    records = [raw[m['trial']] for m in meta]
    ids = groups(meta, records)
    control = [json.loads(l) for l in (c0/'private.jsonl').read_text().splitlines()]
    require(len(ids) == len(panel) == 125 and ids == [x['group'] for x in control] and
            all(r['excluded'] != 'cross' for r in control), 'grouping')
    pairs = json.loads((aligned/'pairs.json').read_bytes())
    flags = {i: j for j, pair in enumerate(pairs) for i in pair['indices']}
    require(len(flags) == 16, 'paired panel')
    v11_fetch.roster()
    with (out/'targets.jsonl').open('x') as f:
        for i, r in enumerate(records):
            row = collect(i, meta[i], r, ids[i], panel[i]['file'], flags.get(i))
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(i, row['n'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
