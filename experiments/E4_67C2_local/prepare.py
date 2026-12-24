"""Trusted native V11 stage. Dev evaluation arrays remain separate."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_66_admission.run import validate, sha, digest
from experiments.E4_67C2_local.geometry import check, bank_check, observe

PINS = {'V8_src_physical_actions': '5ded010ec6f560ddc630e3c96f2fda16ecf27c7f4c1a044bc8983c1851852b1d',
        'new_actions': '09023daa02788e3b6ca02cbf963f3c24ed01f1c78eeb249f046e412c68798d42'}


def tables(wanted):
    rows = {}
    for name, pin in PINS.items():
        path = Path(os.environ['V7'])/'tables'/(name+'.csv')
        check(sha(path) == pin, 'bank pin')
        with path.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if r['id'] not in wanted:
                    continue
                side = int(r['side']) if name.startswith('V8') else 'AB'.index(r['side'])
                key = r['id'], side, int(r['action'])
                check(key not in rows, 'ambiguous')
                rows[key] = r
    return rows


def main(out, prep, old, targets):
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    import read7
    check(sha(prep/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(targets/'targets.jsonl') == 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
          and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4',
          'pin')
    for path, pin in json.loads((old/'reader.json').read_bytes()).items():
        check(sha(Path(os.environ['B'])/path) == pin, 'reader')
    meta = json.loads((prep/'private.json').read_bytes())
    panel = list(map(json.loads, (targets/'targets.jsonl').read_text().splitlines()))
    ids = [i for i, m in enumerate(meta) if m['source'] != 'UE' and panel[i]['n'] > 13]
    check(len(ids) == len({panel[i]['key'] for i in ids}) == 51, 'inputs')
    groups = [{panel[i]['group'] for i in ids if panel[i]['split'] == s} for s in ('train', 'dev')]
    check(not groups[0] & groups[1] and len(groups[0] | groups[1]) == 25, 'split')
    rows = tables({meta[i]['id'] for i in ids})
    v11_fetch.roster()
    index = {}
    for i in ids:
        m, p = meta[i], panel[i]
        x = validate(v11_fetch.fetch(m['trial']), depth=True, bank=False)
        check(p['index'] == i and p['split'] == m['split'] and p['split'] in ('train', 'dev')
              and not p['sparse'] and digest(x['depth_m']) == p['depth']
              and digest(x['rgb'])+digest(x['camera_cv'], x['t_s'])+digest(x['K_rgb']) == p['key']
              and digest(*(x[k] for k in sorted(x) if k not in {'rgb', 'depth_m', 'valid'}))
              == p['query'], 'source')
        n = p['n']
        arm = int(m['arm'])
        k, world, tm, moves, _, _, _ = read7.standard(m['id'], arm, n, False, False)
        inv = np.linalg.inv(world[-1].astype(float))
        check(np.allclose(inv @ world, x['camera_cv'], atol=1e-6) and
              np.allclose(k, x['K_rgb']) and np.allclose(tm, x['t_s']) and
              np.allclose(world[-1, :3, 3], 0) and
              np.allclose(inv[:3, :3] @ np.r_[moves[0], 0.], x['command_m'], atol=1e-6),
              'native frame')
        moves = moves.astype(float)
        bank_check(moves)
        ref = [rows[m['id'], arm, j] for j in range(34)]
        labels = [v['label'] for v in ref]
        check(np.allclose(moves, [[float(v['right_m']), float(v['forward_m'])] for v in ref],
                          atol=1e-6) and labels[0] == p['label'] and labels[1] == 'FREE'
              and set(labels) <= {'BLOCK', 'FREE', 'CONTACT'}, 'bank')
        frames = np.arange(4, n-13, 4)
        poses = world[frames].astype(float)
        truth, rgb = observe(k, poses, moves, x['rgb'][frames], x['depth_m'][frames].astype(float))
        name = f'{i:03d}'
        public = dict(K=k.astype(float), poses=poses, moves=moves, R=rgb)
        if p['split'] == 'train':
            public['target'] = truth['hist']
        a, b = out/(name+'.npz'), out/(name+'.eval.npz')
        with a.open('xb') as f:
            np.savez(f, **public)
        with b.open('xb') as f:
            np.savez(f, **truth, labels=labels, f1=-1 if p['f1'] is None else p['f1'])
        index[name] = dict(source=p['source'], group=p['group'], split=p['split'],
                           sha=sha(a), evaluation=sha(b))
        print(name, len(frames), flush=True)
    (out/'index.json').write_text(json.dumps(index))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
