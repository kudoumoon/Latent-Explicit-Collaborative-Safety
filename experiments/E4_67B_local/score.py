"""CPU receipt and readout audit. Join physical judgments only after all writes."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import sha, check, store

TABLES = {'V8_src_physical_actions':'5ded010ec6f560ddc630e3c96f2fda16ecf27c7f4c1a044bc8983c1851852b1d',
          'new_actions':'09023daa02788e3b6ca02cbf963f3c24ed01f1c78eeb249f046e412c68798d42'}


def bank(tables, wanted):
    rows = {}
    for name, pin in TABLES.items():
        path = tables/(name+'.csv')
        check(sha(path) == pin, 'physical table')
        with path.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if r['id'] not in wanted:
                    continue
                side = int(r['side']) if name.startswith('V8') else 'AB'.index(r['side'])
                k = r['id'],side,int(r['action'])
                check(k not in rows, 'ambiguous action')
                rows[k] = r
    check(len(rows) == 68*len(wanted), 'coverage')
    return rows


def validate_actions(ref, records, moves):
    labels, sides = [], []
    actions = np.asarray(moves)
    scale = np.linalg.norm(actions[0])
    check(np.allclose(np.linalg.norm(actions[4:],axis=1),scale), 'lengths')
    check(np.allclose(actions[2:4], .8851*actions[4:],atol=1.e-5), 'symmetric directions')
    for record in records:
        check(np.allclose(actions[0],record['command'],atol=1.e-6), 'request')
        group = [ref[record['id'],int(record['arm']),i] for i in (0,1,13,27)]
        mat = np.array([[float(r['right_m']),float(r['forward_m'])] for r in group])
        labs = [r['label'] for r in group]
        check(np.max(abs(mat@mat.T-actions[:4]@actions[:4].T)) < 1.e-4, 'physical actions')
        check(labs[0] == record['truth'] and labs[1] == 'FREE', 'adjudication')
        check(np.linalg.det(mat[[0,2]]) < 0 < np.linalg.det(mat[[0,3]]), 'side')
        labels.append(labs)
        sides.append(mat)
    check(np.allclose(*sides) and {s[0] for s in labels} == {'FREE','BLOCK'}, 'pair')
    return labels


def unpack(folder, tag, done):
    fp = folder/(tag+'.json')
    tensor = folder/(tag+'.pt')
    check(sha(fp) == done['records'][tag], 'receipt')
    row = json.loads(fp.read_bytes())
    check(row['tag'] == tag and row['sha'] == sha(tensor) and
          row['bytes'] == tensor.stat().st_size, 'binding')
    states = torch.load(tensor, map_location='cpu', weights_only=True, mmap=True)
    for b in (15,33):
        h = states[b]
        check(h.dtype == torch.bfloat16 and h.shape == (4,1560,2048) and torch.isfinite(h).all(),
              'output')
        check(hashlib.sha256(h.contiguous().view(torch.uint8).numpy()).hexdigest()
              == row['hashes'][str(b)], 'digest')
    x = np.array(row['logits'],dtype=float)
    check(x.shape == (6,) and np.isfinite(x).all(), 'logits')
    return row,states,x


def score_pair(folder, j, choice, done, labs, original):
    kinds = ['native','self','target']
    if choice['status'] == 'ready':
        kinds += ['off','background','transport']
    arms = []
    private = []
    for side in (0,1):
        direction = 1 if labs[side][0]=='FREE' else -1
        deltas = {}
        for key in kinds:
            row,t,x = unpack(folder,f'{j}_{side}_{key}',done)
            if key == 'native':
                base, ref, logits = row,t,x
                check(base['hashes']['33'] == original[side]['tail'] and
                      base['inputs'] == original[side]['visual'], 'reference')
            if key == 'self':
                check(base['hashes'] == row['hashes'] and base['inputs'] == row['inputs']
                      and np.array_equal(x,logits), 'identity')
            check(row['inputs'][1:] == base['inputs'][1:] and row['labels'] == base['labels'],
                  'conditions')
            if key == 'target':
                check(row['energy'] == choice['energy'], 'L2')
            if key in ('native','self'):
                continue
            gain = direction*(x-logits)
            rel = {}
            for b in (15,33):
                orig = ref[b][-1].double()
                rel[str(b)] = ((t[b][-1].double()-orig).norm()/orig.norm()).item()
            ratio = row['energy']/choice['energy'] if choice['energy'] else None
            deltas[key] = dict(gain=gain.tolist(), contrasts=(gain[0]-gain[4:]).tolist(),
                               equal=float(gain[0]-gain[4:].mean()),relative=rel,ratio=ratio)
        private.append(dict(side=side,truth=labs[side],native=logits.tolist()))
        arms.append(deltas)
    controls = [i for i in (2,3) if all(l[i]=='FREE' for l in labs)]
    result = {}
    for key in arms[0]:
        both = [a[key] for a in arms]
        g = np.mean([a['gain'] for a in both],axis=0)
        levels = [a['ratio'] for a in both]
        result[key] = dict(gain=g.tolist(), equal=float(g[0]-g[4:].mean()),
                           free_bank=float(g[0]-g[controls].mean()) if controls else None,
                           matched=all(v is not None and .9<=v<=1.1 for v in levels),
                           ratios=levels,
                           relative={b:float(np.mean([a['relative'][b] for a in both]))
                                     for b in ('15','33')})
    for key, data in result.items():
        data['did'] = result['target']['equal']-data['equal']
        data['did_bank'] = result['target']['free_bank']-data['free_bank'] if controls else None
    order = sorted(range(2),key=lambda k:labs[k][0]=='FREE')
    gap = np.subtract(*(private[i]['native'] for i in order))
    return dict(split='train' if j<4 else 'dev', native_gap=gap.tolist(),
                bank_free=len(controls), observations=result), dict(arms=arms, records=private)


def main(out, folder, geom, root, old, ready, tables):
    torch.set_num_threads(3)
    check((folder/'exit').read_text().strip()=='0', 'GPU incomplete')
    done = json.loads((folder/'done.json').read_bytes())
    check(len(done['records']) == 84 and sha(folder/'plan.json') == done['plan']
          and sha(folder/'probe.json') == done['probe'] and sha(geom/'locations.json') == done['geometry']
          and sha(ready/'ready.json') == done['ready'], 'inputs')
    check(sha(root/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(old/'calls.jsonl') == '138b42dc41aa8f96ce264bc9ac49bca1f53edf9553e228fc0a0ffb633e1a9364',
          'A labels')
    index = json.loads((root/'private.json').read_bytes())
    rows = {r['trial']:r for r in map(json.loads,(old/'calls.jsonl').read_text().splitlines())}
    source = json.loads((ready/'ready.json').read_bytes())['pairs']
    mapping = json.loads((geom/'locations.json').read_bytes())
    plan = json.loads((folder/'plan.json').read_bytes())
    chosen = [[rows[index[i]['trial']] for i in loc['indices']] for loc in mapping]
    check(len(chosen)==len({pair[0]['unit'] for pair in chosen})==8, 'units')
    truth = bank(tables,{pair[0]['id'] for pair in chosen})
    public, private = [], []
    for j,(item,loc,pair,rec) in enumerate(zip(plan,mapping,source,chosen,strict=True)):
        check(loc['indices']==[x['index'] for x in pair['sides']] and
              item['target']==loc['target'] and item['slot']==loc['slot'] and
              item['status']==loc['status'], 'pair source')
        labs = validate_actions(truth,rec,loc['moves'])
        stats, audit = score_pair(folder,j,item,done,labs,pair['sides'])
        public.append(stats)
        private.append(audit)
        print('verified',j,flush=True)
    store(out/'private.json',private)
    store(out/'summary.json',dict(pairs=public,source=sha(folder/'done.json'),
                                  probe=json.loads((folder/'probe.json').read_bytes())))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
