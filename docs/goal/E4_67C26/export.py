"""Export numeric replay results only. No H, poses, frames or original depth maps."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('base','geometry','H','both','first_slot','second_slot','evidence','target','control')
SCENES = json.loads((HERE/'c26credit1.json').read_text())['scenes']


def source(directory, tag, key):
    root = HERE.parent/'E4_67C25' if tag == 'c25chosen1' else HERE
    receipt = json.loads((root/(tag+'.receipt.json')).read_text())
    path = directory/tag/'files'/key
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt[path.stem]:
        raise ValueError(key)
    if path.suffix == '.json':
        return json.loads(path.read_bytes())
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def export(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def export_swaps(directory, out):
    data = source(directory,'c26transfer1','paired.npz')
    rows = []
    for record, scores, fold in zip(data['records'],data['logits'],data['fold'],strict=True):
        i, j, side, length, first, target, control = record[:7].astype(int)
        row = dict(block=i,clear_or_contact=j,side=side,metres=(.4,.6,.8)[length],
                   family=fold,top=first,target=target,control=control,
                   target_scale=record[7],control_scale=record[8])
        for way, z in zip(('remove','add'),scores,strict=True):
            for k, name in enumerate(ARMS):
                row[way+'_'+name] = z[k,side,length]
            row[way+'_short_delta'] = abs(z[7,side,0]-z[0,side,0])
        rows.append(row)
    export(out/'interventions.csv',rows)


def export_replay(directory, out):
    runs = source(directory,'c26demo1','replay.json')
    labels = source(directory,'c25chosen1','private.npz')
    rows = []
    for kind,batch in runs.items():
        for r in batch:
            row = {k:r[k] for k in ('history','side','length','initial','p','proposal','first_q')}
            idx = r['history'],r['side'],(.4,.6,.8).index(r['length'])
            if r['initial'] != labels['base'][idx]:
                raise ValueError('request key')
            row['truth'] = str(labels['truth'][idx])
            row.update(mode=kind,paid=len(r['reads']),final=r['final'])
            for k in ('post','next_site','updated_q'):
                row[k] = r.get(k)
            for a in (1,2):
                measured = r['reads'][a-1] if len(r['reads'])>=a else None
                row[f'block{a}'] = measured['tile'] if measured else None
                row[f'points{a}'] = measured['count'][-1] if measured else None
                row[f'refuted{a}'] = int(measured['refuted'][-1]) if measured else None
            rows.append(row)
    export(out/'requests.csv',rows)


def export_memory(directory,out):
    updates = source(directory,'c26mem1','updates.json')
    rows = []
    for history, pack in enumerate(updates):
        for r in pack:
            if r['request']!=0 or r['arm'] not in ('early','C16_RGB','early_current'):
                continue
            row = dict(history=history,side=r['side'],arm=r['arm'],tile=r['tile'],
                       written=int(r['written'] is not None),removed_index=r['victim'])
            for n, points, verdict in zip((4,6,8),r['proof'],r['after'],strict=True):
                row[f'points_{n}dm'],row[f'final_{n}dm'] = points,verdict
            rows.append(row)
    export(out/'retention.csv',rows)


def export_clock(directory,out):
    x = source(directory,'c26credit1','dispatch.npz')
    y = source(directory,'c26credit1','answers.npz')
    rows = []
    for t,((branch,slot,seq),(i,a,j)) in enumerate(zip(x['index'],x['requests'],strict=True)):
        row = dict(branch=SCENES[branch],sequence=seq,request=slot,history=i,side=a,length_index=j,
                   cover=x['prefix'][t])
        for name in ('plan12','prefix12','credit','reverse','shuffle','plan16','prefix16'):
            step,before,issued,paid,after,short = x[name+'_book'][t]
            if name in ('credit','reverse','shuffle'):
                row[name+'_step'] = step
                row[name+'_before'] = before
                row[name+'_after'] = after
            row[name+'_paid'] = paid
            row[name+'_state'] = y[name][t]
        rows.append(row)
    export(out/'continuation.csv',rows)


if __name__ == '__main__':
    directory,out = map(Path,sys.argv[1:])
    for method in (export_swaps,export_replay,export_memory,export_clock):
        method(directory,out)
