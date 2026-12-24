"""Trusted readback for finished or in-flight shards. No model weights or private labels."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(4*1024**2),b''):
            h.update(x)
    return h.hexdigest()


def check(value,why):
    if not value:
        raise ValueError(why)


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


def inspect(path,desc):
    check(path.stat().st_size==desc['bytes'] and sha(path)==desc['sha'],'file digest')
    x = torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    n = desc['slots']
    check(desc['selected']==list(range(n)) and n in (4,8,12),'slots')
    check(tuple(x['latent'].shape)==(1,32,n,30,52) and digest(x['latent'])==desc['visual'][0],
          'latent')
    check(list(x['state'].shape)==desc['shape'] and torch.isfinite(x['state']).all(),'projection')
    record = dict(state=digest(x['state']),latent=digest(x['latent']),tail=desc['tail'],
                  slots=n,bytes=desc['bytes'],blocks={})
    for b in (15,33):
        t = x['blocks'][b]
        require = {'q','k','v','k_txt','v_txt','attention','input','post_attention','hidden','mass'}
        check(set(t)==require and all(torch.isfinite(v).all() for v in t.values()),'feature fields')
        check(t['q'].shape==t['k'].shape==t['v'].shape==(2,16,1560*n,128),'layout')
        check(t['k_txt'].shape==t['v_txt'].shape and t['k_txt'].shape[1]>0,'prefix')
        check(t['input'].shape==t['post_attention'].shape==t['hidden'].shape==(n*1560,2048),
              'context')
        check(t['attention'].shape==(2,n*1560,2048),'attention')
        m = t['mass']
        check(m.shape==(2,16,n,5,n+1) and m.min()>=0 and
              (m.sum(-1)-1).abs().max().item()<=1e-10,'probability sum')
        check(t['hidden'].dtype==torch.bfloat16 and m.dtype==torch.float64,'precision')
        if b==33:
            check(digest(t['hidden'][-6240:])==desc['tail'],'tail hash')
        record['blocks'][str(b)] = dict(hidden=digest(t['hidden']),
            latest_to_prior=m[:,:,-1,:,1:-1].sum(-1).mean((1,2)).tolist(),
            latest_to_text=m[:,:,-1,:,0].mean((1,2)).tolist(),
            types={k:str(v.dtype) for k,v in t.items()},prefix=t['k_txt'].shape[1])
    return record


def wait_file(file,folder):
    while not file.is_file() or not file.stat().st_size:
        if (folder/'exit').exists() and file.name!='exit':
            raise RuntimeError('incomplete upstream '+file.name)
        time.sleep(2)


def run(folder,target,manifest,lo,hi):
    inputs = json.loads(manifest.read_bytes())['inputs']
    torch.set_num_threads(2)
    digests = {}
    with (target/'check.jsonl').open('x') as stream:
        for i in range(lo,hi):
            meta = folder/f'{i:03d}.json'
            wait_file(meta,folder)
            time.sleep(.05)
            row = json.loads(meta.read_bytes())
            check(i==row['index'] and row['source']==inputs[i]['file'],'provenance')
            check((inputs[i]['shape'][0]-1)//4+1==row['slots'],'context length')
            check(row['native_equal']==(lo==0),'pilot coverage')
            digests[str(i)] = sha(meta)
            stats = inspect(folder/f'{i:03d}.pt',row)
            stats['i'] = i
            print(json.dumps(stats,allow_nan=False),file=stream,flush=True)
            if i%5==0 or i==hi-1:
                print('read back',i,flush=True)
    wait_file(folder/'exit',folder)
    check((folder/'exit').read_text().strip()=='0','upstream exit')
    receipt = json.loads((folder/'done.json').read_bytes())
    check(receipt['records']==digests and receipt['input']==sha(manifest),'receipt')
    with (target/'verified.json').open('x') as f:
        json.dump(dict(source=sha(folder/'done.json'),records=sha(target/'check.jsonl'),
                       first=lo,end=hi),f)


if __name__=='__main__':
    os.umask(0o077)
    run(*map(Path,sys.argv[1:4]),*map(int,sys.argv[4:6]))
