"""Measure localized HY propagation and query a frozen probe on unchanged states."""
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from experiments.E4_67A_paths.exchange import (
    NPW, DT, check, sha, store, read, encode, capture, atomic, clock_row,
    tensor_sha, load, restore, telemetry, PANEL,
)
from .patch import select, replace

READY = '1fba2b5040d6e739213658b496e1a66c3a70660f7d5dcb5f634c9a5f00d5b316'
MAP = '1cb94b605e5fb6761e20e922852f6db26e57691b046ec88f85c948be91907d45'


def camera(hy, dit, moves, k, device):
    from nopeworld.utils.rays import plucker_field
    poses = np.tile(np.eye(4),(6,5,1,1))
    poses[:,:,:3,3] = np.asarray(moves)[:,None,:]*np.linspace(0,1,5)[None,:,None]
    check(np.allclose(poses[1],np.eye(4)) and
          np.allclose(np.linalg.norm(poses[[4,5],-1,:3,3],axis=-1),np.linalg.norm(moves[0])),
          'query lengths')
    intrinsics = (k[0,0]*832,k[1,1]*480,k[0,2]*832,k[1,2]*480)
    rays = plucker_field(poses[:,1:],intrinsics,480,832,(30,52),device=device)
    labels = hy.action_labels(hy.scaled(poses,.4))[:,1:]
    with torch.autocast(device_type='cuda',dtype=DT):
        emb = dit.action_in(torch.tensor(labels.reshape(-1),device=device).to(DT))
    cam = torch.cat((rays,emb.float().reshape(6,4,1,-1).expand(-1,-1,1560,-1)),-1)
    check(cam.shape == (6,4,1560,2054) and torch.isfinite(cam).all(),'camera field')
    return cam, labels.tolist()


def probe(head, row, cam, ends, device):
    h = row[33].reshape(1,1,4,30,52,2048).to(device)
    result = head(h,cam[None],ends[None])
    logits = -result['safe_logits'][0].float()
    check(logits.shape == (6,) and torch.isfinite(logits).all(), 'probe')
    return logits.tolist()


@torch.no_grad()
def run(out, root, ready, geom, cache, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(),
          'native source')
    check(sha(ready/'ready.json') == READY and sha(root/'panel.json') == PANEL and
          sha(geom/'locations.json') == MAP and (geom/'exit').read_text().strip() == '0', 'pins')
    pairs = json.loads((ready/'ready.json').read_bytes())['pairs']
    maps = json.loads((geom/'locations.json').read_bytes())
    inputs = json.loads((root/'panel.json').read_bytes())['inputs']
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, 'visibility')
    device = torch.device('cuda')
    free,total = torch.cuda.mem_get_info()
    check(free >= int(os.environ['START_MIB'])*2**20, 'handoff')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CAP_MIB'])*2**20/total)
    start = time.monotonic()
    print('loading', free, flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, device)
    points = hy.fixed_points(453,device)
    dit.cpu()
    torch.cuda.empty_cache()
    staging, decisions = [], []
    for pair, loc in zip(pairs,maps,strict=True):
        check(loc['indices'] == [x['index'] for x in pair['sides']], 'alignment')
        sides = []
        for item in pair['sides']:
            i = item['index']
            rgb,path,k = read(root,i,inputs[i])
            visual,pins = encode(hy,vae,vision,rgb,device)
            check(list(pins) == item['visual'], 'encoder drift')
            sides.append((visual,path,k))
            del rgb
        check(all(np.array_equal(a,b) for a,b in zip(sides[0][1:],sides[1][1:],strict=True)),
              'cameras')
        staging.append(sides)
        choice = select([s[0][0] for s in sides],loc)
        decisions.append(choice)
        print('locked',len(staging),choice['status'],flush=True)
    store(out/'plan.json', decisions)
    vae.cpu()
    vision.cpu()
    del vae, vision
    gc.collect()
    torch.cuda.empty_cache()
    dit.to(device)
    ends = torch.arange(1,5,dtype=torch.float32,device=device)/6
    store(out/'probe.json',dict(command_input=head.config.command_input,order=[0,1,13,27,'+52.84','-52.84'],
                                ends=ends.tolist(),resolution=[480,832],seed=453))
    receipts = {}
    count = 0
    for j, sides in enumerate(staging):
        path,k = sides[0][1:]
        cam,labels = camera(hy,dit,maps[j]['moves'],k,device)
        choice = decisions[j]
        kinds = ['native','self','target']
        if choice['status'] == 'ready':
            kinds += ['off','background','transport']
        for i in (0,1):
            (a,cond,first) = sides[i][0]
            b = sides[1-i][0][0]
            seen = {}
            for kind in kinds:
                if failed:
                    raise failed[0]
                check(shutil.disk_usage(out).free > 50*2**30, 'disk')
                z,energy = (a,0.) if kind == 'native' else replace(a,b,choice,kind)
                check(torch.isfinite(z).all(), 'input finite')
                batch = z,cond,first
                pins = tuple(tensor_sha(x) for x in batch)
                visual = restore((batch,pins),device)
                row = capture(hy,dit,text,visual,path,k,device,points)
                hashes = {str(v):tensor_sha(t) for v,t in row.items()}
                logits = probe(head,row,cam,ends,device)
                if kind in ('native','self'):
                    ref = pairs[j]['sides'][i]
                    check(list(pins) == ref['visual'] and hashes['33'] == ref['tail'], 'C drift')
                if pins in seen:
                    check((hashes,logits) == seen[pins], 'nonrepeatable')
                seen[pins] = hashes,logits
                if kind == 'native':
                    perm = [0,1,3,2,5,4]
                    permuted = probe(head,row,cam[perm],ends,device)
                    check(np.array_equal(permuted,np.asarray(logits)[perm]), 'order effect')
                tag = f'{j}_{i}_{kind}'
                f = out/(tag+'.pt')
                atomic(f,row)
                meta = out/(tag+'.json')
                store(meta,dict(tag=tag,energy=energy,inputs=pins,hashes=hashes,logits=logits,
                                labels=labels,sha=sha(f),bytes=f.stat().st_size,**clock_row(start)))
                receipts[tag] = sha(meta)
                count += 1
                print('saved',count,tag,clock_row(start),flush=True)
                del row,visual
        del cam
    check(len(receipts) == count == 84, 'scope')
    store(out/'done.json',dict(records=receipts,plan=sha(out/'plan.json'),probe=sha(out/'probe.json'),
                               geometry=MAP,panel=PANEL,ready=READY))


if __name__ == '__main__':
    folder,root,ready,geom,cache = map(Path,sys.argv[1:])
    with telemetry(folder) as failed:
        run(folder,root,ready,geom,cache,failed)
