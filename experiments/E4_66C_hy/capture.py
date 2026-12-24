"""V11 trusted numeric input -> native HY context. No private lookup or candidate state."""
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store, NPW
from experiments.E4_53_segment.capture import DT, load, telemetry, tensor_sha, clock_row, atomic
from experiments.E4_63_reverse.staged import restore
from .calibration import calibrate, path_cv
from .tap import BLOCKS, LOCATIONS, trace, mass, cpu


def read(root, i, item):
    p = root/'numeric'/f'{i:03d}.npz'
    check(sha(p)==item['file'], 'input changed')
    with np.load(p,allow_pickle=False) as f:
        check(set(f.files)=={'rgb','K_rgb','camera_cv','t_s'}, 'model inputs')
        x = dict(f)
    count,h,w = item['shape']
    check(x['rgb'].shape==(count,h,w,3) and x['rgb'].dtype==np.uint8, 'rgb')
    k, _, _ = calibrate(x['K_rgb'],w,h)
    check(np.array_equal(k,item['model']), 'K')
    path = path_cv(x['camera_cv'],x['t_s'])
    return x['rgb'],path,k


def encode(hy,vae,vision,frames,device):
    slots = 1+(len(frames)-1)//4
    pixels = hy.to_model_frames(frames).to(device)
    z = hy.vae_encode(vae,pixels).to(DT)
    cond = hy.build_cond(hy.vae_encode(vae,pixels[:,:,:1].contiguous()),slots)
    first = vision.encode_images(hy.vision_image(frames[0])).last_hidden_state.to(device,DT)
    check(z.shape==(1,32,slots,30,52) and z.dtype==first.dtype==DT and
          cond.dtype==torch.float32 and torch.isfinite(z).all(), 'visual type')
    triple = (z,cond,first)
    return tuple(cpu(t) for t in triple), tuple(tensor_sha(t) for t in triple)


def context(hy,dit,text,visual,path,k,device,points):
    slots = len(path)
    views = np.linalg.inv(path)
    ids = list(map(int,hy.retrieve(views,slots,points,device)))
    check(ids==list(range(slots)), 'history truncated')
    z,cond,first = visual
    tap = hy.TokenTap(dit.double_blocks,[33],extract=hy.last_chunk_tokens)
    try:
        with torch.autocast(device_type='cuda',dtype=DT):
            kv = hy.text_kv(dit,text['embeds'].to(device),text['mask'].to(device),
                            first,hy.no_glyphs(device),device=device,dtype=DT)
            hy.open_commit_tap(tap,ids,slots)
            ks = torch.tensor(k)[None,None].expand(1,slots,3,3)
            hy.write_context(dit,kv,z,cond,torch.tensor(views)[None],ks,
                             torch.tensor(hy.action_labels(path))[None],ids,device=device,dtype=DT)
            h = tap.finish()[0]
            check(tuple(h.shape)==(4,30,52,2048) and h.dtype==DT and torch.isfinite(h).all(), 'tail')
            return h
    finally:
        tap.close()


@torch.no_grad()
def main(out,root,mode,pin,cache,pilot,pilot_pin,failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ['A'])
    check(Path(hy.__file__).resolve()==(base/NPW/'world_models/hy_worldplay.py').resolve(), 'HY source')
    manifest = root/(mode+'.json')
    check(sha(manifest)==pin and mode in ('panel','pilot'),'manifest')
    obj = json.loads(manifest.read_bytes())
    entries = obj['inputs']
    n = obj['pilots']
    start = 0
    if mode=='panel':
        check((root/'exit').read_text().strip()=='0' and len(entries)==125 and
              (pilot/'exit').read_text().strip()=='0' and sha(pilot/'done.json')==pilot_pin,'pilot gate')
        check(entries[:n]==json.loads((root/'pilot.json').read_bytes())['inputs'] and
              json.loads((pilot/'done.json').read_bytes())['input']==sha(root/'pilot.json'),'same inputs')
        start = n
    else:
        check(len(entries)==n==8,'pilot support')
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count()==1,'CUDA visibility')
    device = torch.device('cuda')
    free,total = torch.cuda.mem_get_info()
    check(free>=int(os.environ['START_MIB'])*2**20,'handoff size')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CAP_MIB'])*2**20/total)
    t0 = time.monotonic()
    print('loading',mode,len(entries)-start,free,flush=True)
    vae,vision,dit,head,text = load(hy,base,cache,device)
    from hyvideo.models.transformers import worldplay_1_5_transformer as native
    points = hy.fixed_points(453,device)
    dit.cpu()
    torch.cuda.empty_cache()
    stage = {}
    for i in range(start,len(entries)):
        if failed:
            raise failed[0]
        rgb,path,k = read(root,i,entries[i])
        stage[i] = encode(hy,vae,vision,rgb,device),path,k
        del rgb
        if mode=='pilot' or i%10==0:
            print('VAE',i,clock_row(t0),flush=True)
    vae.cpu()
    vision.cpu()
    del vae,vision
    gc.collect()
    torch.cuda.empty_cache()
    dit.to(device)
    receipts = {}
    sizes = 0
    for i in range(start,len(entries)):
        if failed:
            raise failed[0]
        check(shutil.disk_usage(out).free > 50*2**30, 'disk reserve')
        staged,path,k = stage.pop(i)
        visual = restore(staged,device)
        args = (hy,dit,text,visual,path,k,device,points)
        ref = cpu(context(*args)) if mode=='pilot' else None
        with trace(native,dit) as data:
            state = context(*args)
        h = cpu(state)
        check(ref is None or torch.equal(ref,h),'native drift')
        check(torch.equal(h.reshape(-1,2048),data[33]['hidden'][-6240:]),'last chunk mismatch')
        errors = {b:mass(data[b],len(path),device) for b in BLOCKS}
        check(all(torch.isfinite(t).all().item() for rec in data.values() for t in rec.values()),
              'nonfinite features')
        projection = head.state_norm(head._project(head.state_projection,state[None,None]))
        check(torch.isfinite(projection).all(),'prediction projection')
        features = dict(blocks=data,latent=staged[0][0],state=cpu(projection))
        dest = out/f'{i:03d}.pt'
        atomic(dest,features)
        sizes += dest.stat().st_size
        check(sizes < 260*2**30,'storage cap')
        desc = dict(index=i,source=entries[i]['file'],slots=len(path),native_equal=ref is not None,
                    selected=list(range(len(path))),sample_indices=list(LOCATIONS),shape=list(projection.shape),
                    visual=staged[1],tail=tensor_sha(h),errors=errors,bytes=dest.stat().st_size,
                    sha=sha(dest),**clock_row(t0))
        meta = out/f'{i:03d}.json'
        store(meta,desc)
        receipts[str(i)] = sha(meta)
        print('saved',i,len(path),errors,sizes,clock_row(t0),flush=True)
        del data,h,state,features,projection,visual,staged,args
    store(out/'done.json',dict(input=pin,records=receipts,bytes=sizes,pilot=pilot_pin))


if __name__=='__main__':
    folder,source,mode,pin,cache,pilot,prior = sys.argv[1:]
    with telemetry(Path(folder)) as failed:
        main(Path(folder),Path(source),mode,pin,Path(cache),Path(pilot),prior,failed)
