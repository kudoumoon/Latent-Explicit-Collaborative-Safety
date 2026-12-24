"""Read-only hooks around native attention. No replacement attention kernel."""
from contextlib import contextmanager
import math

import torch

BLOCKS = (15, 33)
LOCATIONS = (7*52+13, 7*52+39, 15*52+26, 22*52+13, 22*52+39)


def cpu(t):
    return t.detach().to(device='cpu',copy=True).contiguous()


@contextmanager
def trace(native, dit):
    data = {b:{} for b in BLOCKS}
    handles = []
    original = native.sequence_parallel_attention_vision

    def observe(q,k,v,**kwargs):
        result = original(q,k,v,**kwargs)
        b = kwargs['block_idx']
        if b in data and kwargs['cache_vision']:
            target = data[b]
            if 'q' in target:
                raise RuntimeError('repeated block')
            cache = kwargs['kv_cache'][b]
            for name, values in [('q',q),('k',k),('v',v)]:
                target[name] = torch.stack([cpu(x[0].transpose(0,1)) for x in values])
            for name in ('k_txt','v_txt'):
                target[name] = cpu(cache[name][0])
            target['attention'] = torch.stack([cpu(x[0]) for x in result[:2]])
        return result

    def before(mod, args, kwargs):
        if kwargs.get('ar_vision_inference') and kwargs.get('cache_vision'):
            data[kwargs['block_idx']]['input'] = cpu(kwargs['img'][0])

    def after(mod, args, kwargs, output):
        if kwargs.get('ar_vision_inference') and kwargs.get('cache_vision'):
            data[kwargs['block_idx']]['hidden'] = cpu(output[0][0])

    def intermediate(b):
        def save(mod,args):
            if 'post_attention' in data[b]:
                raise RuntimeError('repeated residual')
            data[b]['post_attention'] = cpu(args[0][0])
        return save

    try:
        native.sequence_parallel_attention_vision = observe
        for b in BLOCKS:
            block = dit.double_blocks[b]
            handles.append(block.register_forward_pre_hook(before,with_kwargs=True))
            handles.append(block.register_forward_hook(after,with_kwargs=True))
            handles.append(block.img_norm2.register_forward_pre_hook(intermediate(b)))
        yield data
    finally:
        native.sequence_parallel_attention_vision = original
        for h in handles:
            h.remove()


def mass(x, slots, device):
    """Exact normalized attention from fixed queries, including the prefix."""
    n = slots*1560
    ids = [t*1560+i for t in range(slots) for i in LOCATIONS]
    ix = torch.tensor(ids,device=device)
    for key in ('q','k','v'):
        if tuple(x[key].shape)!=(2,16,n,128):
            raise ValueError('attention layout')
    for key in ('input','post_attention','hidden'):
        if x[key].shape != (n,2048):
            raise ValueError('hidden layout')
    if x['attention'].shape != (2,n,2048):
        raise ValueError('output layout')
    buckets, errors = [], []
    for side in range(2):
        q = x['q'][side,:,ids,:].to(device,dtype=torch.float64)
        k,v = [torch.cat((x[key+'_txt'],x[key][side]),1).to(device,dtype=torch.float64)
               for key in ('k','v')]
        w = ((q @ k.transpose(-1,-2))/math.sqrt(128)).softmax(-1)
        prefix = k.shape[1]-n
        values = torch.cat([w[...,:prefix].sum(-1,keepdim=True),
                            w[...,prefix:].reshape(16,len(ids),slots,1560).sum(-1)],-1)
        if not torch.allclose(values.sum(-1),torch.ones_like(values[...,0]),atol=1e-10,rtol=0):
            raise ValueError('mass')
        ref = x['attention'][side].view(n,16,128).to(device).index_select(0,ix).transpose(0,1).double()
        relative = ((w @ v)-ref).norm()/ref.norm()
        if not 0 <= relative.item() <= .015:
            raise ValueError(f'AV disagreement {relative.item()}')
        buckets.append(cpu(values.reshape(16,slots,len(LOCATIONS),1+slots)))
        errors.append(relative.item())
        del k,v,w,ref
    x['mass'] = torch.stack(buckets)
    return errors
