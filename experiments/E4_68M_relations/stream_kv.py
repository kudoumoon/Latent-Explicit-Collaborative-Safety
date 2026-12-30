"""Discard only the *returned* vision cache of a write-only HY feature capture.

This adapter is invalid for a subsequent denoising call. Each capture rebuilds
text KV. The caller consumes only hidden states and drops the returned table.
"""
import json

import torch

from experiments.E4_52_history_binding.protocol import check, sha
from experiments.E4_53_segment.capture import tensor_sha
CAPTURE = "13c313a355346239480288a86f85919383a2248ecda93ccdeb006ab00536df54"

BACKEND = {
    'worldplay_1_5_transformer.py':'93d77acfd7e308949a1bf1a9e0fe59aa5b5c6ec0caab62c87b094d7d065721c8',
    'modules/attention.py':'b62bc0685b3d421b2f2837a7d443ffba3ca79056dcd62588913983a56df51cfe',
}
MODE = 'write_only_v1'
PIN = '03079d3f0ad09f969b4fe132a7503d4ba9a0c799fe05137f8440f040462b6c25'


def reference(base, reference, source):
    root = base/'generators/hy_worldplay/HY-WorldPlay/hyvideo/models/transformers'
    check(all(sha(root/name)==v for name,v in BACKEND.items()),'HY call contract')
    done = reference/'done.json'
    check(sha(done)==CAPTURE,'F capture receipt')
    row = reference/'000.json'
    check(sha(row)==json.loads(done.read_bytes())['records']['000'],'F reference row')
    meta = json.loads(row.read_bytes())
    check(meta['source']==source and meta['native_repeat'] is True and meta['slots']==13 and
          meta['sha']==PIN==sha(reference/'000.pt'),'original input or weights')
    return meta


def inspect_write(blocks, write):
    """Leave all block inputs and output[0] intact. No retained references to past KV."""
    seen = []

    def after(block, args, kw, output):
        if not kw.get('ar_vision_inference'):
            return None
        check(kw.get('cache_vision') and kw['block_idx']==len(seen) and
              block is blocks[len(seen)], 'unexpected vision call')
        hidden,cache = output
        check(set(cache)=={'k_vision','v_vision'} and
              all(torch.is_tensor(x) for x in cache.values()),'vision return type')
        seen.append(kw['block_idx'])
        return hidden,{'k_vision':None,'v_vision':None}

    handles = []
    try:
        for block in blocks:
            handles.append(block.register_forward_hook(after,with_kwargs=True))
        tail = write()
        check(seen==list(range(len(blocks))),'incomplete context')
        return tail
    finally:
        for handle in handles:
            handle.remove()


def compare(state, gold):
    check(set(state)==set(gold)=={'Z','B9','B21','H'},'reference fields')
    result = {}
    for name,x in state.items():
        y = gold[name]
        check(x.dtype==y.dtype==torch.bfloat16 and x.shape==y.shape and x.size(0)==13
              and torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)),
              'bitwise mismatch '+name)
        result[name] = tensor_sha(x)
    return result


def certify(state, directory, original, visual, camera):
    check(list(visual)==original['visual'] and camera.tolist()==original['model_k']
          and tensor_sha(state['H'][-4:])==original['tail'],'reference visual, intrinsics or tail')
    gold = torch.load(directory/'000.pt',map_location='cpu',weights_only=True)
    return dict(mode=MODE,original_capture=CAPTURE,original=PIN,backend=BACKEND,
                equal=compare(state,gold),slots=13,source=original['source'])


def verify_gate(folder, seal):
    path = folder/'equivalence.json'
    check(path.is_file() and not path.is_symlink() and sha(path)==seal['equivalence'],
          'equivalence checksum')
    row = json.loads(path.read_bytes())
    check(row['mode']==MODE and row['original_capture']==CAPTURE and row['original']==PIN
          and row['backend']==BACKEND and row['slots']==13 and
          set(row['equal'])=={'Z','B9','B21','H'} and
          all(len(d)==64 for d in row['equal'].values()),'equivalence receipt')
