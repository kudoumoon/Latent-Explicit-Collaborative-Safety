"""Frozen HY NoPeWorld Prediction readout. Only camera commands and verified tail H."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_53_segment.capture import (AUX, DT, HEAD, NPW, SELECTION, check, check_assets,
    clock_row, sha, telemetry, tensor_sha)
from experiments.E4_67B_local.intervene import camera as original_camera, probe as original_probe


def action_encoder(base, hy, device):
    from safetensors import safe_open
    weights = base/'generators/hy_worldplay/weights'
    ckpt = weights/'ar_distilled_action_model/model.safetensors'
    log = Path(os.environ['W'])/'workspace/incoming/e467c5_20261225/weights.log'
    check(sha(log) == 'aa21a3755dea41ef376b0fd02fb9921d07aa3f346a90bd384301e98f730ea199'
          and max(ckpt.stat().st_ctime, ckpt.stat().st_mtime) < log.stat().st_mtime
          and ckpt.stat().st_size == 34231948208, 'C5 checked source')
    hy.import_hy(base/'generators/hy_worldplay/HY-WorldPlay')
    from hyvideo.models.transformers.worldplay_1_5_transformer import HunyuanVideo_1_5_DiffusionTransformer as DiT
    cfg = DiT.load_config(str(weights/'runtime/transformer/480p_i2v'))
    with torch.device('meta'):
        model = DiT.from_config(cfg)
        model.add_action_parameters()
    module = model.action_in.to(dtype=DT).to_empty(device='cpu')
    with safe_open(str(ckpt), 'pt', device='cpu') as f:
        state = {k[len('action_in.'):]: f.get_tensor(k).to(DT) for k in f.keys()
                 if k.startswith('action_in.')}
        module.load_state_dict(state, strict=True)
    module.to(device).eval().requires_grad_(False)
    return model, {k: tensor_sha(v) for k, v in state.items()}


def query(hy, model, head, h, movers, k, ends, device):
    from nopeworld.utils.rays import plucker_field
    n = len(movers)
    poses = np.tile(np.eye(4), (n, 5, 1, 1))
    poses[:, :, :3, 3] = np.asarray(movers)[:, None, :]*np.linspace(0, 1, 5)[None, :, None]
    intrinsic = (k[0, 0]*832, k[1, 1]*480, k[0, 2]*832, k[1, 2]*480)
    rays = plucker_field(poses[:, 1:], intrinsic, 480, 832, (30, 52), device=device)
    labels = hy.action_labels(hy.scaled(poses, .4))[:, 1:]
    with torch.autocast(device_type='cuda', dtype=DT):
        emb = model.action_in(torch.tensor(labels.reshape(-1), device=device).to(DT))
    cam = torch.cat((rays, emb.float().reshape(n, 4, 1, -1).expand(-1, -1, 1560, -1)), -1)
    check(cam.shape == (34, 4, 1560, 2054) and torch.isfinite(cam).all(), 'camera field')

    def score(c):
        return -head(h[None, None], c[None], ends[None])['safe_logits'][0].float()
    logits = score(cam)
    perm = [0, *range(33, 0, -1)]
    drift = (score(cam[perm])-logits[perm]).abs().max().item()
    check(torch.isfinite(logits).all() and drift == 0., 'order')
    return logits.tolist(), labels.tolist(), drift


@torch.no_grad()
def main(out, bind, tails, prior, pin, hpin, failed):
    import world_models.hy_worldplay as hy
    from nopeworld.head.model import load_head
    base = Path(os.environ['A'])
    check_assets(base)
    for k, v in AUX.items():
        check(sha(base/NPW/k) == v, 'dependencies')
    check(Path(hy.__file__).resolve() == (base/NPW/'world_models/hy_worldplay.py').resolve(), 'wrapper')
    check(sha(bind/'index.json') == pin and sha(tails/'index.json') == hpin and
          sha(prior/'done.json') == '75f1c1f127c645924f6ab2549e3525fc7bb68e8179944ec8c0e8b2178ce015ea', 'inputs')
    inp, receipts = [json.loads((d/'index.json').read_bytes()) for d in (bind, tails)]
    prior_pin = json.loads((prior/'done.json').read_bytes())['records']
    check(set(inp) == set(receipts) and len(inp) == 23, 'histories')
    torch.manual_seed(453)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    free, total = torch.cuda.mem_get_info()
    check(free >= int(os.environ['START_MIB'])*2**20 and torch.cuda.device_count() == 1, 'allocation')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CAP_MIB'])*2**20/total)
    start = time.monotonic()
    model, hashes = action_encoder(base, hy, device)
    head, info = load_head(base/HEAD/'prediction/head.pt', device)
    check(list(head.config.layers) == [33] and head.config.command_input and
          info['mode'] == 'prediction' and info['generator'] == 'hy_worldplay' and
          info['selection'] == SELECTION['prediction'] and not head.training, 'head')
    ends = torch.arange(1, 5, dtype=torch.float32, device=device)/6
    predictions = {}
    for i in sorted(inp, key=lambda j: inp[j]['ref'] is None):
        if failed:
            raise failed[0]
        r = inp[i]
        h = torch.load(tails/(i+'.pt'), weights_only=True, map_location='cpu')
        check(h.dtype == DT and tensor_sha(h) == receipts[i]['tail']
              and r['source'] == receipts[i]['source'], 'tail')
        h, k = h.to(device), np.array(r['K'])
        overlap = None
        if r['ref']:
            name, moves = r['ref']
            f = prior/(name+'.json')
            check(sha(f) == prior_pin[name], 'old probe pin')
            ref = json.loads(f.read_bytes())
            cam, labs = original_camera(hy, model, moves, k, device)
            original = original_probe(head, {33: h}, cam, ends, device)
            check(ref['hashes']['33'] == receipts[i]['tail'] and labs == ref['labels']
                  and original == ref['logits'], 'six-query replay')
        logits, labels, drift = query(hy, model, head, h, r['moves'], k, ends, device)
        if r['ref']:
            ix = [0, 1, 13, 27]
            check([labels[j] for j in ix] == labs[:4], 'same discrete actions')
            overlap = float(np.abs(np.array(logits)[ix]-original[:4]).max())
        predictions[i] = dict(logits=logits, labels=labels, drift=drift, overlap=overlap)
        print(len(predictions), overlap, clock_row(start), flush=True)
    (out/'index.json').write_text(json.dumps(dict(predictions=predictions, hashes=hashes,
        seed=453, bind=pin, tails=hpin), allow_nan=False))


if __name__ == '__main__':
    dest, b, t, prior, pin, hpin = sys.argv[1:]
    with telemetry(Path(dest)) as failed:
        main(Path(dest), Path(b), Path(t), Path(prior), pin, hpin, failed)
