"""GPU capture under scripts.goal_gpu. Encode 96 clips and decode only 01, 10, 11."""
import os
from pathlib import Path
import shutil
import time

import numpy as np

from scripts.gpu_plan import profile

from experiments.E4_29_increment.run import LEDGERS, check, digest, write
from .common import (BUDGET, CAPTURE, CELLS, DESIGN, GPU, GROUPS, NATIVE, PANEL, ROUNDTRIP,
                     Z_SHAPE, cell, encoded, inputs, sources, verify_group)


def admission(root):
    check(not any(root.iterdir()) and shutil.disk_usage(root).free >= BUDGET, 'output or disk')
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    check(0 < int((root.parent/'timeout').read_text()) <= 2400 and
          int(os.environ['LECS_PARENT']) == os.getppid() and
          int(os.environ['LECS_LIMIT_BYTES']) == profile('codec').allocator and uuid.startswith('GPU-') and
          any(spec in ('0=' + uuid, '1=' + uuid) for spec in os.environ['LECS_DEVICES'].split(',')),
          'run via scripts.goal_gpu on an admitted card')
    check(144 * 82_000_000 + 96 * (2 * np.prod(Z_SHAPE) + 1024) + 16 * 2**20 < BUDGET,
          'output budget')


def capture(vae, old, torch, codec, root, panel, past, targets, entries, start):
    encodings, videos = [], []
    for key in GROUPS:
        begin = time.monotonic()
        clips, origins = inputs(panel, past, targets, key)
        tensors = []
        for b, (rgb, origin) in enumerate(zip(clips, origins, strict=True)):
            z = codec.encode(vae, rgb)
            ref = entries[key[0], origin['world'], key[1], None]
            check(z.dtype == torch.bfloat16 and z.shape == (1, *Z_SHAPE) and
                  old.digest(z[:, :, :4]) == ref['past'], 'native encoding or prefix changed')
            if b == 0:
                check(old.digest(z) == ref['z'], 'Z0 differs from E4.30')
            tensors.append(z)
        codes = [z[0].contiguous().view(torch.int16).cpu().numpy().view(np.uint16) for z in tensors]
        record = encoded(key, origins, codes, entries)
        for z, words, stream in zip(tensors, codes, record['streams'], strict=True):
            check(old.digest(z) == stream['z'] and old.digest(z[:, :, :4]) == stream['past']
                  and old.digest(z[:, :, 4:]) == stream['end'], 'native encoding bytes')
            stream['file_sha256'] = codec.store(root, stream['file'], words)
        encodings.append(record)
        old.log(**record)
        for a, b in CELLS:
            row = cell(key, a, b, codes, entries)
            if not row['reused']:
                tick = time.monotonic()
                z = torch.cat((tensors[a][:, :, :4], tensors[b][:, :, 4:]), dim=2)
                check(old.digest(z) == row['z'], 'decoder input')
                y = codec.decode(vae, z)
                check(str(y.dtype) == row['dtype'] and old.digest(y[:, :, :13]) == row['prefix'],
                      'decoded history or precision changed')
                # Same dtype conversion and frame boundary as E4.30, after full-prefix verification.
                video = (y[:, :, 12:] / 2 + .5).clamp(0, 1).cpu().float()
                arr = video[0].permute(1, 2, 3, 0).contiguous().numpy()
                row.update(y=old.digest(y), rgb=digest(arr),
                           file_sha256=codec.store(root, row['file'], arr),
                           seconds=time.monotonic()-tick)
                del arr, video, y, z
            videos.append(row)
            old.log(**row)
        verify_group(root, key, origins, record, videos[-4:], entries)
        old.log(stage='checked', group=key, seconds=time.monotonic()-begin)
        del tensors, codes, clips

    files = list(root.glob('*.npy'))
    check(len(encodings) == 48 and len(videos) == 192 and sum(v['reused'] for v in videos) == 48
          and len(files) == 240, 'capture census')
    seals = {}
    for name, rows in (('encodings', encodings), ('cells', videos)):
        write(root, name + '.jsonl', rows)
        seals[name] = digest((root/(name + '.jsonl')).read_bytes())
        old.log(stage='sealed', name=name, count=len(rows), sha256=seals[name])
    stats = dict(**seals, events_before_end=digest((root/'events.jsonl').read_bytes()),
                 design=DESIGN, panel=PANEL, e415=LEDGERS[0][1], e430=CAPTURE,
                 roundtrip=ROUNDTRIP, native=NATIVE, revision=os.environ['REV'], gpu=GPU,
                 encoded=96, clips=144, reused=48, z_storage='uint16 BF16 bits [C,T,H,W], R=[:,4:]',
                 allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                 seconds=time.monotonic()-start, bytes=sum(f.stat().st_size for f in files))
    check(stats['seconds'] <= 2400 and stats['reserved'] <= int(os.environ['LECS_LIMIT_BYTES'])
          and sum(f.stat().st_size for f in root.iterdir()) < BUDGET - 2**20, 'resource budget')
    write(root, 'capture.json', stats)
    old.log(stage='end', **stats)


def main():
    start = time.monotonic()
    root, panel = Path(os.environ['E4_OUT']), Path(os.environ['PANEL'])
    admission(root)
    past, targets, entries = sources(panel, Path(os.environ['DECODED']), root)
    import torch
    from experiments.E4_15_revisit import run as old
    from experiments.E4_30_decode import run as codec

    check(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == GPU and
          torch.__version__ == NATIVE['torch'] and torch.version.cuda == NATIVE['torch_cuda']
          and old.DT == torch.bfloat16 and old.OUT == root and old.PANEL == panel, 'native runtime')
    with torch.no_grad():
        torch.manual_seed(NATIVE['seed'])
        old.initialize()
        vae = old.load_vae()
        check(vae.config.scaling_factor == NATIVE['scaling'] and vae.config.shift_factor is None
              and not vae.use_temporal_tiling and not vae.use_spatial_tiling and not vae.training
              and all(p.dtype == torch.float32 for p in vae.parameters()), 'native VAE')
        old.log(stage='begin', **NATIVE)
        capture(vae, old, torch, codec, root, panel, past, targets, entries, start)


if __name__ == '__main__':
    main()
