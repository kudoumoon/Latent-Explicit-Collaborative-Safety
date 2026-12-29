"""Natural 45-frame decodes. No reference-video or target path in this worker."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch

from experiments.E4_15_revisit import run as old
from experiments.E4_29_increment.run import check, digest, write
from experiments.E4_30_decode.run import endpoint, store
from experiments.E4_38_reread.run import buffer
from scripts.write_jobs import FIELDS, original, upstream
from .protocol import DESIGN, LIMIT, admit, assets, selection, stem

OUT = old.OUT


def prepare(pilot):
    admit("display_probe" if pilot else "display")
    check(shutil.disk_usage(OUT).free >= LIMIT and torch.cuda.device_count() == 1 and
          torch.cuda.get_device_name() == "NVIDIA RTX 5880 Ada Generation" and
          torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", "device or disk")
    torch.manual_seed(402)
    old.initialize()
    vae = old.load_vae()
    check(vae.config.scaling_factor == 1.03682 and vae.config.shift_factor is None
          and not vae.use_temporal_tiling and not vae.use_spatial_tiling, "native VAE")
    old.log(stage="vae", torch=torch.__version__, torch_cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), precision="fp32", autocast="fp16",
            buffer="bf16", scaling=vae.config.scaling_factor, seed=402)
    return vae


def render(vae, k, z, reference, alias=None):
    start = time.monotonic()
    check(z.dtype == torch.bfloat16 and z.shape == (1, 32, 12, 30, 52) and
          old.digest(z[:, :, :4]) == reference["past"] and
          old.digest(z[:, :, :8]) == reference["z"], "first eight positions")
    x = z / vae.config.scaling_factor
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        y = vae.decode(x, return_dict=False, generator=None)[0]
    check(y.shape == (1, 3, 45, 480, 832) and y.dtype == torch.float16 and
          old.digest(y[:, :, :29]) == reference["y"], "native 29-frame prefix")
    full = old.digest(y)
    # No values are inferred from the cropped scoring region.
    video = (y / 2 + .5).clamp(0, 1)[:, :, 28:45].cpu().float()
    array = video[0].permute(1, 2, 3, 0).contiguous().numpy()
    name = "video_"+stem(k)+".npy"
    row = dict(stage="video", **dict(zip(FIELDS, k, strict=True)), alias=alias, file=name,
               first_z=reference["z"], z=old.digest(z), last_z=old.digest(z[:, :, 8:]),
               prefix=reference["y"], y=full, dtype=str(y.dtype), rgb=digest(array),
               file_sha256=store(OUT, name, array), seconds=time.monotonic()-start)
    old.log(**row)
    return row


@torch.no_grad()
def natural(index, pilot):
    start = time.monotonic()
    check(not any(OUT.iterdir()), "existing outputs")
    enc, _, _, finals = assets()
    generated = upstream(pilot, verify_files=False)
    requests, _ = selection(index, pilot)
    refs = original()
    vae = prepare(pilot)
    rows = []
    for k in requests:
        s, w, side, n, arm = k
        ref = refs[k[:4]]
        a = buffer(Path(os.environ["FEATURES"])/f"vae_{s}_{w}.npy", enc[s, w]["z"])
        b = endpoint(Path(os.environ["E418"])/("final_"+stem(k[:4])+".npy"), finals[k[:4]])
        data, row = generated[k]
        alias = row["alias"]
        if alias is not None:
            check(arm == "history" and n == 1 and alias == 0, "invalid alias")
            data, row = generated[s, w, side, 0, arm]
        check(row["file"] == "final_"+stem((*k[:3], n if alias is None else 0, arm))+".npy",
              "second endpoint name")
        c = endpoint(data/row["file"], row)
        rows.append(render(vae, k, torch.cat((a, b, c), dim=2), ref, alias))
    manifest = dict(design=DESIGN, shard=index, engineering=pilot, pid=os.getpid(),
                    inputs=json.loads(os.environ["E450_INPUTS"]), rows=rows,
                    started=start, seconds=time.monotonic()-start,
                    allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write(OUT, "natural.json", manifest)
    old.log(stage="natural_sealed", pid=os.getpid(), sha256=digest((OUT/"natural.json").read_bytes()))


if __name__ == "__main__":
    from .formal import worker_args
    natural(*worker_args(sys.argv[1:], "display"))
