"""Signed relative Attention x Value by sender tile, no previous risk gradients."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_54_phase.project import save
from experiments.E4_56_flow.messages import pooled
from experiments.E4_56_flow.pool import S, N
from experiments.E4_56_flow.source_audit import fetch
from experiments.E4_57_pair.extract import load_source, rotate
from .implicit import source_grid, paired_blocks


def compact(a, p, v, recv, sender, block, sizes):
    """Sum within the 300 bins. Equivalent to paired_blocks, using padded matmuls."""
    delta = a - a.sum(-1, keepdim=True) * p[:, None]
    delta = delta * (recv[:, None] != sender)
    first = sizes.cumsum(0) - sizes + S
    step = torch.arange(18, device=a.device)
    index = first[:, None] + step
    # Each bin is three rows. Consecutive source positions *within sorted order*.
    order = torch.argsort(block, stable=True)
    take = order[index.clamp_max(N-1)]
    left = delta[:, :, take] * (step < sizes[:, None])
    return (left.permute(0, 2, 1, 3) @ v[:, take]).permute(2, 1, 0, 3).flatten(2)


def features(row, w, projection, audit):
    sender, block = source_grid(w.device)
    recv = torch.arange(4, device=w.device).repeat_interleave(18)
    size = torch.bincount(block[S:], minlength=300)
    check(int(size.min()) == 15 and int(size.max()) == 18, "grid bounds")
    result = w.new_zeros((72, 300, 2, 8))
    errors = []
    for start in range(0, 16, 4):
        sl = slice(start, start+4)
        a, p, v, _ = pooled(row, sl, list(w), w.device)
        values = v @ projection[sl]
        cat = torch.cat((values, rotate(values, 4)), dim=2)
        msg = compact(a, p, cat, recv, sender, block, size)
        if audit and start == 0:
            ref = paired_blocks(a, p, cat, recv, sender, block, 300)
            errors.append(float((msg-ref).abs().max()))
            # Independent projection-after-pooling on two receiver windows.
            ref = paired_blocks(a[:, :2], p, v, recv[:2], sender, block, 300)
            exact = torch.einsum("rbhd,hdk->rbhk", ref.unflatten(2, (4, 128)), projection[sl])
            errors.append(float((exact-msg[:2].unflatten(2, (4, 16))[..., :8]).abs().max()))
            check(max(errors) < 1e-10, "projection ordering")
        result += msg.reshape(72, 300, 4, 2, 8).sum(2)
    return result.reshape(4, 6, 3, 300, 2, 8).sum(0), errors


def main(out, jobs):
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(461)
    matrix = rng.choice([-1., 1.], (2, 16, 128, 8)) / np.sqrt(8.)
    matrix_sha = save(out/"projection.npz", dict(matrix=matrix))
    proj = torch.from_numpy(matrix).cuda()
    files, parents, checks = {}, {}, []
    for panel in ("warp", "uniform"):
        folder, meta, pack, idx, _ = load_source(panel, jobs)
        parents[panel] = sha(folder/"flow.json")
        for i, uid in enumerate(sorted(meta["entries"])):
            start = time.monotonic()
            raw, desc = fetch(folder, meta, uid, pack, idx)
            mask = torch.from_numpy(desc[4]).to(proj).reshape(13, 18, S)
            mask = mask - mask.mean(-1, keepdim=True)
            w = torch.cat([mask[:1], mask[1:].reshape(3, 4, 18, S).mean(1)])
            parts = []
            for j, name in enumerate(("33.reg", "33.cam")):
                x, err = features(raw[name], w, proj[j], i == 0)
                parts.append(x)
                checks.extend(err)
            result = torch.cat(parts, -1).permute(3, 0, 2, 1, 4).flatten(3)
            check(result.shape == (2, 6, 300, 48) and uid not in files, "binding")
            files[uid] = save(out/(uid+".npz"), dict(pair=result.cpu().numpy()))
            del raw, desc
            print(len(files), panel, uid, time.monotonic()-start, torch.cuda.max_memory_allocated(),
                  torch.cuda.max_memory_reserved(), flush=True)
    check(len(files) == 432 and len(checks) == 8, "incomplete extraction")
    store(out/"done.json", dict(files=files, checks=checks, parents=parents, seed=461,
                                projection=matrix_sha))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])), torch.no_grad():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
