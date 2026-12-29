"""Identical HY operations, with CPU staging of the three visual tensors."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import NPW, check, sha, store
from experiments.E4_53_segment.capture import DT, load, telemetry, tensor_sha, clock_row, pose_input
from experiments.E4_54_phase.project import save
from experiments.E4_62_conflict.capture import PROJ, inputs, read, capture33, measure
from experiments.E4_62_conflict.score import PREP as ORIGINAL, seal
from .physics import PREP


def encode(hy, vae, vision, frames, device):
    pixels = hy.to_model_frames(frames).to(device)
    z = hy.vae_encode(vae, pixels).to(DT)
    cond = hy.build_cond(hy.vae_encode(vae, pixels[:, :, :1].contiguous()), 4)
    first = vision.encode_images(hy.vision_image(frames[0])).last_hidden_state.to(device, DT)
    check(z.shape == (1, 32, 4, 30, 52) and torch.isfinite(z).all(), "VAE chronology")
    check(z.dtype == first.dtype == DT and cond.dtype == torch.float32, "dtype")
    triplet = (z, cond, first)
    return tuple(t.cpu() for t in triplet), tuple(tensor_sha(t) for t in triplet)


def restore(batch, device):
    cpu, pins = batch
    result = tuple(t.to(device) for t in cpu)
    check(all(a.shape == b.shape and a.dtype == b.dtype and tensor_sha(b) == digest
              for a, b, digest in zip(cpu, result, pins, strict=True)), "visual handoff")
    return result


def forward(hy, dit, text, visual, pose, device, points):
    z, cond, first = visual
    poses = pose_input(pose[::4])
    path = hy.scaled(np.linalg.inv(poses[0]) @ poses, .4)
    views = np.linalg.inv(path)
    selected = list(map(int, hy.retrieve(views, 4, points, device)))
    check(selected == [0, 1, 2, 3], "history truncated")
    tap = hy.TokenTap(dit.double_blocks, [33], extract=hy.last_chunk_tokens)
    try:
        with torch.autocast(device_type="cuda", dtype=DT):
            kv = hy.text_kv(dit, text["embeds"].to(device), text["mask"].to(device), first,
                            hy.no_glyphs(device), device=device, dtype=DT)
            hy.open_commit_tap(tap, selected, 4)
            hy.write_context(dit, kv, z, cond, torch.tensor(views)[None], hy.model_intrinsics(4),
                             torch.tensor(hy.action_labels(path))[None], selected, device=device, dtype=DT)
            hidden = tap.finish()[0]
    finally:
        tap.close()
    check(tuple(hidden.shape) == (4, 30, 52, 2048) and hidden.dtype == DT
          and torch.isfinite(hidden).all(), "B33 extraction")
    return hidden, z[0], selected


def phase(name, t0):
    torch.cuda.synchronize()
    print(name, clock_row(t0), "free", torch.cuda.mem_get_info()[0], flush=True)
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def main(out, root, pin, cache, projection, old_jobs, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ["A"])
    check(Path(hy.__file__).resolve() == (base/NPW/"world_models/hy_worldplay.py").resolve(),
          "adapter path")
    index = inputs(root, pin)
    check(pin == PREP and index["direction"] == "reverse" and sha(projection) == PROJ, "prep")

    def old(tag):
        return Path((old_jobs/tag/"run").read_text().strip())

    previous = inputs(old("s62prep"), ORIGINAL)
    reference = seal(old("s62hy"), "ed9c1be42e8c563c1786a9529a270eadaf5727854479b2ef51915baa33d5f265")
    anchor, = [k for k, ids in previous["entries"].items() if 0 in ids]
    keys = sorted(index["entries"], key=lambda k: index["entries"][k][0])
    same = sorted(set(keys).intersection(previous["entries"]))
    check(len(same) == 6 and sum(len(index["entries"][k]) for k in same) == 588
          and keys[0] not in same and anchor not in keys, "control identity")
    first_set = [anchor, *same, keys[0]]
    remaining = [k for k in keys if k not in first_set]
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, "binding")
    device = torch.device("cuda")
    before, total = torch.cuda.mem_get_info()
    check(before >= int(os.environ["START_MIB"])*2**20, "post-handoff room")
    torch.cuda.set_per_process_memory_fraction(int(os.environ["CAP_MIB"])*2**20/total)
    t0 = time.monotonic()
    print("loading", before, len(keys), flush=True)
    vae, vision, dit, head, text = load(hy, base, cache, device)
    from hyvideo.models.transformers import worldplay_1_5_transformer as native
    points = hy.fixed_points(453, device)
    with np.load(projection) as f:
        proj = torch.from_numpy(f["matrix"]).cuda()
    head.cpu()
    del head
    phase("loaded", t0)
    records = {}
    for pass_id, group in enumerate((first_set, remaining)):
        dit.cpu()
        if pass_id:
            vae.to(device)
            vae.decoder.cpu()
            vision.to(device)
        phase("image resident", t0)
        features = {}
        for n, uid in enumerate(group):
            if failed:
                raise failed[0]
            x = read(old("s62prep"), previous, uid) if uid == anchor else read(root, index, uid)
            features[uid] = (encode(hy, vae, vision, x.pop("rgb"), device), x)
            if (n+1) % 25 == 0:
                print("encoded", n+1, len(group), clock_row(t0), flush=True)
        phase("encoded batch", t0)
        vae.cpu()
        vision.cpu()
        phase("offloaded", t0)
        dit.to(device)
        phase("DiT resident", t0)
        for uid in group:
            if failed:
                raise failed[0]
            staged, x = features.pop(uid)
            visual = restore(staged, device)
            audit = uid == keys[0]
            if audit:
                ref, vz, _ = forward(hy, dit, text, visual, x["pose"], device, points)
            with capture33(native) as raw:
                h, z, selected = forward(hy, dit, text, visual, x["pose"], device, points)
            if audit:
                check(torch.equal(ref, h) and torch.equal(vz, z), "native drift")
                del ref, vz
            content, err = measure(h, raw, x, proj, audit)
            hidden, vae_hash = tensor_sha(h), tensor_sha(z)
            if uid in reference["records"]:
                desc, data = (old("s62hy")/(uid+ext) for ext in (".json", ".npz"))
                check(sha(desc) == reference["records"][uid], "anchor record")
                expected = json.loads(desc.read_bytes())
                check(hidden == expected["hidden"] and vae_hash == expected["vae"]
                      and sha(data) == expected["file"], "anchor H/Z")
                with np.load(data) as prior:
                    check(set(prior.files) == set(content) and
                          all(np.array_equal(prior[k], v) for k, v in content.items()), "anchor arrays")
                    if uid == anchor:
                        check(np.any(prior["pair"]) and np.any(prior["window"]), "inactive anchor")
                print("anchor passed", uid, flush=True)
            if uid != anchor:
                data = save(out/(uid+".npz"), content)
                meta = dict(input=uid, file=data, hidden=hidden, vae=vae_hash, visual=staged[1],
                            selected=selected, errors=err, **clock_row(t0))
                record = out/(uid+".json")
                store(record, meta)
                records[uid] = sha(record)
                print("verified", len(records), uid, err, meta["peak_reserved"]//2**20,
                      round(meta["seconds"], 2), flush=True)
            del h, z, raw, content, visual, staged
        phase("completed batch", t0)
    check(records.keys() == index["entries"].keys(), "coverage")
    store(out/"done.json", dict(parent=pin, records=records, projection=PROJ, seed=453,
                                anchor=anchor, **clock_row(t0)))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])) as failed:
        main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]),
             Path(sys.argv[5]), Path(sys.argv[6]), failed)
