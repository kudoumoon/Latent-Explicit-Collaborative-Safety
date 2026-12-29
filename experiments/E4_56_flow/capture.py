"""E4.56. Measure the committed-history residual stream. No fitting or label access."""
import gc
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import (
    NPW, TEXT, TEXT_SHA, check, check_assets, digest, sha, store)
from experiments.E4_53_segment.audit import decode, read
from experiments.E4_53_segment.capture import (
    AUX, DT, PROMPT, atomic, clock_row, pose_input, telemetry, tensor_sha)
from experiments.E4_53_segment.pack import items
from experiments.E4_54_phase.project import camera_only, save
from experiments.E4_55_evidence.algebra import phase
from .manifest import (PILOT, PILOT_H, PILOT_Z, NAMES, TAPS, decoder, histories)
from .observe import Recorder
from .pool import Windows

DEVICE = torch.device("cuda")


def key(image):
    return digest(image.tobytes())


def start_cache(hy, runtime, work):
    vae = hy.load_vae(runtime, DEVICE)
    vae.decoder.cpu()
    vision = hy.load_siglip(runtime, DEVICE)
    cache = {}
    for uid, x in work():
        frame = x["rgb"][0]
        identity = key(frame)
        if identity in cache:
            check(np.array_equal(frame, cache[identity][0]), "condition collision")
            continue
        pixels = hy.to_model_frames(x["rgb"][:1]).to(DEVICE)
        cond = hy.build_cond(hy.vae_encode(vae, pixels.contiguous()), 4)
        first = vision.encode_images(hy.vision_image(frame)).last_hidden_state.to(DEVICE, DT)
        cache[identity] = (frame.copy(), cond.cpu(), first.cpu())
    return cache


def init(hy, base, text, work, t0):
    check_assets(base)
    for name, pin in AUX.items():
        check(sha(base/NPW/name) == pin, "dependency changed")
    hy.import_hy(base/"generators/hy_worldplay/HY-WorldPlay")
    check(sha(text/TEXT) == TEXT_SHA, "text mismatch")
    contexts, missing = hy.read_text_cache(text, [PROMPT])
    check(not missing, "prompt embedding missing")
    weights = base/"generators/hy_worldplay/weights"
    runtime = weights/"runtime"
    first = start_cache(hy, runtime, work)
    print("conditions", len(first), clock_row(t0), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    dit = hy.load_dit(runtime, weights/"ar_distilled_action_model/model.safetensors",
                      torch.device("cpu"), DT)
    check(len(dit.double_blocks) == 54 and not any(p.requires_grad for p in dit.parameters()),
          "HY identity")
    dit.double_blocks = dit.double_blocks[:34]
    dit.to(DEVICE)
    return dit, first, contexts[PROMPT]


def trace(hy, nets, x, z, points, windows):
    from hyvideo.models.transformers import worldplay_1_5_transformer as native
    dit, cache, text = nets
    frame, cond, first = cache[key(x["rgb"][0])]
    check(np.array_equal(frame, x["rgb"][0]), "unmatched first frame")
    poses = pose_input(x["pose"][::4])
    path = hy.scaled(np.linalg.inv(poses[0]) @ poses, .4)
    views = np.linalg.inv(path)
    selected = list(map(int, hy.retrieve(views, 4, points, DEVICE)))
    check(selected == [0, 1, 2, 3], "history length")
    stream = Recorder(windows)
    tap = hy.TokenTap(dit.double_blocks, [33], extract=hy.last_chunk_tokens)
    try:
        with torch.autocast(device_type="cuda", dtype=DT):
            kv = hy.text_kv(dit, text["embeds"].to(DEVICE), text["mask"].to(DEVICE),
                            first.to(DEVICE), hy.no_glyphs(DEVICE), device=DEVICE, dtype=DT)
            hy.open_commit_tap(tap, selected, 4)
            with stream.attach(dit, native):
                hy.write_context(dit, kv, z[None].to(DEVICE), cond.to(DEVICE),
                                 torch.tensor(views)[None], hy.model_intrinsics(4),
                                 torch.tensor(hy.action_labels(path))[None], selected,
                                 device=DEVICE, dtype=DT)
            result = tap.finish()[0]
    finally:
        tap.close()
    return result, stream


def match(proj, pins, uid, decoder_np, end, act, support):
    path = proj/(uid+".npz")
    check(sha(path) == pins[uid][0], "prior feature checksum")
    with np.load(path, allow_pickle=False) as old:
        ref = np.column_stack((old["b33"].reshape(6, -1), phase(
            old["b33_bank"], decoder_np)["c"]))
        check(np.array_equal(old["action"], act) and np.array_equal(old["support"], support),
              "queries changed")
    maxima = np.max(abs(end - ref), axis=0)
    result = [float(maxima[:24576].max()), float(maxima[24576:].max())]
    check(max(result) < 1e-8, f"projected endpoint changed {result}")
    return result


def dump_raw(out, uid, raw):
    path = out/(uid+".pt")
    cpu = {name: {k: v.detach().cpu() if v is not None else None for k, v in r.items()}
           for name, r in raw.items()}
    atomic(path, cpu)
    return sha(path)


def project_one(out, ctx, hy, nets, points, decoder_np, decoder_cuda, uid, x):
    _, _, source, idx, report, proj, meta = ctx
    prev, h, z = decode(source, uid, idx, report, x)
    if uid == PILOT:
        check(prev["hidden"] == PILOT_H and prev["vae"] == PILOT_Z, "wrong pilot")
    act, w, support = camera_only(x, "fresh")
    windows = Windows(w, decoder_cuda)
    observed, stream = trace(hy, nets, x, z, points, windows)
    check(observed.dtype == DT and torch.equal(observed.cpu(), h)
          and tensor_sha(observed) == prev["hidden"], f"native H differs for {uid}")
    matrix, audit = stream.export()
    delta = match(proj, meta["files"], uid, decoder_np, audit["end"], act, support)
    audit["support"] = support
    data_pin = save(out/(uid+".npz"), dict(parts=matrix, **audit))
    raw_pin = dump_raw(out, uid, stream.raw)
    err = audit["diag"]
    return dict(uid=uid, file=data_pin, raw=raw_pin, source=report["records"][uid],
                hidden=prev["hidden"], z=prev["vae"], frame=key(x["rgb"][0]),
                delta=delta, av=np.sqrt(err[:, 0]/err[:, 1]).tolist(),
                branch=np.sqrt(err[:, 2]/err[:, 3]).tolist())


@torch.no_grad()
def run(out, panel, mode, jobs, older, text, failed):
    from world_models import hy_worldplay as hy
    base = Path(os.environ["A"])
    check(Path(hy.__file__).resolve() == (base/NPW/"world_models/hy_worldplay.py").resolve(),
          "adapter path")
    check(mode in ("pilot", "full") and (mode == "full" or panel == "warp"), "scope")
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, "device binding")
    t0 = time.monotonic()
    before, total = torch.cuda.mem_get_info()
    check(before >= int(os.environ["START_MIB"])*2**20, "handoff room")
    torch.cuda.set_per_process_memory_fraction(int(os.environ["CAP_MIB"])*2**20/total)
    count = 1 if mode == "pilot" else 216
    ctx = histories(jobs, panel)
    pack, pin = ctx[:2]

    def work():
        return itertools.islice(items(pack, pin), count)

    print("start", mode, panel, before, pin, flush=True)
    nets = init(hy, base, text, work, t0)
    points = hy.fixed_points(453, DEVICE)
    coef = decoder(older)
    dec = torch.as_tensor(coef, device=DEVICE, dtype=torch.float64)
    print("ready", clock_row(t0), flush=True)
    model = {f"{i}.{s}": {k: v.cpu() for k, v in layer.state_dict().items()}
             for i in TAPS for s, layer in (
                 ("reg", nets[0].double_blocks[i].img_attn_proj),
                 ("cam", nets[0].double_blocks[i].img_attn_prope_proj))}
    atomic(out/"maps.pt", model)
    results = {}
    for uid, x in work():
        if failed:
            raise failed[0]
        row = project_one(out, ctx, hy, nets, points, coef, dec, uid, x)
        record = out/(uid+".json")
        row.update(clock_row(t0))
        store(record, row)
        results[uid] = sha(record)
        print("verified", len(results), uid, row["delta"], max(row["av"]), max(row["branch"]),
              row["peak_reserved"]//(2**20), round(row["seconds"], 2), flush=True)
    check(len(results) == count and (mode == "full" or set(results) == {PILOT}), "coverage")
    return dict(inputs=pin, panel=panel, mode=mode, names=NAMES, entries=results,
                maps=sha(out/"maps.pt"), seed=453, **clock_row(t0))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with telemetry(folder) as warnings:
        result = run(folder, *sys.argv[2:4], *map(Path, sys.argv[4:]), warnings)
    store(folder/"flow.json", result)
