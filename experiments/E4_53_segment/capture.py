"""One fixed HY write for all commands. The extraction process has no label API."""
import contextlib
import ctypes
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch

from experiments.E4_27_binding.capacity import Device, checked
from experiments.E4_52_history_binding.protocol import (HEAD, NPW, SELECTION, TEXT, TEXT_SHA,
                                                         check, check_assets, sha, store)
from experiments.E4_52_history_binding.run import decision, readout, tensor_sha
from .pack import items, key

DT = torch.bfloat16
PROMPT = ("A first-person view inside a modern interior with a tiled or wooden floor, "
          "seating, windows and ceiling lights. The camera represents the viewer’s eyes.")
AUX = {"nopeworld/utils/rays.py": "a4c17ad9ad2757cfe72eb9b8b29acc9881e1d98b60970c353ee6032339a3b7ef",
       "nopeworld/utils/runtime.py": "bccfb5aa750b0839c2c5e99a87c5b4b61b9b18cae38dec07510fa42bc67929ce"}


@contextlib.contextmanager
def telemetry(out):
    """Read-only monitoring. No wall-clock or utilization cutoff."""
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    checked(lib.nvmlInit_v2())
    device = Device(lib, int(os.environ["CARD"]))
    check(device.uuid == os.environ["CUDA_VISIBLE_DEVICES"], "different physical device")
    stop, failed = threading.Event(), []
    start = time.monotonic()

    def collect():
        try:
            with (out/"nvml.jsonl").open("x") as stream:
                while True:
                    s = device.sample(os.getpid())
                    row = dict(utc=time.time(), seconds=time.monotonic()-start, used=s.owned,
                               free=s.free, sm=s.sm, memory=s.engine, other=len(s.peers))
                    print(json.dumps(row), file=stream, flush=True)
                    if stop.wait(1.):
                        return
        except BaseException as error:
            failed.append(error)

    monitor = threading.Thread(target=collect, name="nvml")
    monitor.start()
    try:
        yield failed
    finally:
        stop.set()
        monitor.join()
        checked(lib.nvmlShutdown())
    if failed:
        raise failed[0]


def atomic(path, value):
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    check(not path.exists(), "would overwrite tensor")
    tmp.rename(path)


def pose_input(poses):
    # Input axes are right/up/back. HY cameras use right/down/forward.
    return poses @ np.diag([1., -1., -1., 1.])


def commands(hy, net, x, device):
    origin = np.linalg.inv(pose_input(x["pose"][-1]))
    for world in x["commands"]:
        relative = origin @ pose_input(world)
        check(np.allclose(relative[:, 0], np.eye(4), atol=1e-6), "candidate origin")
        yield relative


def official(hy, dit, head, h, x, device, repeat):
    # Leave KEEP and STOP fixed under reordering. All heads get the same H.
    ends = torch.arange(1, 5, device=device, dtype=torch.float32)/6
    index = torch.tensor([0, 1, *range(33, 1, -1)], device=device)
    result = []
    for relative in commands(hy, dit, x, device):
        cam = hy.candidate_camera(dit, relative, scale=.4, device=device, dtype=DT)
        values = readout(head, h, cam, ends)
        row = decision(values, "prediction")
        if repeat:
            trial = readout(head, h, cam[index], ends, index)
            discrepancy = max((v-trial[k]).abs().max().item() for k, v in values.items())
            reranked = decision(trial, "prediction")
            check(discrepancy <= 2.e-6 and all(row[k] == reranked[k] for k in
                  ("pick", "back", "gate", "top")), "candidate permutation changed output")
            row["order_max"] = discrepancy
        result.append(row)
        del cam
    return result


def load(hy, base, cache, device):
    from nopeworld.head.model import load_head
    check_assets(base)
    for name, pin in AUX.items():
        check(sha(base/NPW/name) == pin, "dependency drift")
    check(sha(cache/TEXT) == TEXT_SHA, "text pin")
    contexts, missing = hy.read_text_cache(cache, [PROMPT])
    check(not missing, "fixed prompt unavailable")
    weights = base/"generators/hy_worldplay/weights"
    runtime = weights/"runtime"
    hy.import_hy(base/"generators/hy_worldplay/HY-WorldPlay")
    vae = hy.load_vae(runtime, device)
    vae.decoder.cpu()
    vision = hy.load_siglip(runtime, device)
    dit = hy.load_dit(runtime, weights/"ar_distilled_action_model/model.safetensors",
                      torch.device("cpu"), DT)
    check(len(dit.double_blocks) == 54 and not any(p.requires_grad for p in dit.parameters()),
          "unexpected HY checkpoint")
    # Exactly the native predecessor blocks of B33, no changes inside any block.
    dit.double_blocks = dit.double_blocks[:34]
    dit.to(device)
    head, info = load_head(base/HEAD/"prediction/head.pt", device)
    check(not head.training and not any(p.requires_grad for p in head.parameters())
          and info["mode"] == "prediction" and info["generator"] == "hy_worldplay"
          and list(head.config.layers) == [33] and info["selection"] == SELECTION["prediction"],
          "not frozen Prediction")
    torch.cuda.empty_cache()
    return vae, vision, dit, head, contexts[PROMPT]


def write(hy, nets, x, device, points):
    vae, vision, dit, _, text = nets
    frames = x["rgb"]
    pixels = hy.to_model_frames(frames).to(device)
    z = hy.vae_encode(vae, pixels).to(DT)
    cond = hy.build_cond(hy.vae_encode(vae, pixels[:, :, :1].contiguous()), 4)
    first = vision.encode_images(hy.vision_image(frames[0])).last_hidden_state.to(device, DT)
    check(z.shape == (1, 32, 4, 30, 52) and torch.isfinite(z).all(), "VAE chronology")
    poses = pose_input(x["pose"][::4])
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


def clock_row(t0):
    return dict(utc=time.time(), seconds=time.monotonic()-t0,
                allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


@torch.no_grad()
def run(pack, pin, out, cache, failed):
    base = Path(os.environ["A"])
    import world_models.hy_worldplay as hy
    check(Path(hy.__file__).resolve() == (base/NPW/"world_models/hy_worldplay.py").resolve(),
          "unexpected adapter")
    torch.manual_seed(453)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check(torch.cuda.device_count() == 1, "require a single assigned card")
    device = torch.device("cuda")
    t0 = time.monotonic()
    before, total = torch.cuda.mem_get_info()
    check(before >= int(os.environ["START_MIB"])*2**20, "post-handoff room")
    torch.cuda.set_per_process_memory_fraction(int(os.environ["CAP_MIB"])*2**20/total)
    print("initializing", time.time(), device, before, total, flush=True)
    nets = load(hy, base, cache, device)
    points = hy.fixed_points(453, device)
    print("loaded", clock_row(t0), flush=True)
    index = json.loads((pack/"index.json").read_bytes())
    audit = index["panel"] == "dev"
    rows = {}
    prior = os.environ.get("REUSE")
    if prior:
        resume = Path(prior)
        check(resume.resolve() != out.resolve() and (resume/"exit").is_file(), "live predecessor")
        check((resume/"commit").read_bytes() == (out/"commit").read_bytes(), "version changed")
    for i, (uid, x) in enumerate(items(pack, pin)):
        if failed:
            raise failed[0]
        if prior and (resume/(uid+".json")).is_file():
            row = json.loads((resume/(uid+".json")).read_bytes())
            check(row["uid"] == uid and row["pin"] == pin and row["input"] == index["entries"][uid]
                  and row["file"] == sha(resume/(uid+".pt")), "invalid recovered sample")
            os.link(resume/(uid+".pt"), out/(uid+".pt"))
            store(out/(uid+".json"), row)
            rows[uid] = sha(out/(uid+".json"))
            print("verified predecessor", uid, flush=True)
            continue
        began = time.monotonic()
        h, z, selected = write(hy, nets, x, device, points)
        h_hash = tensor_sha(h)
        scores = official(hy, nets[2], nets[3], h, x, device, audit or i == 0)
        check(tensor_sha(h) == h_hash, "candidate mutated H")
        if i == 0:
            repeat_h, repeat_z, _ = write(hy, nets, x, device, points)
            check(torch.equal(h, repeat_h) and torch.equal(z, repeat_z), "same-input repeat drift")
            del repeat_h, repeat_z
        data = out/(uid+".pt")
        atomic(data, dict(h=h.cpu(), z=z.cpu()))
        row = dict(uid=uid, pin=pin, input=index["entries"][uid], file=sha(data), selected=selected,
                   hidden=h_hash, vae=tensor_sha(z), scores=scores, repeat=i == 0,
                   cost=time.monotonic()-began, **clock_row(t0))
        tmp = out/(uid+".json.tmp")
        store(tmp, row)
        tmp.rename(out/(uid+".json"))
        rows[uid] = sha(out/(uid+".json"))
        print("sealed", i+1, len(index["entries"]), uid, row["cost"], row["seconds"],
              row["peak_allocated"], row["peak_reserved"], flush=True)
        del h, z
    check(rows.keys() == index["entries"].keys(), "incomplete panel")
    if failed:
        raise failed[0]
    store(out/"capture.json", dict(records=rows, inputs=pin, **clock_row(t0)))


if __name__ == "__main__":
    dst = Path(sys.argv[3])
    with telemetry(dst) as errors:
        run(Path(sys.argv[1]), sys.argv[2], dst, Path(sys.argv[4]), errors)
