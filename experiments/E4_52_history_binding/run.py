"""D01 frozen HY replay. The worker never opens a label file, source video or unused clean suffix."""
import gc
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from .protocol import (ARMS, HEAD, MODES, NPW, ROOMS, SELECTED, SELECTION, check,
                       check_assets, compose, digest, sha, store, verify_pack)


def tensor_sha(tensor):
    return digest(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def heads(root, device):
    from nopeworld.head.model import load_head
    result = {}
    for mode, block in (("prediction", 33), ("collision", 27)):
        net, payload = load_head(root/HEAD/mode/"head.pt", device)
        check(list(net.config.layers) == [block] and net.config.intent_head and
              not any(p.requires_grad for p in net.parameters()) and not net.training and
              payload["mode"] == mode and payload["generator"] == "hy_worldplay" and
              payload["selection"] == SELECTION[mode], "official head drift")
        result[mode] = net
    return result


def readout(net, h, cam, ends, order=None):
    check(tuple(h.shape) == (4,30,52,2048) and h.dtype == torch.bfloat16 and
          torch.isfinite(h).all(), "invalid hidden state")
    raw = net(h[None,None], cam[None], ends[None].float())
    values = {}
    for field in ("safe_logits", "intent_logits", "clearance"):
        x = raw[field][0].float()
        check(x.shape == (34,) and torch.isfinite(x).all(), "invalid output")
        values[field] = x if order is None else x[order]
    return values


def decision(values, mode):
    from nopeworld.head.choose import choose
    logit, intent = values["safe_logits"][None], values["intent_logits"][None].sigmoid()
    cfg = SELECTION[mode]
    actual = choose(logit, intent, torch.ones_like(logit, dtype=torch.bool), **cfg)
    p, intent = actual["P"][0], intent[0]
    gate = p >= cfg["tau"]
    top = int(torch.where(gate, intent+.001*p, -1.).argmax()) if gate.any() else 1
    keep = bool(gate[0] and intent[top]-intent[0] <= cfg["keep_margin"])
    pick = int(actual["choice"][0])
    check(pick == (0 if keep else top), "selector mismatch")
    return dict(**{k: v.tolist() for k,v in values.items()}, p=p.tolist(), intent=intent.tolist(),
                gate=gate.tolist(), pick=pick, top=top, back=bool(keep and top != 0))


def park(block, idx, device):
    """Offload only stored K/V between calls. Preserve dtype and the full native context."""
    def before(module, args, kwargs):
        if kwargs.get("ar_vision_inference") and not kwargs.get("cache_vision"):
            item = kwargs["kv_cache"][idx]
            for field in ("k_vision", "v_vision"):
                if item[field] is not None:
                    item[field] = item[field].to(device)

    def after(module, args, kwargs, result):
        if not kwargs.get("ar_vision_inference"):
            return
        kv = result[1] if kwargs.get("cache_vision") else kwargs["kv_cache"][idx]
        if kv is not None:
            for field in ("k_vision", "v_vision"):
                if kv.get(field) is not None:
                    kv[field] = kv[field].cpu()
    block.register_forward_pre_hook(before, with_kwargs=True)
    block.register_forward_hook(after, with_kwargs=True)


def backbone(hy, root, device, pack, text):
    from experiments.E4_27_binding.worker import stage
    cfg = yaml.safe_load((root/NPW/"configs/world_models/hy_worldplay.yaml").read_text())
    adapter = hy.HYWorldPlayAdapter(cfg)
    check(adapter.path("weights").resolve() == (root/"generators/hy_worldplay/weights").resolve(),
          "wrong weight root")
    check(adapter.path("code").resolve() == (root/"generators/hy_worldplay/HY-WorldPlay").resolve(),
          "wrong HY root")
    hy.import_hy(adapter.path("code"))
    adapter.commit_state = True
    adapter.device = device
    adapter.target_dtype = torch.bfloat16
    adapter.translation_scale = .4
    adapter.vae_lock = threading.Lock()
    adapter.args = SimpleNamespace(hold_gpu_memory=False, translation_scale=.4, prefetch=0)
    adapter.sources = {}
    adapter.contexts, missing = hy.read_text_cache(pack, [text])
    check(not missing, "missing prompt")
    wt = adapter.path("weights")
    net = hy.load_dit(wt/"runtime", wt/"ar_distilled_action_model/model.safetensors",
                      torch.device("cpu"), torch.bfloat16)
    check(len(net.double_blocks) == 54 and not any(p.requires_grad for p in net.parameters()),
          "unfrozen or incompatible HY")
    for name, module in net.named_children():
        if name != "double_blocks":
            module.to(device)
    for parameter in net.parameters(recurse=False):
        parameter.data = parameter.data.to(device)
    for buf in net.buffers(recurse=False):
        buf.data = buf.data.to(device)
    for i, block in enumerate(net.double_blocks[:34]):
        if i < 9:
            block.to(device)
        else:
            for buf in block.buffers():
                buf.data = buf.data.to(device)
            stage(block)
        park(block, i, device)
    adapter.transformer = net
    gc.collect()
    torch.cuda.empty_cache()
    return adapter


def controls(pack, key):
    rows = json.loads((pack/f"{key}.json").read_bytes())
    for i, row in enumerate(rows):
        keys = {"chunk", "pixel_fps", "instruction", "pair_id", "decision", "executed_poses"}
        if i == 6:
            keys.update(("interval_ends", "candidate_poses", "intent_length_m"))
            row["candidate_poses"] = np.asarray(row["candidate_poses"], dtype=np.float32)
        check(set(row) == keys and row["chunk"] == i and row["pair_id"] == key, "input isolation")
        row["executed_poses"] = np.asarray(row["executed_poses"], dtype=np.float32)
    check(len(rows) == 7 and np.array_equal(rows[-1]["candidate_poses"][0],
                                            rows[-1]["executed_poses"]), "command-only suffix")
    return rows


def replay_one(hy, adapter, nets, key, rows, data, noise, arm, out):
    source = compose(data["A"], data["B"], arm)
    inputs = hy.VideoInputs(clean=source.cuda(), cond=data["cond"].cuda(),
                            vision=data["vision"].cuda(), seconds=0.)
    adapter.prefetcher = SimpleNamespace(get=lambda request: inputs)
    native, step = hy.retrieve, hy.denoise_forward
    calls, result = [], {}

    def retrieve(path, start, points, dev):
        selected = list(map(int, native(path, start, points, dev)))
        check(start == 24 and selected == SELECTED, "native selection drift")
        calls.append("retrieve")
        return selected

    def denoise(dit, z, *args, **kwargs):
        check(z.shape == noise.shape and z.dtype == noise.dtype and args[5:7] == (1000,20),
              "wrong step or noise shape")
        calls.append("noise")
        return step(dit, noise, *args, **kwargs)

    def observe(hidden, cam, ends, row, *, commit_hidden):
        check(row is rows[-1] and calls == ["retrieve", "noise"], "unexpected probe")
        check(tuple(cam.shape) == (34,4,1560,2054) and cam.dtype == torch.float32 and
              torch.isfinite(cam).all(), "camera")
        rays = cam[..., :6].contiguous()
        action = cam[:, :, :1, 6:].contiguous()
        check(torch.equal(cam[..., 6:], action.expand(-1,-1,1560,-1)), "action field")
        meta = {k: tensor_sha(v) for k,v in dict(rays=rays, action=action, ends=ends).items()}
        result["camera"] = meta
        if arm == "AA":
            torch.save(dict(rays=rays.cpu(), action=action.cpu(), ends=ends.cpu()), out/f"{key}.camera.pt")
        for mode, h in (("prediction",commit_hidden[1]), ("collision",hidden[0])):
            raw = readout(nets[mode], h, cam, ends)
            state = h.detach().cpu().contiguous()
            if arm in ARMS[:4]:
                torch.save(state.clone(), out/f"{key}-{arm}-{mode}.pt")
            result[mode] = dict(**decision(raw, mode), features=tensor_sha(state))
        calls.append("probe")

    with patch.object(hy, "retrieve", retrieve), patch.object(hy, "denoise_forward", denoise):
        count, _ = adapter.replay(rows, observe, layers=[27,33], seed=ROOMS[key][1],
                                  probe=lambda row: row is rows[-1])
    check(count == 1 and calls == ["retrieve", "noise", "probe"], "forward count")
    del adapter.prefetcher
    return dict(**result, noise=tensor_sha(noise), input=tensor_sha(source), selection=SELECTED)


def event(out, **kwargs):
    message = json.dumps(dict(utc=time.time(), **kwargs), allow_nan=False)
    with (out/"events.jsonl").open("a") as log:
        print(message, file=log, flush=True)
    print(message, flush=True)


@torch.no_grad()
def main():
    root, pack, out = (Path(os.environ[x]) for x in ("A", "PACK", "E4_OUT"))
    check(not any(out.iterdir()), "nonempty output")
    check_assets(root)
    verify_pack(pack, os.environ["RECEIPT"])
    import world_models.hy_worldplay as hy
    check(Path(hy.__file__).resolve() == (root/NPW/"world_models/hy_worldplay.py").resolve(),
          "unexpected adapter source")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(202)
    dev = torch.device("cuda")
    records = json.loads((pack/"inputs.json").read_bytes())
    nets = heads(root, dev)
    rows = {key: controls(pack, key) for key in ROOMS}
    adapter = backbone(hy, root, dev, pack, rows["E4-01"][0]["instruction"])
    event(out, stage="ready", allocated=torch.cuda.memory_allocated())
    for key in ROOMS:
        data = torch.load(pack/f"{key}.pt", weights_only=True, map_location="cpu")
        raw = np.load(pack/f"{key}.npy", allow_pickle=False)
        noise = torch.from_numpy(raw).view(torch.bfloat16).to(dev)
        check(torch.isfinite(noise).all() and tensor_sha(noise) == records[key]["noise"], "noise hash")
        first = None
        for arm in ARMS:
            start = time.monotonic()
            row = replay_one(hy, adapter, nets, key, rows[key], data, noise, arm, out)
            path = out/f"{key}-{arm}.json"
            store(path, row)
            if first is None:
                first = row
            check(row["camera"] == first["camera"] and row["noise"] == first["noise"], "pair drift")
            if arm in ("self", "restore"):
                check(row == first and sha(path) == sha(out/f"{key}-AA.json"), "AA identity failure")
            event(out, stage="checked", key=key, arm=arm, seconds=time.monotonic()-start,
                  pick={m:row[m]["pick"] for m in MODES}, sha=sha(path),
                  peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
            if arm == "BB":
                tmp = out/f".{key}.pending"
                store(tmp, {p.name:sha(p) for p in out.glob(key+"*")})
                tmp.rename(out/f"{key}.ready")
    store(out/"seal.json", dict(files={p.name:sha(p) for p in out.iterdir()},
                                allocated=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved(), forwards=12))


if __name__ == "__main__":
    main()
