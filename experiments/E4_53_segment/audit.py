"""Replay a captured head on an independently assigned GPU. Never recompute B33."""
import json
from pathlib import Path
import os
import sys
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open

from experiments.E4_52_history_binding.protocol import HEAD, NPW, check, check_assets, sha, store
from experiments.E4_52_history_binding.score import verify
from .capture import (DT, AUX, official, telemetry, tensor_sha, clock_row)
from .pack import items


def read(path):
    return json.loads(path.read_bytes())


def accepted(pack, pin, root):
    check((root/"exit").read_text().strip() == "0", "unfinished capture")
    index, report = read(pack/"index.json"), read(root/"capture.json")
    check(sha(pack/"index.json") == pin == report["inputs"]
          and set(report["records"]) == set(index["entries"]), "capture census")
    return index, report


def decode(root, uid, index, report, x):
    path = root/(uid+".json")
    check(sha(path) == report["records"][uid], "changed score")
    rec = read(path)
    check(rec["uid"] == uid and rec["input"] == index["entries"][uid]
          and rec["pin"] == report["inputs"] and rec["selected"] == [0, 1, 2, 3]
          and len(rec["scores"]) == len(x["commands"]), "feature binding")
    for row in rec["scores"]:
        verify(row, "prediction")
    tensor = root/(uid+".pt")
    check(sha(tensor) == rec["file"], "changed tensor")
    data = torch.load(tensor, map_location="cpu", weights_only=True)
    h, z = data["h"], data["z"]
    check(tensor_sha(h) == rec["hidden"] and tensor_sha(z) == rec["vae"]
          and h.dtype == z.dtype == DT and h.shape == (4, 30, 52, 2048)
          and z.shape == (32, 4, 30, 52), "state mismatch")
    return rec, h, z


@torch.no_grad()
def audit(pack, pin, out, root, errors):
    from world_models import hy_worldplay as hy
    from nopeworld.head.model import load_head
    source = Path(os.environ["A"])
    check_assets(source)
    for name, expected in AUX.items():
        check(sha(source/NPW/name) == expected, "source drift")
    index, report = accepted(pack, pin, root)
    device = torch.device("cuda")
    check(torch.cuda.device_count() == 1, "one assigned GPU")
    start = time.monotonic()
    torch.manual_seed(453)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    check(free >= int(os.environ["START_MIB"])*2**20, "insufficient room after handoff")
    torch.cuda.set_per_process_memory_fraction(int(os.environ["CAP_MIB"])*2**20/total)
    hy.import_hy(source/"generators/hy_worldplay/HY-WorldPlay")
    from hyvideo.models.transformers.worldplay_1_5_transformer import TimestepEmbedder, get_activation_layer
    action = TimestepEmbedder(2048, get_activation_layer("silu"))
    model = source/"generators/hy_worldplay/weights/ar_distilled_action_model/model.safetensors"
    with safe_open(str(model), framework="pt", device="cpu") as f:
        state = {k.split(".", 1)[1]: f.get_tensor(k) for k in f.keys() if k.startswith("action_in.")}
    action.load_state_dict(state, strict=True)
    dit = SimpleNamespace(action_in=action.eval().requires_grad_(False).to(device, DT))
    head, info = load_head(source/HEAD/"prediction/head.pt", device)
    check(info["mode"] == "prediction" and not head.training, "prediction head")
    rows = []
    for uid, x in items(pack, pin):
        if errors:
            raise errors[0]
        rec, h, _ = decode(root, uid, index, report, x)
        before = h.to(device)
        rescored = official(hy, dit, head, before, x, device, True)
        check(tensor_sha(before) == rec["hidden"], "state mutation")
        for n, (a, b) in enumerate(zip(rec["scores"], rescored, strict=True)):
            err = max(abs(y-z) for field in ("safe_logits", "intent_logits", "p", "intent", "clearance")
                      for y, z in zip(a[field], b[field], strict=True))
            equal = all(a[field] == b[field] for field in ("gate", "top", "back", "pick"))
            check(err <= 2e-6 and equal, "cross-device prediction drift")
            rows.append(dict(key=uid, command=n, order_error=b["order_max"], error=err, same=equal))
        store(out/(uid+".json"), rescored)
        print(uid, len(rows), clock_row(start), flush=True)
    store(out/"audit.json", dict(pin=pin, original=sha(root/"capture.json"), rows=rows, **clock_row(start)))


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    with telemetry(folder) as failed:
        audit(Path(sys.argv[1]), sys.argv[2], folder, Path(sys.argv[4]), failed)
