"""One observed HY write per identical input. No training, row labels or execution."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import NPW, check, sha, store
from experiments.E4_53_segment.capture import load, write, telemetry, tensor_sha, clock_row
from experiments.E4_53_segment.features import masks, times, local
from experiments.E4_53_segment.scene import K
from experiments.E4_54_phase.project import phase_pools, save
from experiments.E4_59_recheck.prepare import aggregate
from experiments.E4_61_exchange.extract import features
from .prepare import identity, PIN

PROJ = "f67037a920c8b61d1b35169ec58da69f65f6e469c7b418511ad06141a74dd111"


def routes(axes):
    act = np.empty((2, 3, 4), np.float64)
    act[..., :2] = axes[:, None]
    act[..., 2], act[..., 3] = [0., .4, .6], [.4, .6, .8]
    return act


def inputs(root, pin):
    check(sha(root/"done.json") == pin and (root/"exit").read_text().strip() == "0", "prepare")
    a = json.loads((root/"done.json").read_bytes())
    check(a["trace"] == PIN and sorted(i for v in a["entries"].values() for i in v) ==
          list(range(1764)) and len(a["files"]) == 1764, "coverage")
    return a


def read(root, index, uid):
    first = None
    for i in index["entries"][uid]:
        path = root/f"{i}.npz"
        check(sha(path) == index["files"][str(i)], "input checksum")
        with np.load(path, allow_pickle=False) as f:
            check(set(f.files) == {"rgb", "pose", "axes"}, "whitelist")
            x = dict(f)
        check(identity(**x) == uid, "identity")
        if first is None:
            first = x
        else:
            check(all(np.array_equal(first[k], x[k]) for k in x), "unequal duplicate")
    return first


@contextmanager
def capture33(native):
    original = native.sequence_parallel_attention_vision
    raw = []

    def observe(q, k, v, **kwargs):
        y = original(q, k, v, **kwargs)
        if kwargs["block_idx"] == 33 and kwargs["cache_vision"]:
            check(not raw, "repeated B33")
            c = kwargs["kv_cache"][33]
            for side in (0, 1):
                query, key, val = (a[side][0].transpose(0, 1).contiguous() for a in (q, k, v))
                raw.append(dict(q=query, k=torch.cat([c["k_txt"][0], key], 1),
                                v=torch.cat([c["v_txt"][0], val], 1)))
        return y

    native.sequence_parallel_attention_vision = observe
    try:
        yield raw
    finally:
        native.sequence_parallel_attention_vision = original


def measure(h, raw, x, proj, audit):
    w, support = masks(x["pose"], K, routes(x["axes"]))
    check(len(raw) == 2 and all(r["q"].shape == (16, 6240, 128) for r in raw), "QKV")
    b33 = phase_pools(h.double(), w)[0].cpu().numpy()
    errors = []
    if audit:
        oracle = local(times(w), h.double().cpu().numpy().reshape(4, 1560, 2048))
        errors.append(float(abs(oracle-b33).max()))
    weights = torch.from_numpy(w).to(proj).reshape(13, 18, 1560)
    mask = weights-weights.mean(-1, keepdim=True)
    mask = torch.cat([mask[:1], mask[1:].reshape(3, 4, 18, 1560).mean(1)])
    parts = []
    for j, row in enumerate(raw):
        msg, err = features(row, mask, proj[j], audit)
        parts.append(msg)
        errors.extend(err)
    pair = torch.cat(parts, -1).permute(3, 0, 2, 1, 4).flatten(3).cpu().numpy()
    q = times(w).sum(3).reshape(4, 6, 1560).transpose(1, 0, 2).reshape(6, 6240)
    window = aggregate(q).reshape(2, 3, 300, 1)
    window[:, 1:] = np.diff(window, axis=1)
    check(b33.shape == (2, 3, 24576) and pair.shape == (2, 6, 300, 48)
          and all(v.dtype == np.float64 for v in (pair, b33, window))
          and (not audit or (len(errors) == 5 and max(errors) < 1e-10)), "readout integrity")
    return dict(b33=b33, pair=pair, window=window, support=support), errors


@torch.no_grad()
def main(out, root, pin, cache, projection, failed):
    import world_models.hy_worldplay as hy
    base = Path(os.environ["A"])
    check(Path(hy.__file__).resolve() == (base/NPW/"world_models/hy_worldplay.py").resolve(),
          "adapter path")
    index = inputs(root, pin)
    check(sha(projection) == PROJ, "projection")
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
    print("loading", before, len(index["entries"]), flush=True)
    nets = load(hy, base, cache, device)
    from hyvideo.models.transformers import worldplay_1_5_transformer as native
    points = hy.fixed_points(453, device)
    with np.load(projection) as f:
        proj = torch.from_numpy(f["matrix"]).cuda()
    print("ready", clock_row(t0), flush=True)
    records = {}
    for i, uid in enumerate(sorted(index["entries"], key=lambda k: index["entries"][k][0])):
        if failed:
            raise failed[0]
        x = read(root, index, uid)
        obs = {k: x[k] for k in ("rgb", "pose")}
        if i == 0:
            ref, vz, _ = write(hy, nets, obs, device, points)
        with capture33(native) as raw:
            h, z, selected = write(hy, nets, obs, device, points)
        if i == 0:
            check(torch.equal(ref, h) and torch.equal(vz, z), "native drift")
            del ref, vz
        content, err = measure(h, raw, x, proj, i == 0)
        data = save(out/(uid+".npz"), content)
        meta = dict(input=uid, file=data, hidden=tensor_sha(h), vae=tensor_sha(z),
                    selected=selected, errors=err, **clock_row(t0))
        record = out/(uid+".json")
        store(record, meta)
        records[uid] = sha(record)
        del h, z, raw, content
        print("verified", i+1, uid, err, meta["peak_reserved"]//2**20, round(meta["seconds"], 2),
              flush=True)
    check(records.keys() == index["entries"].keys(), "coverage")
    store(out/"done.json", dict(parent=pin, records=records, projection=PROJ, seed=453,
                                **clock_row(t0)))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])) as failed:
        main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]),
             Path(sys.argv[5]), failed)
