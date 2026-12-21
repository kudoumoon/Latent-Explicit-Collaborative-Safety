"""One-shot independent device replay of the heads. No transformer, no new decisions."""
import json
import os
from pathlib import Path
import sys
import time

import torch

from .protocol import ARMS, MODES, ROOMS, check, check_assets, sha, store
from .run import decision, heads, readout, tensor_sha


@torch.no_grad()
def main(root, key):
    check(key in ROOMS and torch.cuda.device_count() == 1, "one visible device")
    torch.set_num_threads(2)
    torch.manual_seed(202)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(3072*2**20/torch.cuda.get_device_properties(0).total_memory)
    started = time.time()
    assets = Path(os.environ["A"])
    check_assets(assets)
    bank = root/"data"
    receipt = json.loads((bank/f"{key}.ready").read_bytes())
    check(set(receipt) == {f"{key}-{a}-{m}.pt" for a in ARMS[:4] for m in MODES}
          | {f"{key}-{a}.json" for a in ARMS[:4]} | {f"{key}.camera.pt"}, "unexpected bank")
    for file, pin in receipt.items():
        check(sha(bank/file) == pin, "input drift")
    nets = heads(assets, torch.device("cuda"))
    camera = torch.load(bank/f"{key}.camera.pt", map_location="cpu", weights_only=True)
    meta = {k:tensor_sha(v) for k,v in camera.items()}
    # In the official Prediction head candidate 0 supplies the command. STOP is 1.
    perm = [0,1,*range(33,1,-1)]
    outcomes = []
    for label, order in (("native",list(range(34))), ("permuted",perm)):
        idx = torch.tensor(order)
        rays, emb = camera["rays"][idx].cuda(), camera["action"][idx].cuda()
        cam = torch.cat([rays, emb.expand(-1,-1,1560,-1)], dim=-1)
        inv = idx.argsort().cuda()
        ends = camera["ends"].cuda()
        for arm in ARMS[:4]:
            primary = json.loads((bank/f"{key}-{arm}.json").read_bytes())
            check(primary["camera"] == meta, "camera drift")
            for mode in MODES:
                h = torch.load(bank/f"{key}-{arm}-{mode}.pt", map_location="cpu", weights_only=True)
                check(tensor_sha(h) == primary[mode]["features"], "hidden digest")
                got = decision(readout(nets[mode], h.cuda(), cam, ends, inv), mode)
                ref = primary[mode]
                diffs = {k:max(abs(x-y) for x,y in zip(got[k],ref[k],strict=True))
                         for k in ("safe_logits","intent_logits","clearance","p","intent")}
                same = all(got[k] == ref[k] for k in ("gate","top","back","pick"))
                outcomes.append(dict(order=label, arm=arm, mode=mode, max_abs=diffs,
                                     same_decision=same, values=got))
        del cam, rays, emb
    result = dict(key=key, perm=perm, rows=outcomes, start=started, end=time.time(),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    store(root/f"order-{key}.json",result)
    check(len(outcomes)==16 and all(max(r["max_abs"].values()) <= 2e-6 and
                                    r["same_decision"] for r in outcomes), "head drift")
    print(f"{key} audited {len(outcomes)} heads", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
