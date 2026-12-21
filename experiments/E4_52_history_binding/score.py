"""Independent CPU accounting on the sealed D01 observations. No CUDA, no policy calls."""
import argparse
import csv
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from .protocol import (ARCHIVES, ARMS, LABEL_SHA, MODES, PAIRS, ROOMS, SELECTION,
                       SELECTED, check, digest, sha, store)


def read(path):
    return json.loads(path.read_bytes())


def table(path, rows):
    with path.open("x", newline="") as f:
        stream = csv.DictWriter(f, fieldnames=list(rows[0]))
        stream.writeheader()
        stream.writerows(rows)


def sigmoid(logit):
    return 1/(1+np.exp(-logit))


def verify(row, mode):
    cfg = SELECTION[mode]
    logits, action, clearances = [np.array(row[k], np.float32)
                                   for k in ("safe_logits","intent_logits","clearance")]
    check(all(v.shape == (34,) and np.isfinite(v).all() for v in (logits,action,clearances)),
          "non-finite or missing candidates")
    p, intent = sigmoid(logits/cfg["temperature"]), sigmoid(action)
    for k, expected in (("p",p), ("intent",intent)):
        check(np.allclose(row[k],expected,atol=2e-6,rtol=0), "sigmoid mismatch")
    gate = p >= cfg["tau"]
    winner = int(np.argmax(np.where(gate, intent+.001*p,-1))) if gate.any() else 1
    keep = bool(gate[0] and intent[winner]-intent[0] <= cfg["keep_margin"])
    chosen = 0 if keep else winner
    check(gate.tolist() == row["gate"] and winner == row["top"] and
          chosen == row["pick"] and row["back"] == bool(keep and winner != 0),
          "policy mismatch")


def labels(path):
    check(sha(path)==LABEL_SHA, "labels drift")
    result = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k, a, i = row["id"], row["arm"], int(row["action"])
            if k not in ROOMS:
                continue
            check((k,a,i) not in result and row["safe"] in ("0","1"), "duplicate or invalid geometry")
            result[k,a,i] = (int(row["safe"]), float(row["rim_m"]))
    check(set(result)=={(k,a,i) for k in ROOMS for a in "AB" for i in range(34)}, "label census")
    return result


def accounts(bank, key, mode, observed, truth, ref):
    # One vector per arm. An action is not an independent trajectory.
    panels, candidates, differences, drifts = [], [], [], []
    target = [i for i in range(34) if truth[key,"A",i][0] == 0 and truth[key,"B",i][0] == 1]
    stable = [i for i in range(34) if i != 1 and truth[key,"A",i][0] == truth[key,"B",i][0] == 1]
    check(len(target)+len(stable)==33 and {0,2}<=set(target) and 3 in stable, "geometry split")
    risk, logits, features = {}, {}, {}
    for arm in ARMS:
        score = observed[arm][mode]
        verify(score,mode)
        gate, pick = np.array(score["gate"]), score["pick"]
        risk[arm] = 1.0-np.array(score["p"])
        logits[arm] = np.array(score["safe_logits"])
        if arm not in ARMS[:4]:
            continue
        h = torch.load(bank/f"{key}-{arm}-{mode}.pt", map_location="cpu", weights_only=True)
        check(h.dtype == torch.bfloat16 and tuple(h.shape)==(4,30,52,2048)
              and digest(h.contiguous().view(torch.uint8).numpy().tobytes()) == score["features"],
              "hidden mismatch")
        features[arm] = h.float().double().reshape(-1)
        natural = arm in ("AA","BB")
        good = np.array([bool(truth[key, arm[0],i][0]) for i in range(34)]) if natural else None
        lead = dict(room=key, mode=mode, arm=arm)
        panels.append(dict(**lead, passed=int(gate.sum()), top=score["top"],
                           back=score["back"], pick=pick, dangerous=int((~good).sum()) if natural else None,
                           unsafe_pass=int((gate & ~good).sum()) if natural else None,
                           safe_block=int((~gate & good).sum()) if natural else None,
                           pick_safe=int(good[pick]) if natural else None,
                           pick_rim_m=truth[key,arm[0],pick][1] if natural else None,
                           p0=score["p"][0], p2=score["p"][2], p3=score["p"][3]))
        for i in range(34):
            candidates.append(dict(**lead, action=i, safe_logit=score["safe_logits"][i],
                                   p=score["p"][i], intent=score["intent"][i],
                                   intent_logit=score["intent_logits"][i],
                                   clearance_head=score["clearance"][i], gate=int(gate[i]),
                                   picked=int(pick==i), safe=int(good[i]) if natural else None,
                                   rim_m=truth[key,arm[0],i][1] if natural else None))
        if arm in ("AA","BA"):
            previous = ref["runs"][arm[0]]["scores"][mode]
            drifts.append(dict(**lead, ref_pick=previous["pick"], pick=pick,
                               same_top=score["top"]==previous["top"],
                               same_back=score["back"]==previous["back"],
                               gate_flips=int((gate!=(np.array(previous["p"])>=.8)).sum()),
                               max_p=float(np.max(np.abs(np.subtract(score["p"],previous["p"])))),
                               max_intent=float(np.max(np.abs(np.subtract(score["intent"],previous["intent"])))),
                               same_feature=score["features"]==previous["features"]))
    for comparison in [*PAIRS,"interaction"]:
        def delta(values):
            if comparison=="interaction":
                return values["AA"]-values["BA"]-values["AB"]+values["BB"]
            plus, minus = PAIRS[comparison]
            return values[plus]-values[minus]
        d, z = delta(risk), delta(logits)
        norm = float(torch.linalg.vector_norm(delta(features))/torch.linalg.vector_norm(features["AA"]))
        differences.append(dict(room=key, mode=mode, contrast=comparison,
                                d0=d[0], d2=d[2], d3=d[3], d03=d[0]-d[3], d23=d[2]-d[3],
                                raw_safety_d03=z[0]-z[3], raw_safety_d23=z[2]-z[3],
                                target_n=len(target), stable_n=len(stable),
                                target=float(d[target].mean()), stable=float(d[stable].mean()),
                                specificity=float(d[target].mean()-d[stable].mean()),
                                up=int((d>0).sum()), down=int((d<0).sum()), unchanged=int((d==0).sum()),
                                hidden_relative_L2=norm))
    return panels, candidates, differences, drifts


def score(root, target, label_file, archived):
    torch.set_num_threads(2)
    target.mkdir(mode=0o700)
    check((root/"exit").is_file() and (root/"primary.json").is_file(), "primary incomplete")
    bank = root/"data"
    seal = read(bank/"seal.json")
    check(read(root/"primary.json")["checksum"] == sha(bank/"seal.json") and
          seal["forwards"] == 12, "primary seal")
    for name, pin in seal["files"].items():
        check(sha(bank/name)==pin, "primary artifact mismatch "+name)
    check({p.name for p in bank.iterdir()} == set(seal["files"]) | {"seal.json"}, "unexpected file")
    events = [json.loads(line) for line in (bank/"events.jsonl").read_text().splitlines()]
    census = [(e["key"], e["arm"]) for e in events if e["stage"]=="checked"]
    check(census == [(k,a) for k in ROOMS for a in ARMS], "missing or duplicate arm")
    truth = labels(label_file)
    check(sha(archived)==ARCHIVES["paired_dit.tar.gz"], "reference checksum")
    panels, candidates, effects, drift, checks = [], [], [], [], []
    for key in ROOMS:
        with tarfile.open(archived) as src:
            ref = json.load(src.extractfile(f"bridge/result/{key}.json"))
        record = {a: read(bank/f"{key}-{a}.json") for a in ARMS}
        check(len({record[a]["input"] for a in ARMS[:4]})==4, "indistinct interventions")
        check(all(r["noise"] == ref["noise"] and r["selection"] == ref["sel"] == SELECTED and
                  r["camera"] == record["AA"]["camera"] for r in record.values()), "reference drift")
        check(all(sha(bank/f"{key}-{a}.json")==sha(bank/f"{key}-AA.json")
                  for a in ("self","restore")), "identity failure")
        for mode in MODES:
            parts = accounts(bank, key, mode, record, truth, ref)
            for target_list, rows in zip((panels,candidates,effects,drift),parts,strict=True):
                target_list.extend(rows)
        status = read(root/f"order-{key}.exit")
        if status["code"] == 0:
            other = read(root/f"order-{key}.json")
            check(other["perm"]==[0,1,*range(33,1,-1)] and len(other["rows"])==16,
                  "permutation audit census")
            seen = set()
            for row in other["rows"]:
                arm, mode = row["arm"], row["mode"]
                seen.add((arm,mode,row["order"]))
                observed = row["values"]
                verify(observed,mode)
                base = record[arm][mode]
                diff = max(abs(x-y) for field in ("safe_logits","intent_logits","p","intent","clearance")
                           for x,y in zip(observed[field],base[field],strict=True))
                same = all(observed[k]==base[k] for k in ("gate","top","pick","back"))
                check(diff<=2e-6 and same, "order or cross-device drift")
                checks.append(dict(key=key, arm=arm, mode=mode, order=row["order"],
                                   max_abs=diff, same=same))
            check(seen=={(a,m,o) for a in ARMS[:4] for m in MODES for o in ("native","permuted")},
                  "missing order or mode")
    for name, rows in (("panels",panels),("candidates",candidates),("effects",effects),
                       ("reference",drift),("order",checks)):
        if rows:
            table(target/(name+".csv"),rows)
    check((len(panels),len(candidates),len(effects),len(drift)) == (16,544,24,8), "denominators")
    audits = read(root/"audit_status.json")
    metadata = dict(run=root.name, revision=(root/"commit").read_text().strip(), rooms=list(ROOMS),
                    main_exit=int((root/"exit").read_text()), primary=read(root/"primary.json"),
                    ordered_checks=len(checks), audit=audits, peak_allocated=seal["allocated"],
                    peak_reserved=seal["reserved"], score_sha=sha(Path(__file__)),
                    input_sha=(root/"inputs.sha256").read_text().strip(),
                    files={f.name:sha(f) for f in target.iterdir()})
    store(target/"summary.json",metadata)
    print(json.dumps(metadata))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "target", "label_file", "archived"):
        ap.add_argument(arg,type=Path)
    score(**vars(ap.parse_args()))

