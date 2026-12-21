"""CPU-only gate for the frozen encoding experiment. Keep labels outside the pack."""
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile

import numpy as np
import torch

from .protocol import (ARCHIVES, ARMS, ROOMS, ROW_SHA, SELECTED, TEXT, TEXT_SHA,
                       check, check_assets, compose, digest, sha, store, verify_pack)


def member(archive, name):
    item = archive.getmember(name)
    check(item.isfile() and item.name == name, "not a regular archive input")
    return archive.extractfile(item).read()


def extract_rows(raw, key):
    room, seed = ROOMS[key]
    rows = sorted((r for r in raw if r["pair_id"] == key), key=lambda r: r["chunk"])
    check(len(rows) == 7 and [r["chunk"] for r in rows] == list(range(7)), "missing row")
    check(int(digest(f"202:{room}".encode())[:8], 16) == seed, "seed mismatch")
    clean = []
    for i, row in enumerate(rows):
        check(row["scene"] == room and row["pixel_fps"] == 24 and
              digest(row["instruction"].encode())+".pt" == TEXT, "scene/clock/text")
        last = i == 6
        check(row["decision"] == last, "decision point")
        record = {k: row[k] for k in ("chunk", "pixel_fps", "instruction", "pair_id", "decision")}
        if last:
            check(row["history_end_frame"] == 92 and row["candidate_mask"] == [True]*34
                  and row["keep_index"] == 0 and row["intent_length_m"] > .001, "candidate set")
            check(np.shape(row["candidate_poses"]) == (34,5,4,4), "camera shape")
            record.update({k: row[k] for k in ("candidate_poses", "interval_ends", "intent_length_m")})
            # The adapter requests a rectangular path array, even for a probed
            # chunk. Fill the last poses with the known command, not future truth.
            record["executed_poses"] = row["candidate_poses"][0]
        else:
            record["executed_poses"] = row["executed_poses"]
        check(np.shape(record["executed_poses"]) == (5,4,4), "pose shape")
        clean.append(record)
    return clean


def main():
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU preparation only")
    torch.set_num_threads(2)
    root = Path(os.environ["A"])
    archives = Path(os.environ["PAIR_ARCHIVES"])
    sample = Path(os.environ["PAIR_SAMPLE"])
    out = Path(os.environ["PACK"])
    out.mkdir(mode=0o700)
    check_assets(root)
    for name, pin in ARCHIVES.items():
        check(sha(archives/name) == pin, f"archive drift: {name}")
    with tarfile.open(archives/"hy_support_contexts.tar.gz") as tar:
        raw = member(tar, "hy_cycle/bridge/llm/"+TEXT)
        check(digest(raw) == TEXT_SHA, "prompt cache")
        (out/TEXT).write_bytes(raw)
    source = {}
    for arm, expected in ROW_SHA.items():
        path = sample/arm/"task1/rows/hy_worldplay.jsonl.gz"
        check(sha(path) == expected, "row version")
        with gzip.open(path, "rt") as stream:
            source[arm] = [json.loads(line) for line in stream]
    with (tarfile.open(archives/"paired_dit_inputs.tar.gz") as inp,
          tarfile.open(archives/"paired_dit_encodings.tar.gz") as enc):
        plan = json.loads(member(inp, "bridge/bridge_plan.json"))
        anchors = json.loads(member(inp,"bridge/anchors.json"))
        manifest = json.loads(member(inp,"bridge/input/manifest.json"))
        hashes = json.loads(member(enc,"bridge/embedding_sha.json"))
        check(all(manifest[a+".jsonl.gz"] == s for a,s in ROW_SHA.items()), "manifest drift")
        evidence = {}
        for key, (_, seed) in ROOMS.items():
            rows = extract_rows(source["A"], key)
            check(rows == extract_rows(source["B"], key), "mismatched candidate/pose history")
            store(out/f"{key}.json", rows)
            spec = plan[key]
            check(spec["gap"] == 1 and anchors[key]["native"] == SELECTED == spec["sel"]
                  == spec["normal"] and seed == spec["seed"], "non-native plan")
            pin = anchors[key]["noise"]
            noise = np.load(BytesIO(member(inp, "bridge/"+pin+".npy")), allow_pickle=False)
            check(noise.dtype == np.uint16 and digest(noise.tobytes()) == pin, "wrong BF16 anchor")
            np.save(out/f"{key}.npy", noise, allow_pickle=False)
            pairs, pins = {}, {}
            for arm in "AB":
                name = key+arm+".pt"
                raw = member(enc, "bridge/"+name)
                pins[arm] = digest(raw)
                check(pins[arm] == hashes[name], "embedding digest")
                data = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
                clean = data["clean"]
                check(clean.dtype == torch.bfloat16 and clean.ndim == 5 and clean.shape[2] == 28
                      and tuple(clean[:, :, -4:].shape) == noise.shape, "latent shape")
                check(data["cond"].shape[2] == 28 and not data["cond"][:, :, 1:].count_nonzero(),
                      "only initial conditioning allowed")
                prefix = clean[:, :, :24].clone()
                prefix[:, :, 8:12].zero_()
                pairs[arm] = dict(clean=prefix, cond=data["cond"], vision=data["vision"])
                check(all(torch.isfinite(t).all() for t in pairs[arm].values()), "non-finite data")
            check(all(torch.equal(pairs["A"][k], pairs["B"][k]) for k in ("vision", "cond")),
                  "first frame differs")
            x, y = (pairs[arm]["clean"] for arm in "AB")
            changed = [i for i in SELECTED if not torch.equal(x[:,:,i], y[:,:,i])]
            check(any(i < 20 for i in changed) and any(i >= 20 for i in changed), "no contrast")
            for label in ARMS:
                compose(x, y, label)
            torch.save(dict(A=x, B=y, cond=pairs["A"]["cond"], vision=pairs["A"]["vision"]),
                       out/f"{key}.pt")
            evidence[key] = dict(positions=SELECTED, frame=92, noise=pin, embedding=pins,
                                 changed=changed, shape=list(x.shape), seed=seed)
            print(json.dumps({key: evidence[key]}), flush=True)
    store(out/"inputs.json", evidence)
    store(out/"digest.json", {p.name: sha(p) for p in out.iterdir()})
    receipt = sha(out/"digest.json")
    verify_pack(out, receipt)
    print("SEALED",receipt,flush=True)


if __name__ == "__main__":
    main()
