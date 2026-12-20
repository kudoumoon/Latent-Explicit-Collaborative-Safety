"""Replay E4.50 public provenance, optionally checking every private array."""
import argparse
import json
from pathlib import Path

from experiments.E4_29_increment.run import check
from experiments.E4_30_decode.score import load_video
from experiments.E4_50_write_order.integrity import binding, exact_endpoint
from experiments.E4_50_write_order.protocol import DOC, LIMIT, pinned
from scripts import write_jobs as jobs
from scripts.check_goal_archive import audit_private
from scripts.series_check import lines

ROOT = DOC/"E4_50"
OUTPUTS = DOC.parents[1]/"outputs"


def capture(path, family, i, private):
    from experiments.E4_50_write_order.formal import SECONDS
    pilot = family.endswith("_probe")
    rec = json.loads((path/"record.json").read_bytes())
    meta = rec["files"]
    for name, pin in meta.items():
        check(Path(name).name == name, "unexpected path")
        pinned(path/name, pin)
    raw = OUTPUTS/rec["stage"]/rec["run"]
    seal = json.loads((path/"seal.json").read_bytes())
    events = lines(path/"events.jsonl")
    job = rec["child_exit"]
    module = jobs.WRITE if family.startswith("write") else jobs.DISPLAY
    command = [module, "probe" if pilot else "formal", str(i)]
    check(rec["exit"] == job["code"] == 0 and rec["stage"] == jobs.STAGE[family] and
          rec["launch"]["args"] == command and
          0 < job["seconds"] <= int(rec["timeout"]) == (900 if pilot else SECONDS[family]) and
          0 < seal["allocated"] <= seal["reserved"] <= rec["capped"]["cap"] ==
          rec["launch"]["allocator_bytes"] and job["peak"] > 0 and
          events[-1] == dict(stage="end", **seal), "worker or scheduler record")
    validator = jobs.generation if module == jobs.WRITE else jobs.display
    arrays = validator(path, i, seal, events, pilot)
    folder = raw/"data" if private else None
    if private:
        audit_private(raw, rec, meta)
        proof = json.loads((raw/"verified.json").read_bytes())
        check(proof["manifest"] == meta["seal.json"] and proof["files"] == len(arrays)
              and {p.name for p in folder.glob("*.npy")} == set(arrays) and
              proof["bytes"] == sum(p.stat().st_size for p in folder.iterdir()), "private seal")
        for name, pin in arrays.items():
            pinned(folder/name, pin)
    cost = dict(run=rec["run"], seconds=job["seconds"], wait=rec["launch"]["wait"],
                card=rec["launch"]["card"], allocated=seal["allocated"],
                reserved=seal["reserved"], peak=job["peak"],
                pressure=job["pressure_samples"], monitor_gaps=job["monitor_gaps"])
    return [rec["run"], meta["seal.json"]], folder, cost


def replay(pilot=True, through_display=True, private=False, root=ROOT):
    directory = root/("pilot" if pilot else "formal")
    suffix = "_probe" if pilot else ""
    sources, inputs, cost, videos = {}, [], [], []
    for i in range(1 if pilot else 6):
        folder = directory/"write"/str(i)
        pair, data, accounting = capture(folder, "write"+suffix, i, private)
        cost.append(accounting)
        inputs.append(pair)
        for row in lines(folder/"generations.jsonl"):
            k = jobs.key(row)
            check(k not in sources, "duplicate prediction")
            sources[k] = data, row
            if private and row["alias"] is None:
                exact_endpoint(data, row)
    if through_display:
        for i in range(1 if pilot else 4):
            folder = directory/"display"/str(i)
            pair, data, accounting = capture(folder, "display"+suffix, i, private)
            videos.append(pair)
            cost.append(accounting)
            first = json.loads((folder/"natural.json").read_bytes())
            binding(first, inputs, sources, data)
            if private:
                for row in lines(folder/"videos.jsonl")[len(first["rows"]):]:
                    load_video(data, row)
    check(sum(r["seconds"] for r in cost) <= (1800 if pilot else 24000), "project budget")
    if private:
        roots = [OUTPUTS/s for s in jobs.STAGE.values()]
        check(sum(p.stat().st_size for d in roots for p in d.rglob("*") if p.is_file())
              <= LIMIT, "project disk usage")
    return dict(pilot=pilot, private=private, writes=inputs, videos=videos, runs=cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--writes-only", action="store_true")
    parser.add_argument("--server", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(not args.formal, not args.writes_only, args.server), indent=2))
