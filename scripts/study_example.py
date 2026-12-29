"""Regenerate a small example from signed T4 inputs. Never invokes the model or renderer."""
import argparse
import csv
from dataclasses import asdict
import gzip
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from experiments.E5_01_review.archive import read_archive
from wms.study.evaluation import require
from wms.study.replay import load_example, replay
from wms.study.reporting import digest, strict_json, write_json

PUBLIC = ROOT/"docs/cpu_study/results/T4"
HISTORY = 34


def build():
    protocol = strict_json((ROOT/"experiments/E5_01_review/protocol.json").read_bytes())
    truth, prior, after, archived, _ = read_archive(protocol)
    pins = strict_json((PUBLIC/"runs.json").read_bytes())
    hashes = {f: digest(PUBLIC/f) for f in ("panel.csv", "traces.csv.gz", "purchases.csv")}
    require(len(pins) == 2 and all(r["receipt"]["files"][f] == d
            for r in pins for f, d in hashes.items()), "T4 artifact drift")
    models = sorted(name+str(s) for name in protocol["models"] for s in protocol["seeds"])
    cases, bills, labels = [], {}, {}
    with (PUBLIC/"panel.csv").open() as stream:
        for row in csv.DictReader(stream):
            if int(row["history"]) != HISTORY:
                continue
            key = row["request"]
            index = int(key)
            center = int(row["center"])
            require(truth[index] == (row["truth"], row["V3"]), "example mismatch")
            labels[key] = row["truth"]
            bills[key] = {}
            order = sorted(range(9), key=lambda i: (-int(row["old"+str(i)]),
                                                      (i//3-1)**2+(i%3-1)**2, i))
            old = [center+26*(n//3-1)+n%3-1 for n in order]
            models_at = {}
            for m in models:
                proposal = None
                if index in prior:
                    proposal = dict(proposal=asdict(prior[index][m]),
                                    conditional=list(after[index][m]) if index in after else None)
                models_at[m] = proposal
            cases.append(dict(request=key, center=center, old=old, side=int(row["side"]),
                              distance_mm=400+200*int(row["prefix"]), readers=models_at, base=row["V3"]))
    overlap = {key: [] for key in bills}
    with (PUBLIC/"purchases.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["request"] in bills and int(row["counterfactual"]):
                key, address = row["request"], int(row["site"])
                obs = dict(address=address, hits=int(row["hits"]),
                           refuted=bool(int(row["refuted"])), prefix_mask=int(row["mask"]))
                bills[key][str(address)] = obs
                paid = archived.get((int(key), address))
                require((paid is not None) == bool(int(row["historical"])), "receipt mismatch")
                if paid is not None:
                    require(paid[:2] == (obs["hits"], obs["refuted"]) and
                            (paid[2] is None or paid[2] == obs["prefix_mask"]),
                            "historical reply mismatch")
                    overlap[key].append(address)
    require(len(cases) == len(bills) == len(labels) == 6, "incomplete history")
    return dict(scope="Public development replay. Logical depth blocks only.",
                source=hashes, original_proposals=protocol["archive_sha256"], history=HISTORY,
                models=models, cases=cases, truth=labels, bills=bills, archive_overlap=overlap)


def parity(sample):
    predicted = {}
    for m in sample["models"]:
        for row in replay(sample, m)["rows"]:
            for arm, result in row["policies"].items():
                key = (row["request"], arm)
                require(predicted.setdefault(key, result) == result, "unshared baseline")
    n = len(predicted)
    with gzip.open(PUBLIC/"traces.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            if row["request"] not in sample["truth"]:
                continue
            ref = predicted.pop((row["request"], row["arm"]))
            require(row["final"] == ref["final"] and int(row["blocks"]) == ref["blocks"],
                    "decision or charge mismatch")
            for i, place in enumerate(("first", "second")):
                if i >= len(ref["reads"]):
                    require(not any(row[k] for k in (place, f"n{i+1}", f"ref{i+1}")), "extra read")
                    continue
                r = ref["reads"][i]
                require((int(row[place]), int(row[f"n{i+1}"]), int(row[f"ref{i+1}"])) ==
                        (r["address"], r["hits"], int(r["refuted"])), "mismatched purchase")
    require(not predicted and n == 456, "incomplete strategy grid")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    sample = build()
    n = parity(sample)
    if args.export is None:
        require(sample == load_example(), "public export has changed")
    else:
        write_json(args.export, sample)
    print(f"History {HISTORY}, {n} archived decisions, costs and address sequences matched.")


if __name__ == "__main__":
    main()
