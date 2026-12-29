"""Run the packaged public LECS example and re-score every archived C5 policy."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from wms.study.cli import certificate
from wms.study.evaluation import require
from wms.study.replay import format_example, load_example, replay
from wms.study.reporting import external, strict_json


def check(archive, dest, reader):
    pins = strict_json(archive.read("SHA256.json"))
    require(sorted(archive.namelist()) == sorted([*pins, "SHA256.json"]) and
            all(sha256(archive.read(name)).hexdigest() == pin for name, pin in pins.items()),
            "damaged study archive")
    case = replay(load_example(), reader)
    wall = strict_json(archive.read("data/wall_177.json"))
    proof = certificate(wall)["proof"]
    require(proof["decision"] == "PASS" and proof["covered"] == ((500, 1500),)
            and certificate(dict(wall, observations=[]))["proof"]["decision"] == "UNKNOWN",
            "wall certificate mismatch")
    dest.mkdir(exist_ok=False)
    for name in ("config.json", "assignments.jsonl", "outcomes.jsonl", "wall_177.json", "source.json"):
        (dest/name).write_bytes(archive.read("data/"+name))
    results = dest/"results"
    external(dest/"config.json", dest/"assignments.jsonl", dest/"outcomes.jsonl", results)
    for file in ("counts.csv", "paired.csv"):
        require((results/file).read_bytes() == archive.read("reference/"+file),
                "development score mismatch: "+file)
    report = strict_json((results/"report.json").read_bytes())
    print(format_example(case))
    print("\nWall 177   /   PASS under bounded motion, including legal contact. No evidence -> UNKNOWN.")
    print("\nC5   /   All", len(report), "policies match the published counts and paired differences.")
    print("Strategy                  Unsafe approvals   Free   Contact   Unknown   Blocks")
    for key in ("v3", "center", "old_count", *(k for k in sorted(report) if k.startswith("always/"))):
        c = report[key]["summary"]["counts"]
        print(f"{key:27} {c['PENETRATION/PASS']:3}/{c['PENETRATION']:<9} {c['FREE/PASS']:5}"
              f" {c['CONTACT/PASS']:8} {c['UNKNOWN']:9} {c['units']:8}")
    print("Fixed one-block policies and V3 shown. Seeds reuse the same movements.")
    print("The additional corrections over center occur in one layout family.")
    print("No independent HY advantage, timely stopping or recovery established.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=load_example()["models"], default="delta_old6801",
                        help="reader for the six examples only")
    parser.add_argument("--out", type=Path, help="new directory to keep inputs and all scored arms")
    args = parser.parse_args()
    with ZipFile(sys.argv[0]) as archive:
        if args.out is not None:
            if args.out.exists():
                parser.error("use a new directory to keep existing records intact")
            check(archive, args.out, args.model)
            print("Saved under", args.out)
        else:
            with TemporaryDirectory() as tmp:
                check(archive, Path(tmp)/"run", args.model)


if __name__ == "__main__":
    main()
