"""Verify compact publication copies and optional private raw receipts for T3/T4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/cpu_study/results"
IDS = {"T3": "E2_16_validity", "T4": "E5_01_review"}


def need(value, note):
    if not value:
        raise ValueError(note)


def read(root, name):
    return json.loads((root / name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect_pair(key, a, b):
    source = ROOT / "experiments" / IDS[key]
    spec = read(source, "protocol.json")
    report = []
    for folder, purpose in ((a, "development"), (b, "reproduction")):
        receipt = read(folder, "receipt.json")
        start = read(folder, "start.json")
        need(start["stage"] == IDS[key] and folder.name == start["run"]
             and start["purpose"] == purpose and not start["dirty"], "run identity")
        need(receipt["exit"] == 0 and receipt["end"] >= start["start"], "incomplete run")
        need(read(folder, "plan.json") == spec, "changed research protocol")
        files = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*")
                 if p.is_file() and p != folder / "receipt.json"}
        need(receipt["files"] == files, "raw receipt integrity")
        report.append({"start": start, "receipt": receipt, "receipt_sha256": digest(folder / "receipt.json")})
    need(report[0]["start"]["head"] == report[1]["start"]["head"], "mismatched commits")
    for name in [*spec["artifacts"], "packages.json", "inputs.json", "plan.json"]:
        need(digest(a / name) == digest(b / name), f"nonidentical {name}")
    return report


def publish(key, folders):
    a, b = map(Path, folders)
    pair = inspect_pair(key, a, b)
    folder = OUT / key
    folder.mkdir(exist_ok=False, parents=True)
    for name in [*read(a, "plan.json")["artifacts"], "inputs.json"]:
        shutil.copyfile(a / name, folder / name)
    with (folder / "runs.json").open("x") as f:
        json.dump(pair, f, sort_keys=True, indent=2)
        f.write("\n")


def verify(key):
    here = OUT / key
    source = ROOT / "experiments" / IDS[key]
    pair = read(here, "runs.json")
    expected = ["development", "reproduction"]
    need([r["start"]["purpose"] for r in pair] == expected, "wrong run roles")
    need(len({r["start"]["head"] for r in pair}) == 1 and
         len({r["start"]["run"] for r in pair}) == 2, "code version or run duplication")
    for entry in pair:
        record = entry["receipt"]
        start = entry["start"]
        need(record["exit"] == 0 and record["end"] >= start["start"] and not start["dirty"]
             and start["backend"] == "CPU" and start["stage"] == IDS[key], "unverified run")
        for value, filename in [(start, "start.json"), (record, "receipt.json")]:
            actual = sha256((json.dumps(value, sort_keys=True, indent=2) + "\n").encode()).hexdigest()
            pin = record["files"][filename] if filename == "start.json" else entry["receipt_sha256"]
            need(actual == pin, f"altered metadata {filename}")
        for name in [*read(source, "protocol.json")["artifacts"], "inputs.json"]:
            need(record["files"][name] == digest(here / name), f"artifact changed {name}")
        need(read(source, "protocol.json")["id"].split("-")[0].replace(".", "_") == IDS[key][:5],
             "wrong experiment")
        raw = ROOT / "outputs" / IDS[key] / start["run"]
        if raw.exists():
            need(entry["receipt_sha256"] == digest(raw / "receipt.json"), "local receipt mismatch")
            for name, sha in record["files"].items():
                need(sha == digest(raw / name), f"local artifact changed {name}")
    changed = [name for name, sha in read(here, "inputs.json").items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != sha]
    if changed:
        # Referencing historical source is allowed only when that version is available.
        pins = read(here, "inputs.json")
        for name in changed:
            raw = subprocess.check_output(["git", "show", f"{pair[0]['start']['head']}:{name}"], cwd=ROOT)
            need(sha256(raw).hexdigest() == pins[name], f"unavailable source {name}")
        print(f"{key} verified {len(changed)} superseded inputs at original commit.")
    subprocess.run([sys.executable, "-I", "-B", "-S", str(source / "check.py"), str(here)], check=True)
    print(f"{key} matched both receipts and independent recount.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=IDS)
    parser.add_argument("--archive", metavar=("DEV", "REP"), nargs=2)
    args = parser.parse_args()
    if args.archive:
        publish(args.stage, args.archive)
    verify(args.stage)
