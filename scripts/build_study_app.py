"""Export the public C5 developer panel as an offline, standard-library Python app."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from scripts.study_score import CONFIG, RESULTS, replay, scores
from wms.study.evaluation import require
from wms.study.reporting import digest, strict_json


def dump(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def build(dest):
    receipts = RESULTS.parent/"T5"
    pins = strict_json((receipts/"inputs.json").read_bytes())
    config = CONFIG/"c5.json"
    require(pins["configuration"] == digest(config), "C5 configuration drift")
    require(set(pins["receipts"]) == {"panel.csv", "traces.csv.gz", "summary.json"} and
            all(digest(RESULTS/name) == pin for name, pin in pins["receipts"].items()),
            "input ledger changed")
    c5 = strict_json(config.read_bytes())
    caps = dict(c5["fixed_caps"])
    caps.update({f"{arm}/{head}{seed}": cap for arm, cap in c5["reader_caps"].items()
                 for head in c5["heads"] for seed in c5["seeds"]})
    require(len(caps) == 76, "incomplete public panel")
    cfg = dict(mode="development", task="single_original_request", caps=caps,
               **{k: c5[k] for k in ("unit", "baseline", "draws", "seed")})
    data = {
        "__main__.py": (ROOT/"scripts/study_app.py").read_bytes(),
        "data/config.json": dump(cfg),
        "data/assignments.jsonl": b"".join(dump(asdict(row)) for row in replay()),
        "data/outcomes.jsonl": b"".join(dump(asdict(row)) for row in scores()),
        "data/wall_177.json": (CONFIG/"wall_177.json").read_bytes(),
        "data/source.json": (receipts/"inputs.json").read_bytes(),
        "reference/counts.csv": (receipts/"counts.csv").read_bytes(),
        "reference/paired.csv": (receipts/"paired.csv").read_bytes(),
        "wms/__init__.py": (ROOT/"src/wms/__init__.py").read_bytes(),
    }
    for name in ("__init__.py", "cli.py", "dispatch.py", "episodes.py", "evaluation.py",
                 "example.json", "physical.py", "replay.py", "reporting.py"):
        data["wms/study/"+name] = (ROOT/"src/wms/study"/name).read_bytes()
    # Keep timestamps, file order and permissions independent of the local checkout.
    data["SHA256.json"] = dump({name: sha256(raw).hexdigest() for name, raw in data.items()})
    with ZipFile(dest, "x") as archive:
        for name, raw in sorted(data.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(digest(dest), dest.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new .pyz file")
    build(parser.parse_args().out)
