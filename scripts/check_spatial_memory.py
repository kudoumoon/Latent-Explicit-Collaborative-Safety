"""Verify versioned spatial implementations. No checkout or mutable default alias."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def verify(key, archived=False, stack=()):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", key) or key in stack:
        raise ValueError("invalid version graph")
    desc = json.loads((ROOT/"configs/spatial_memory"/(key+".json")).read_text())
    rev = desc["revision"]
    if (key != desc["version"] or not re.fullmatch("[a-f0-9]{40}", rev)
            or not desc["sha256"] or not desc["evidence"]):
        raise ValueError("unbound version")
    if "parent" in desc:
        verify(desc["parent"], archived, (*stack, key))
    for file, pin in desc["sha256"].items():
        if Path(file).is_absolute() or ".." in Path(file).parts:
            raise ValueError("absolute or external path")
        data = (subprocess.check_output(["git", "show", rev+":"+file], cwd=ROOT)
                if archived else (ROOT/file).read_bytes())
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError(f"drift in {key} {file}")
    for file in desc["evidence"]:
        if not (ROOT/file).is_file():
            raise ValueError(f"missing evidence {file}")
    return desc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    spec = verify(args.version, args.archived)
    print(spec["version"], spec["status"], spec["revision"])
