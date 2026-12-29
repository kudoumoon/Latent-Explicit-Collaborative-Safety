"""Verify frozen stage bundles in a checkout. No simulation or remote access."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import io
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = "cd185c6c70aa8dbcbd448e7ab6b8bf16c91e7dec"
INDEX = ROOT / "docs/cpu_study/bundles.tsv"
E19 = {"continuous": "01", "cross": "02", "corner": "03", "pairs": "04"}


def stage(name):
    if name == "E1_static_physics_world":
        return "E1.01"
    if name == "E2_spatial_memory":
        return "E2.00"
    if name.startswith("E1_9_"):
        return "E2." + E19[name[5:]]
    if name == "E4_63_reverse":
        return "E4.63R"
    if name == "E4_66_admission":
        return "E4.66A"
    if name == "E4_67_SafeMoveBench":
        return "E4.67-data"
    if name == "E4_68E_data":
        return "E4.68E-data"
    m = re.fullmatch(r"(E[124])_(\d+)([A-Z]*\d*[A-Z]*)(?:_.*)?", name)
    if not m:
        raise ValueError(name)
    sid = f"{m[1]}.{int(m[2]):02d}{m[3]}"
    return "E2.11-12" if sid == "E2.11" else sid


def group_paths(names):
    bundles = defaultdict(list)
    for name in names:
        parts = Path(name).parts
        if name.startswith("E4 v1/"):
            parts = parts[1:]
        if len(parts) >= 3 and parts[0] in ("experiments", "outputs") and re.match(r"E[124]_", parts[1]):
            sid = stage(parts[1])
        elif name.startswith("docs/goal/E4_"):
            sid = stage(parts[2])
        else:
            continue
        bundles[sid].append(name)
    return bundles


def bundle(sid, names):
    priority = ("README.md", "report.md", "decision.md", "preflight.md", "design.md")
    ordered = sorted(names)
    digest = sha256()
    for name in ordered:
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or indirect source {name}")
        digest.update(name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    docs = [n for n in ordered if Path(n).suffix == ".md"]
    main = min(docs or ordered, key=lambda n: (
        not n.startswith("docs/goal/"), "/outputs/" not in n and not n.startswith("outputs/"),
        n.count("/"), priority.index(Path(n).name) if Path(n).name in priority else 100,
        n))
    if sid.startswith("E4.") and sid[3:5].isdigit() and int(sid[3:5]) <= 26:
        main = "E4 v1/README.md"
    if sid.startswith("E1."):
        main = "docs/EVIDENCE.md"
    if sid.startswith("E2."):
        main = "docs/experiments.md"
    if sid == "E4.67-data":
        main = "docs/goal/SAFEMOVEBENCH/README.md"
    if not (ROOT / main).is_file():
        raise ValueError(main)
    return (sid, len(ordered), len(docs), sum(n.endswith(".py") for n in ordered),
            sum(n.endswith((".json", ".csv", ".tsv", ".jsonl")) for n in ordered),
            main, digest.hexdigest())


def render(paths):
    groups = group_paths(paths)
    required = {"E1.01", "E2.11-12"} | {f"E1.0{i}" for i in range(5, 9)}
    required |= {f"E2.{i:02d}" for i in range(16) if i not in (11, 12)}
    required |= {f"E4.{i:02d}" for i in range(1, 66)}
    required |= {f"E4.68{i}" for i in "ABCDEFG"}
    required |= {f"E4.67C{i}" for i in range(1, 27) if i not in (7, 8)}
    required |= {f"E4.67C{n}{i}" for n, tags in ((7, "ABCDEF"), (8, "ABCDEFGH")) for i in tags}
    if required - groups.keys():
        raise ValueError(f"missing stages {sorted(required - groups.keys())}")
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(("stage", "files", "markdown", "python", "tables_and_json", "entry", "sha256"))
    for key in sorted(groups, key=lambda n: tuple(int(i) if i.isdecimal() else i for i in re.split(r"([0-9]+)", n))):
        writer.writerow(bundle(key, groups[key]))
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true", help="print the original stage index to stdout")
    args = parser.parse_args()
    if args.snapshot:
        raw = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", BASE], cwd=ROOT)
        names = raw.decode().strip("\0").split("\0")
        # A new run cannot silently bless changed files in the original tree.
        if subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=DMRT",
                           BASE, "--", "E4 v1", "experiments", "outputs", "docs/goal"], cwd=ROOT).returncode:
            raise SystemExit("snapshot requires clean historical bundles")
        print(render(names), end="")
        return
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    names = [n for n in raw.decode().strip("\0").split("\0")
             if not n.startswith(("experiments/E2_16_", "outputs/E2_16_"))]
    current = render(names)
    if current != INDEX.read_text():
        raise SystemExit("stage bundle mismatch (missing, added or changed historical file)")
    rows = list(csv.DictReader(io.StringIO(current), delimiter="\t"))
    print(f"Verified {len(rows)} bundles ({sum(int(r['files']) for r in rows)} tracked files)")


if __name__ == "__main__":
    main()
