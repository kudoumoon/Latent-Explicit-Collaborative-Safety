"""Bind approved history-only artifacts. Only the analysis process opens labels."""
import csv
from pathlib import Path

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha
from experiments.E4_53_segment.audit import read, accepted
from experiments.E4_54_phase.reader import features
from experiments.E4_55_evidence.inputs import archive

SEAL = "c3e67dd6fdce40d0708ec87b7f3f8e321ce063555ae604ceea0e920dd5456cac"
PILOT = "0030304077ad4a1c8ded9ee5"
PILOT_H = "277a6100560285add71278214bd72259d82d953fe6daf06973a6aefcfb80ca24"
PILOT_Z = "72b4bdae2fe14546b54724620b7c1a27b1b76df8359c389bd808afdfd96dbd8d"
DIMS = (24576, 27)
TAPS = (27, 33)
STREAMS = ("reg", "cam", "mlp", "round")
SUB = tuple([f"d{i}" for i in range(4)]+[f"m{i}" for i in range(4)]+["cond", "bias", "gap"])
NAMES = (["start"] + [f"{i}.{s}" for i in range(34) for s in STREAMS] +
         [f"{i}.{b}.{k}" for i in TAPS for b in STREAMS[:2] for k in SUB])
PANELS = ("warp", "uniform")


def previous(base, tag):
    table = Path("docs/goal/E4_55/runs.csv")
    check(sha(table) == SEAL, "E4.55 ledger differs")
    with table.open(newline="") as f:
        row, = [r for r in csv.DictReader(f) if r["tag"] == tag]
    root = Path((base/tag/"run").read_text().strip()).resolve(strict=True)
    check(root.name == row["run"] and (root/"exit").read_text().strip() == row["exit"] == "0"
          and (root/"commit").read_text().strip() == row["commit"]
          and sha(root/row["evidence"]) == row["sha256"], "archive mismatch " + tag)
    return root, row["sha256"]


def decoder(older):
    root, pin = archive(older, "s54pmain")
    report, _ = features(root, pin, "main")
    target = root/"train.decoder.npz"
    check(sha(target) == report["fits"]["train"]["sha"] ==
          "5ae29ea1806c3ca25bf47b09c5438e549bd5c3597ed773dbfc3d59c20705c012", "decoder drift")
    with np.load(target, allow_pickle=False) as f:
        return f["b33"]


def histories(jobs, panel):
    check(panel in PANELS, "unexpected template")
    root, _ = previous(jobs, "s55inputs")
    pack = root/panel/"pack"
    pin = read(root/"seal.json")["panels"][panel]["inputs"]
    source, native = previous(jobs, "s55b"+panel)
    index, captured = accepted(pack, pin, source)
    proj, ppin = previous(jobs, "s55p"+panel)
    meta, _ = features(proj, ppin, "fresh")
    check(meta["inputs"] == pin and meta["capture"] == native and
          set(meta["files"]) == set(index["entries"]) and
          (panel != "warp" or min(meta["files"]) == PILOT), "mismatched inputs")
    return pack, pin, source, index, captured, proj, meta
