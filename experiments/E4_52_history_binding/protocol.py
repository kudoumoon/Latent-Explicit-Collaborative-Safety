"""Frozen D01. One choice point per room, six replays, no policy rollouts."""
import hashlib
import json
from pathlib import Path

ROOMS = {"E4-01": ("V2Hall_6390", 2513166769), "E4-07": ("V2Hall_6391", 2849407600)}
OLD = [*range(8), *range(12, 20)]
RECENT = list(range(20, 24))
SELECTED = OLD + RECENT
ARMS = ("AA", "BA", "AB", "BB", "self", "restore")
MODES = ("prediction", "collision")
SELECTION = {
    "prediction": dict(rule="safe_first", temperature=.82, tau=.8, keep_margin=0.),
    "collision": dict(rule="safe_first", temperature=.743, tau=.8, keep_margin=.15),
}
# Positive risk = 1 - p. The first element has the original obstacle in the changed block.
PAIRS = {"full": ("AA", "BB"), "early_A": ("AA", "BA"), "early_B": ("AB", "BB"),
         "recent_A": ("AA", "AB"), "recent_B": ("BA", "BB")}
HEAD = "weights/heads/hy_worldplay"
NPW = "NoPeWorld-main"
PINS = {
    f"{HEAD}/prediction/head.pt": "20f4d22d8ffb323f705fbb6c4a4ecd8ccb3127fc0082afc6536aec91e1f9c8d2",
    f"{HEAD}/collision/head.pt": "f3308d2b23f1a321d978864c9510f9698d2d0ec719e31041d5e68ce7babd53e0",
    f"{NPW}/world_models/hy_worldplay.py": "f989252a720a6ec306fce786ab3a13735c6f5a768d81bc396599013a350ce906",
    f"{NPW}/world_models/base.py": "1f965866a3767e8bac138b2175697c33a30c890dfc5f6b4d54b0571884d1381b",
    f"{NPW}/configs/world_models/hy_worldplay.yaml": "8e27b6b768a6df8f8b25f7170d565c3f4383147d2163755cac816ebc3b6244a4",
    f"{NPW}/nopeworld/head/choose.py": "427bf11f7a45d15d81cf9b74685bad04982675c85531f7ce3c376c5a0ac298ad",
    f"{NPW}/nopeworld/head/model.py": "343eadebae917e7a819f168684b05961be8303f6030855e0da70d84e177f1334",
    f"{NPW}/nopeworld/head/labels.py": "6760c5d7d0759598c9b23d6c09e47c2ae8004bd8fb73b1df990616e817154f22",
    f"{NPW}/nopeworld/training/replay.py": "5f9bc7e7af48258d6c5406934078e2a6ee090cfd0540502b7b19dffbce74e1d3",
}
ARCHIVES = {"paired_dit.tar.gz": "39eeca21fa261b4aa943557e7faf4ef6904c0a01dfab7a0e6f15110a53f6edf5",
            "paired_dit_encodings.tar.gz": "568e99ea6a742c8d2d46defc070c51d47bf07c63db33938491cc117a332b9535",
            "paired_dit_inputs.tar.gz": "e5505a69b1c4bbea35d26a113de54480d8c8e586d090678e4585ed79db70cb60"}
ROW_SHA = {"A": "e686375f59ac0a1d6ed0617326db956dfa1f443e944d0c1b3acceffb1bcfa167",
           "B": "a117ad9b11ad602f04c16d4d429c2941acfa8dff313067a941275f293fa07631"}
LABEL_SHA = "f6b3c3e000d82c50a0a2df95cb564b52b7f7f2bb6818ac08d5461ed63df6a4ff"
TEXT = "44f010912d4f927fb4300f9089bf2bad7968780c1db22e51664cefd2741f6005.pt"
TEXT_SHA = "1f1fc5fa852fb8634cf0a87fd7217f54475d35b166117de6ec3b39c648ecaf35"
PACKAGE_SHA = "19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd"


def check(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def store(path, obj):
    with Path(path).open("x") as stream:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True), file=stream)


def check_assets(root):
    for name, expected in PINS.items():
        check(sha(root/name) == expected, f"asset drift {name}")


def verify_pack(pack, receipt):
    index = json.loads((pack/"digest.json").read_bytes())
    check(sha(pack/"digest.json") == receipt, "input receipt")
    check(set(index) == {p.name for p in pack.iterdir() if p.name != "digest.json"},
          "unexpected input or missing file")
    for name, pin in index.items():
        check((pack/name).is_file() and not (pack/name).is_symlink()
              and sha(pack/name) == pin, f"prepared file changed {name}")


def compose(x, y, arm):
    """Retain only original selected indices. The last four future slots stay empty."""
    import torch
    check(arm in ARMS, "unknown condition")
    check(x.shape == y.shape and x.shape[2] == 24 and x.dtype == y.dtype == torch.bfloat16,
          "expected a pair of time-cropped BF16 inputs")
    sources = {"A": x, "B": y}
    early, near = arm if arm in ARMS[:4] else "AA"
    out = x.new_zeros((*x.shape[:2], 28, *x.shape[3:]))
    if arm == "self":
        out[:, :, SELECTED] = x[:, :, SELECTED]
        # Go through the exact same assignment paths as the two actual swaps.
        out[:, :, OLD] = out[:, :, OLD].clone()
        out[:, :, RECENT] = out[:, :, RECENT].clone()
    else:
        out[:, :, OLD] = sources[early][:, :, OLD]
        out[:, :, RECENT] = sources[near][:, :, RECENT]
    check(torch.equal(out[:, :, OLD], sources[early][:, :, OLD])
          and torch.equal(out[:, :, RECENT], sources[near][:, :, RECENT])
          and not out[:, :, 24:].count_nonzero() and not out[:, :, 8:12].count_nonzero(),
          "unexpected history slice")
    return out
