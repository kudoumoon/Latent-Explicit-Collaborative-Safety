"""E4.50 source identities and discrete treatment assignments. No outcome labels."""
from itertools import product
import json
import os
from pathlib import Path

from experiments.E4_29_increment.run import KEYS, LEDGERS, SEEDS, SIDES, WORLDS, check, digest, table
from experiments.E4_44_codec_null.common import pinned

BASE = Path(__file__).resolve().parents[2]
DOC = BASE/"docs/goal"
STAGE = "E4_50_write_order"
DESIGN = "ebbc8d5c74ed252275126a693a1a244993c294dda89fd86955ae78e590e90cb4"
FEATURES = "9729a3e1d15d4685ffc479ae40b45b3c574bc449662eb3d44197af7ee0cfba99"
WEIGHTS = "9ba83cbb113f4c6a0a05c5a53555309f70524e2948508765e9bfa0ae326a44e7"
NATURAL = "6deedd4e0e7484c13018785fdf947b1b2c8b1770ca30b843fba23020cf78086f"
HY = {
    "models/transformers/modules/attention.py":
        "b62bc0685b3d421b2f2837a7d443ffba3ca79056dcd62588913983a56df51cfe",
    "models/transformers/modules/posemb_layers.py":
        "08d2319d679de4e897a2fcd94446d6138c2471fc1bf2e992f5384bb5ea1bcd56",
    "models/transformers/worldplay_1_5_transformer.py":
        "93d77acfd7e308949a1bf1a9e0fe59aa5b5c6ec0caab62c87b094d7d065721c8",
    "pipelines/worldplay_video_pipeline.py":
        "18e3237b261557e785c42fdfc01b66d2c3b5e420ad34c45dc846f89732cf6586",
    "utils/retrieval_context.py":
        "3ae6ee6c7bc0f07ef0bcef37e50745b6f5dff1a5d61cf2669b0064562f686914",
    "models/autoencoders/hunyuanvideo_15_vae_w_cache.py":
        "c1d89e5ca17e568837bbfcb299de3470c8a3a94542e74961d2110a1c6dd47c3a",
}
ARMS = ("joint", "directed", "separate", "history")
OUTPUTS = ("replay", "symmetric_replay", "symmetric_joint")
PILOT = (41501, "O", "left", 0)
TIMES = (1000., 937.5, 1000.*5/6, 625.)
CELLS = 4*30*52
LIMIT = 65*2**30


def keys(seeds=SEEDS):
    return [(s, w, "left" if s % 2 else "right", n)
            for s, w, n in product(seeds, WORLDS, (0, 1))]


def parse_prefix(path, pin, natural_only=False):
    """Verify the complete ledger identity but stop parsing at its first END."""
    rows = []
    for line in pinned(path, pin).splitlines():
        if natural_only:
            if line.startswith(b'{"stage": "end",'):
                return rows
            if not (line.startswith(b'{"stage": "query",') and b'"arm": "final",' in line):
                continue
        item = json.loads(line)
        stage = item.get("stage")
        if stage == "end":
            return rows
        check(stage not in ("target", "targets_end"), "target leaked before end")
        rows.append(item)
    raise ValueError("missing boundary")


def validate_trace(trace, start, saved):
    check(len(trace) == len(TIMES), "four steps required")
    prev = start
    for i, (step, t) in enumerate(zip(trace, TIMES, strict=True)):
        check(step["i"] == i and abs(step["t"]-t) < .0001 and step["before"] == prev and
              step["velocity_dtype"] == "torch.bfloat16" and
              all(len(bytes.fromhex(step[k])) == 32 for k in
                  ("input", "before", "velocity", "integrated", "after")), "Euler step")
        prev = step["after"]
    check(prev == saved["native"] and saved["dtype"] == "torch.bfloat16", "terminal signature")


def sources():
    pinned(Path(__file__).with_name("design.md"), DESIGN)
    a, b = (parse_prefix(BASE/"E4 v1/outputs"/path/"events.jsonl", pin, i == 1)
            for i, (path, pin) in enumerate(LEDGERS))
    enc = table(a, "encode", "seed world")
    writes = table(a, "write", "seed world")
    queries = table(a, "query", "seed world side n")
    finals = table((r for r in b if r.get("arm") == "final"), "query", "seed world side n")
    check(set(enc) == set(writes) == set(product(SEEDS, WORLDS)) and
          set(queries) == set(finals) == set(KEYS), "ledger coverage")
    for key, row in queries.items():
        s, w, side, n = key
        past = writes[s, w]
        f = finals[key]
        check(row["kv"] == past["kv"] and row["text"] == past["text"] and
              past["z"] == enc[s, w]["z"] and past["code"] == [0, 18, 0, 9] and
              row["noise_seed"] == s+100000*n and row["input"] == f["trace"][0]["input"]
              and row["hashes"]["output"] == f["trace"][0]["velocity"] and
              row["code"] == ([36, 36, 27, 27] if side == "left" else [27, 27, 36, 36]),
              "trajectory identity")
        validate_trace(f["trace"], row["noise"], f["saved"]["final"])
    return enc, writes, queries, finals


def assets():
    root = Path(os.environ["A"])/"generators/hy_worldplay/HY-WorldPlay/hyvideo"
    for name, sha in HY.items():
        pinned(root/name, sha)
    folder = Path(os.environ["FEATURES"])
    check(folder.parent.name == "run_20261220_112958_311718" and
          (folder.parent/"exit").read_text().strip() == "0", "historical feature run")
    pinned(folder/"joined.jsonl", FEATURES)
    return sources()


def admit(family):
    """Require the pinned series and parent supervisor."""
    parent = Path(os.environ["E4_OUT"]).parent
    step = json.loads((parent/"step.json").read_bytes())
    plan = json.loads((parent/"capacity.json").read_bytes())
    check(int(os.environ["LECS_PARENT"]) == os.getppid() and
          os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
          family == step["family"] == plan["family"] and
          int(os.environ["LECS_LIMIT_BYTES"]) == plan["allocator"] and
          step["revision"] == os.environ["REV"], "supervisor provenance")
    if family.endswith("_probe"):
        check(step["part"] == 0 and int((parent/"timeout").read_text()) == 900,
              "engineering budget")
    else:
        from .formal import SECONDS
        check(int((parent/"timeout").read_text()) == SECONDS[family], "formal budget")


def configurations(index, pilot, video=False):
    if pilot:
        check(index == 0, "one engineering input")
        return [PILOT]
    n = 3 if video else 2
    check(0 <= index < 12//n, "part")
    return keys(SEEDS[n*index:n*(index+1)])


def selection(index, pilot):
    panel = configurations(index, pilot, video=True)
    generated = [(*key, arm) for key in panel for arm in (("joint",) if pilot else ARMS)]
    calibration = [(*key[:3], None, "roundtrip") for key in panel if key[-1] == 0]
    return generated, calibration


def stem(key):
    return "_".join(map(str, key))
