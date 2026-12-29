"""Only the fixed 12 layouts are statistical units. No model selection here."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_29_increment.run import KEYS, SEEDS, SIDES, bits, check, digest
from experiments.E4_30_decode.score import credit
from experiments.E4_38_reread.routes import cases
from experiments.E4_47_switch_bound.run import compare
from .sensor import ARMS, COLORS


def contrast(values, draws):
    check(len(values) == 12 and np.isfinite(values).all(), "expected twelve finite layouts")
    v = np.asarray(values, dtype=float)
    low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
    leave = [(v.sum()-x)/11 for x in v]
    return dict(mean=float(v.mean()), ci95=[float(low), float(high)], layouts=v.tolist(),
                leave=list(map(float, leave)), worst=SEEDS[int(v.argmin())])


def check_row(row):
    seed, world, side, n = key = tuple(row["key"])
    size = row["mask"]
    check(key in KEYS and size["intersection"]+size["spill"] == size["proposal"]
          and size["intersection"]+size["missed"] == size["target"] and
          0 <= size["band_truth"] <= size["band"] and
          0 <= size["band_proposed"] <= size["band"], "mask count")
    bit = bits(world, side)
    check(set(row["arms"]) == set(ARMS), "five arms")
    native = row["arms"]["native"]
    for arm, m in row["arms"].items():
        check(all(0 <= m[f] <= 1 for f in ("mse", "mse_on", "mse_off", "local_mse",
              "protected_mse", "accuracy", "future_mse")) and m["bit"] == bit and
              m["p"] == m["mse_off"]-m["mse_on"] and
              m["local_mse"] == m["mse_on" if bit else "mse_off"] and
              m["pixels"] == size["target"] and m["first"] == native["first"] and
              m["last"] == native["last"] and m["accuracy"] == credit(m["p"]*(2*bit-1)) and
              m["error"] == 1-m["accuracy"], "score")
        total = 16*832*480*3
        check(3*size["target"] == m["local_channels"] == total-m["protected_channels"]
              and abs((m["local_channels"]*m["local_mse"]+
                       m["protected_channels"]*m["protected_mse"])/total
                      -m["future_mse"]) < 1e-12, "score partition")
        detail = m["alteration"]
        check(detail["alias"] == (m["rgb"] == native["rgb"]) == (detail["changed"] == 0)
              and 0 <= detail["changed"] <= size["total"]
              and (detail["rms"] is None) == (not size["total"])
              and (m["seam_mse"] is None) == (m["seams"] == 0), "alteration accounting")
        for field, count in (("unmodified", "missed"), ("uncertain", "band"), ("spill", "spill")):
            x = detail[field]
            check(x["pixels"] == size[count] == x["better"]+x["worse"]+x["same"]
                  and (field != "unmodified" or x["same"] == x["pixels"]), "damage count")
        if not size["total"]:
            check(m == native, "identity failure")


def compare_arms(rows, a, b, draws):
    def avg(name, arm):
        return np.array([np.mean([r["arms"][arm][name] for r in group]) for group in rows])

    first, second = avg("local_mse", a), avg("local_mse", b)
    gain = contrast(first-second, draws)
    gain["fraction"] = float((first.mean()-second.mean())/first.mean()) if first.mean() > 0 else None
    gain["passes"] = (gain["fraction"] is not None and gain["fraction"] >= .01
                      and gain["ci95"][0] > 0 and min(gain["leave"]) > 0)
    return gain


def matched(data, arm):
    """Keep the opposite bit fixed in every wall-present vs wall-absent comparison."""
    groups = {}
    for row in data:
        seed, world, side, n = row["key"]
        bit = bits(world, side)
        other = bits(world, SIDES[1-SIDES.index(side)])
        entry = groups.setdefault((seed, side, n, other), {})
        check(bit not in entry, "duplicate within pair")
        entry[bit] = row["arms"][arm]["p"]
    check(all(set(d) == {0, 1} for d in groups.values()), "unbalanced opposite wall")
    return [dict(key=list(k), p0=d[0], p1=d[1], rank=credit(d[1]-d[0]))
            for k, d in groups.items()]


def confusion(data, predictor, error):
    table = np.zeros((2, 2), dtype=int)
    ties = 0
    for row in data:
        target = row["arms"]["native"]["error" if error else "bit"]
        if target == .5:
            ties += 1
        else:
            table[int(target), int(row[predictor])] += 1
    return dict(matrix=table.tolist(), right=int(table.trace()), ties=ties, total=len(data))


def subset(data, count, draws, primary):
    check(len(data) == count, "subset count")
    layout = [[r for r in data if r["key"][0] == s] for s in SEEDS]
    check(all(len(group) == count//12 for group in layout), "layout weight")
    prediction = {p: {k: confusion(data, p, k == "native_error")
                      for k in ("wall", "native_error")} for p in ("outer", "opposite")}
    masks = {k: sum(r["mask"][k] for r in data) for k in data[0]["mask"]}
    stats, pairs, saturation = {}, {}, {}
    original = [r["arms"]["native"] for r in data]
    old = [m["accuracy"] for m in original]
    for a in ARMS:
        group = [r["arms"][a] for r in data]
        hits = [m["accuracy"] for m in group]
        pairs[a] = matched(data, a)
        fields = {}
        for k in ("local_mse", "protected_mse", "future_mse", "mse", "temporal_mse",
                  "accuracy", "first", "last"):
            fields[k] = contrast([np.mean([r["arms"][a][k] for r in g]) for g in layout], draws)
        fields["rank"] = contrast([np.mean([p["rank"] for p in pairs[a] if p["key"][0] == s])
                                    for s in SEEDS], draws)
        edges = [[r["arms"][a]["seam_mse"] for r in g
                  if r["arms"][a]["seams"]] for g in layout]
        fields["seam_mse"] = (contrast([np.mean(v) for v in edges], draws)
                              if all(edges) else None)
        fields["error"] = [float(sum(m["error"] for m in group if m["bit"] == b))
                           for b in (0, 1)]
        check(all(sum(m["bit"] == b for m in group) == count//2 for b in (0, 1)),
              "unbalanced truth")
        flags = [m["seams"] > 0 for m in group]
        alter = [m["alteration"] for m in group]
        fields.update(correct=float(sum(hits)), strict_repairs=sum(x == 0 and y == 1
                      for x, y in zip(old, hits, strict=True)), strict_damage=sum(x == 1 and y == 0
                      for x, y in zip(old, hits, strict=True)), ties=hits.count(.5),
                      net_credit=float(sum(hits)-sum(old)), seams_defined=sum(flags),
                      seam_frames=sum(m["seams"] for m in group),
                      aliases=sum(r["alias"] for r in alter), changed=sum(r["changed"] for r in alter),
                      harm={key: {metric: sum(r[key][metric] for r in alter)
                            for metric in ("worse", "better", "same", "pixels", "sse_change")}
                            for key in ("spill", "uncertain", "unmodified")})
        stats[a] = fields
    gain = {a: compare_arms(layout, "native", a, draws) for a in COLORS}
    texture = {a: compare_arms(layout, a, "project", draws) for a in COLORS if a != "project"}
    base = stats["native"]
    for a in COLORS:
        result = stats[a]
        saturation[a] = bool(result["strict_repairs"] == old.count(0)
                             and result["strict_damage"] == 0 and result["ties"] == 0
                             and all(x <= y for x, y in zip(result["error"], base["error"], strict=True))
                             and result["protected_mse"]["mean"] <= 1.01*base["protected_mse"]["mean"]
                             and gain[a]["passes"])
    decisions = dict(saturation=saturation, texture=all(r["passes"] for r in texture.values()),
                     exact_sensor=prediction["outer"]["wall"]["right"] == count)
    return (dict(count=count, paired=count//2, sensors=prediction, masks=masks, arms=stats,
                 native_minus_arm=gain, control_minus_project=texture,
                 decisions=decisions if primary else None), pairs)


def analyze(data):
    check(Counter(tuple(r["key"]) for r in data) == Counter(KEYS), "complete 192 census")
    for row in data:
        check_row(row)
    panel = set(cases())
    draws = np.random.default_rng(449).integers(12, size=(10000, 12))
    selected = [r for r in data if tuple(r["key"][:3]) in panel]
    other = [r for r in data if tuple(r["key"][:3]) not in panel]
    stats, pairs = subset(data, 192, draws, True)
    restricted, _ = subset(selected, 48, draws, False)
    rest, _ = subset(other, 144, draws, False)
    return dict(full=stats, preregistered=restricted, remainder=rest,
                seeds=SEEDS, draws=10000, random_state=449,
                generated_camera_progress="unresolved", physical_actions=0,
                additional_model_calls=0), [dict(arm=arm, **p) for arm in ARMS for p in pairs[arm]]


if __name__ == "__main__":
    path = Path(sys.argv[1])
    saved = json.loads((path/"summary.json").read_bytes())
    for name, pin in saved["hashes"].items():
        check(digest((path/name).read_bytes()) == pin, "export checksum")
    rows = list(map(json.loads, (path/"segments.jsonl").read_bytes().splitlines()))
    result, pairs = analyze(rows)
    compare(result, {k: saved[k] for k in result})
    compare(pairs, list(map(json.loads, (path/"pairs.jsonl").read_bytes().splitlines())))
    print(result["full"]["decisions"])
