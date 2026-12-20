"""Read-only E4.49 replay. Cross-check the pre-decode proposals and original E4.30 rows."""
import json
from itertools import product

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, check, table
from experiments.E4_30_decode.score import PEAK
from experiments.E4_44_codec_null.common import CAPTURE, SCORES, pinned
from experiments.E4_47_switch_bound.run import compare, lines
from experiments.E4_49_sensor_challenge.prepare import DESIGN, HISTORY_PIN, PINS, ROOT, SPACE
from experiments.E4_49_sensor_challenge.score import INPUTS, RECEIPT
from experiments.E4_49_sensor_challenge.sensor import HEIGHT, WIDTH
from experiments.E4_49_sensor_challenge.stats import analyze

ARCHIVE = ROOT / "docs/goal"
SCORED = ARCHIVE / "E4_49/score"


def package(root, summary, fields, limit):
    record = json.loads((root / "record.json").read_bytes())
    check(record["stage"] == "E4_49_sensor_challenge" and record["exit"] == 0 and
          set(record["files"]) == {summary, *fields}, "unexpected run")
    data = {k: pinned(root/k, v) for k, v in record["files"].items()}
    info = json.loads(data.pop(summary))
    check(info["design"] == DESIGN and info["revision"] == record["commit"] and
          info["hashes"] == {k: record["files"][k] for k in fields} and
          0 < info["seconds"] < int(record["timeout"]) <= limit and
          0 < info["peak_kib"]*1024 < SPACE, "lineage or resource budget")
    return record, info, {k: lines(x) for k, x in data.items()}


def stripe_counts(stripes):
    check(len(stripes) == 17 and stripes == stripes[::-1] and
          stripes[0] == [0, 0, 0] and
          all(0 <= low <= width <= high < WIDTH//2 for width, low, high in stripes),
          "time, order or endpoint mismatch")
    return dict(total=HEIGHT*sum(v[0] for v in stripes),
                proposal=HEIGHT*sum(v[0] for v in stripes[PEAK]),
                band=HEIGHT*sum(high-low for _, low, high in stripes[PEAK]),
                band_proposed=HEIGHT*sum(size-low for size, low, _ in stripes[PEAK]))


def sensor_checks():
    pinned(INPUTS/"record.json", RECEIPT)
    for name, pin in PINS.items():
        pinned(ROOT/name, pin)
    rec, seal, tables = package(INPUTS, "seal.json", ["proposals.jsonl"], 300)
    check(seal["inputs"] == PINS and seal["ledger"] == HISTORY_PIN, "sensor source")
    rows = tables["proposals.jsonl"]
    by_key = {(r["seed"], r["world"], r["side"]): r for r in rows}
    check(len(by_key) == len(rows) == seal["proposals"] == 96 and
          set(by_key) == set(product(SEEDS, WORLDS, SIDES)), "proposal census")
    total = 0
    for (seed, world, side), row in by_key.items():
        surface = row["surface"]
        other = by_key[seed, world, SIDES[1-SIDES.index(side)]]
        check(other["surface"]["outer"] == surface["opposite"] and
              other["history"] == row["history"] and other["rgb8"] == row["rgb8"] and
              surface["sign"] == (-1 if side == "left" else 1), "counterpart")
        total += 12*stripe_counts(surface["stripes"])["total"]
    check(total == seal["colors"] == sum(r["bytes"] for r in rows), "sparse byte count")
    return rec, by_key


def main():
    source, proposals = sensor_checks()
    signed, stats, data = package(SCORED, "summary.json", ["segments.jsonl", "pairs.jsonl"], 900)
    check(stats["proposals"] == source["files"]["seal.json"] and stats["receipt"] == RECEIPT
          and source["end"] <= signed["start"] and stats["original"] == CAPTURE,
          "sealed proposal handoff")
    original = ARCHIVE/"E4_30"
    capture = json.loads(pinned(original/"capture/capture.json", CAPTURE))
    natural = lines(pinned(original/"capture/natural.jsonl", capture["natural"]))
    scores = lines(pinned(original/"score/scores.jsonl", SCORES))
    raw, measured = [table(rows, "natural", "seed world side n") for rows in (natural, scores)]
    for row in data["segments.jsonl"]:
        key = tuple(row["key"])
        proposal = proposals[key[:3]]
        sf = proposal["surface"]
        check(proposal["file_sha256"] == row["source"] and
              all(row[k] == sf[k] for k in ("outer", "opposite")) and
              all(row["mask"][k] == v for k, v in stripe_counts(sf["stripes"]).items()),
              "unmatched proposal")
        native = row["arms"]["native"]
        check(native["rgb"] == raw[key]["rgb"] and
              all(native[k] == v for k, v in measured[key].items()
                  if k not in ("seed", "world", "side", "n", "stage")), "original changed")
    recalculated, pairs = analyze(data["segments.jsonl"])
    compare(pairs, data["pairs.jsonl"])
    compare(recalculated, {k: stats[k] for k in recalculated})
    print(json.dumps(recalculated["full"]["decisions"], sort_keys=True))


if __name__ == "__main__":
    main()
