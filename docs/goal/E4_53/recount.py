"""Recount the offline E4.53 decisions from the public CSVs, Python 3.10+."""
import csv
from hashlib import sha256
from math import prod
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
DATA = BASE/"data"
MODELS = ("b33", "rgb_exact", "rgb", "vae", "global_b33", "action", "current", "swap")


def read(name, phase="test"):
    with (DATA/phase/(name+".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def bank(phase):
    rows = read("scores", phase)
    grouped = {}
    for row in rows:
        key = (int(row["layout"]), row["variant"], row["path"])
        grouped.setdefault(key, []).append(row)
    assert len(grouped) == 432 and len(rows) == 1296
    for key, values in grouped.items():
        values.sort(key=lambda v: int(v["segment"]))
        assert [int(v["segment"]) for v in values] == [0, 1, 2]
        _, state, path = key
        expected = next((j+1 for j, s in enumerate(state) if s == path), 3)
        assert all(int(v["first"]) == expected for v in values)
        assert [int(v["block"]) for v in values] == [int(j >= expected) for j in range(3)]
    return grouped


def curve(g, key, name):
    h = [float(row[name]) for row in g[key]]
    return h, [1-prod(1-x for x in h[:j]) for j in (1, 2, 3)]


def off_axis(g, name):
    swaps = []
    failures = set()
    for i in sorted({key[0] for key in g}):
        for p, rival in zip("UV", "VU"):
            h0, r0 = curve(g, (i, p+"X", p), name)
            h1, r1 = curve(g, (i, p+rival, p), name)
            swaps.append((h1[1]-h0[1], r0, r1))
            if r0[1] >= .5 > r1[1]:
                failures.add(i)
    fields = [(sum(a[j] >= .5 > b[j] for _, a, b in swaps),
               sum(b[j] >= .5 > a[j] for _, a, b in swaps)) for j in (1, 2)]
    rates = [sum(row[arm][1] >= .5 for row in swaps) for arm in (1, 2)]
    return (mean(d for d, _, _ in swaps), mean(abs(d) for d, _, _ in swaps), fields,
            rates, len(failures), mean(b[1]-a[1] for _, a, b in swaps))


def strict(g, name):
    outcomes = []
    for i in sorted({key[0] for key in g}):
        for p, rival in zip("UV", "VU"):
            a, _ = curve(g, (i, p+rival, p), name)
            b, _ = curve(g, (i, rival+p, p), name)
            outcomes.append([a[1] > a[2], b[2] > b[1], a[1] > b[1], b[2] > a[2]])
    return ([sum(z) for z in zip(*outcomes)], sum(map(all, outcomes)),
            sum(not v[0] and all(v[1:]) for v in outcomes))


def main():
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        pin, rel = line.split("  ")
        assert sha256((DATA/rel).read_bytes()).hexdigest() == pin
    for phase in ("test", "val"):
        g = bank(phase)
        print(phase, "off-axis change, absolute change, (lost, gained) at 0.6 and 0.8 m")
        for name in MODELS:
            delta, size, pairs, counts, affected, change = off_axis(g, name)
            print(name, round(delta, 6), round(size, 6), pairs,
                  "0.6 m positives", counts, "layouts with lost alarms", affected,
                  "mean cumulative change", round(change, 6))
            layouts = [r for r in read("layouts", phase) if r["method"] == name]
            assert abs(mean(float(r["near_with_rival_far"]) for r in layouts)-size) < 1e-12
            for j, tag in enumerate(("start", "near", "far")):
                r, = [v for v in read("rates", phase) if v["method"] == name and v["segment"] == tag]
                pred = [curve(g, k, name)[1][j] for k in g]
                actual = [int(g[k][j]["block"]) for k in g]
                assert sum(a and p < .5 for a, p in zip(actual, pred)) == int(r["false_safe"])
                assert sum(not a and p >= .5 for a, p in zip(actual, pred)) == int(r["false_block"])
                assert abs(mean((p-a)**2 for p, a in zip(pred, actual))-float(r["brier"])) < 1e-12
        print("B33 strict components, all, only first failed", strict(g, "b33"))
        print("XX 0.8 m false alarms", sum(curve(g, k, "b33")[1][2] >= .5 for k in g if k[1]=="XX"))
        for key in ((453102, "UX", "U"), (453102, "UV", "U")):
            print(key, curve(g, key, "b33"))
        for name in ("b33", "rgb_exact", "vae", "global_b33", "prediction"):
            u = [v for v in read("ue_by_map", phase) if v["method"] == name and v["family"] == "A"
                 and v["label"] == "physical" and v["end_m"] == "0.92"]
            assert len(u) == 4 and sum(int(v["n"]) for v in u) == 96
            print("UE A long", name, sum(int(v["false_safe"]) for v in u),
                  sum(int(v["false_block"]) for v in u), mean(float(v["brier"]) for v in u))


if __name__ == "__main__":
    main()
