"""Layout-paired risk, conditional retrieval, and crossover comparisons."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_61_exchange.summarize import hits, read, interval, gain

CORE = ("AV", "Shift", "Wrong", "Window")


def comparisons(rows, block):
    same = np.arange(len(rows)).reshape(-1, 2, 3).transpose(0, 2, 1).reshape(-1, 2)
    by_route = {}
    for i, row in enumerate(rows):
        key = tuple(row[k] for k in ("panel", "layout", "path", "end_m"))
        by_route.setdefault(key, []).append(i)
    pairs = []
    for group in by_route.values():
        assert len(group) == 9
        for i, j in itertools.combinations(group, 2):
            if sum(a != b for a, b in zip(rows[i]["state"], rows[j]["state"])) == 1:
                pairs.append((i, j))
    result = []
    for ix in (same, np.array(pairs)):
        a, b = ix[block[ix].sum(1) == 1].T
        result.append((np.where(block[a], a, b), np.where(block[a], b, a)))
    return result


def summarize(folder):
    rows = read(folder/"cases.csv")
    cross = read(folder/"cross.csv")
    assert len(rows) == 2592 and len(cross) == 5184
    block, first = (np.array([r[k] == "1" for r in rows]) for k in ("block", "onset"))
    assert block.sum() == 768 and first.sum() == 480
    layout = np.array([int(r["layout"]) for r in rows])
    length = np.array([float(r["end_m"]) for r in rows])
    pairs = comparisons(rows, block)
    pred = {k: np.array([float(r[k]) for r in rows]) for k in list(rows[0])[
        list(rows[0]).index("Prior"):list(rows[0]).index("AV_tile")]}
    scores, risk, locate, paired = {}, {}, {}, {}
    for k, p in pred.items():
        assert (p >= 0).all() and (p <= 1).all()
        ranks = [(p[a] > p[b]).astype(float) + .5*(p[a] == p[b]) for a, b in pairs]
        scores[k] = ranks
        alert = p >= .5
        se = (p-block)**2
        risk[k] = dict(brier=float(se.mean()), miss=int((~alert & block).sum()),
                       first_miss=int((~alert & first).sum()), false_alarm=int((alert & ~block).sum()),
                       rank=[float(z.mean()) for z in ranks],
                       ties=[int((z == .5).sum()) for z in ranks],
                       strata={})
        for d in (.4, .6, .8):
            for b in (0, 1):
                mask = (length == d) & (block == b)
                if mask.any():
                    risk[k]["strata"][f"{d}_{b}"] = [int(mask.sum()), float(se[mask].mean()),
                                                       int(alert[mask].sum())]
    for k in pred:
        paired[k] = dict(rank=[interval(a-b, layout[i]) for a, b, (i, _) in
                               zip(scores["AV"], scores[k], pairs, strict=True)],
                         brier=interval((pred[k]-block)**2-(pred["AV"]-block)**2, layout),
                         mean_abs_delta=float(np.abs(pred[k]-pred["AV"]).mean()))
    for field in rows[0]:
        if not field.endswith("_gap"):
            continue
        k = field[:-4]
        ok = hits(rows, field)
        p = pred["Risk" if k == "Locate" else k]
        locate[k] = dict(first=int(ok[first].sum()), all=int(ok[block].sum()),
                         free=int(ok[~block].sum()), recovered=int((ok & first & (p < .5)).sum()),
                         missed=int((first & (p < .5)).sum()))
    exchange = {}
    for banned in (False, True):
        part = [r for r in cross if (int(r["banned"]) != -1) == banned]
        assert [int(r["case"]) for r in part] == list(range(len(rows)))
        hit = {k[:-4]: hits(part, k) for k in part[0] if k.endswith("_gap")}
        exchange[str(banned)] = {k: dict(first=int(z[first].sum()), all=int(z[block].sum()),
                                         free=int(z[~block].sum()), reads=sum(int(r[k]) >= 0 for r in part),
                                         av_indexed_vs=gain(hit["AV_indexed"][first], z[first], layout[first]))
                                 for k, z in hit.items()}
    return dict(n_pair=[len(x) for x, _ in pairs], risk=risk, paired=paired,
                locator=locate, exchange=exchange)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
