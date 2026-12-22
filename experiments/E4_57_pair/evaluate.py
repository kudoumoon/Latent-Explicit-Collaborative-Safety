"""Score all maps after both extractions have exited successfully."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment import scene
from experiments.E4_53_segment.audit import read
from experiments.E4_55_evidence.inputs import motion, LAYOUTS, PANELS
from experiments.E4_56_flow.gradients import labels, old_table
from experiments.E4_56_flow.manifest import previous
from .metrics import bootstrap, contrast, maps, ownership, rescore, cumulative

PREP = "fff51ef8e965a4e2161d47fb08a21fdeb230e4f6e4495e152b52145fdb421770"


def table(out, name, rows):
    path = out/(name+".csv")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def intervals(rows):
    results = {}
    for panel in PANELS:
        for step in (1, 2):
            group = [r for r in rows if r["panel"] == panel and r["segment"] == step]
            by_layout = {}
            for r in group:
                by_layout.setdefault((r["layout"], r["state"]), {})[r["method"]] = r["did"]
            check(len(by_layout) == 48 and len(group) == 48*9, "DID cardinality")
            for item in by_layout.values():
                y = item["original"]
                item.update(vs_xx=y-item["xx"], vs_pair=y-.5*(item["plus"]+item["minus"]),
                            vs_content=y-.5*(item["vplus"]+item["vminus"]),
                            vs_window=y-item["window"], vs_attention=y-item["attention"])
            summary = {}
            for key in next(iter(by_layout.values())):
                xs = [np.mean([v[key] for (k, _), v in by_layout.items() if k == i])
                      for i in LAYOUTS]
                summary[key] = bootstrap(np.asarray(xs))
            results[f"{panel}_{step}"] = summary
    return results


def endpoints(z, rows, uid, case, truth, scores, delta):
    start = z["ids"].index(uid)*6
    i = np.arange(start, start+6)
    logit = z["logits"][i]
    risk = z["risk"][i]
    shifted = logit+rescore(z, delta[:, :, :24576], i, 0)+rescore(z, delta[:, :, 24576:], i, 1)
    y = np.vstack((logit, shifted))
    prefix = (1.-np.cumprod(1.-expit(y.reshape(3, 2, 3)), axis=2)).reshape(3, 6)
    check(np.isfinite(y).all() and np.allclose(prefix[0], risk, atol=1e-10, rtol=0), "head drift")
    for k, path in enumerate("UV"):
        refs = [scores[case+(path, length)] for length in scene.LENGTHS]
        prior = {m: cumulative([float(row[m]) for row in refs]) for m in ("offset_c", "rgb", "vae")}
        for s, end in enumerate(scene.LENGTHS):
            j = 3*k+s
            old = scores[case+(path, end)]
            block = int(s >= truth[k]["target"])
            check(int(old["block"]) == block and abs(float(old["offset_c"])-expit(logit[j])) < 2.e-6
                  and abs(prior["offset_c"][s]-risk[j]) < 2.e-6
                  and (prior["offset_c"][s] >= .5) == (risk[j] >= .5),
                  "score binding")
            rows.append(dict(panel=case[0], layout=case[1], state=case[2], path=path, end_m=end,
                             block=block, eligible=int(s <= truth[k]["target"]),
                             logit=y[0, j], plus_logit=y[1, j], minus_logit=y[2, j],
                             original=prefix[0, j], plus=prefix[1, j], minus=prefix[2, j],
                             rgb=prior["rgb"][s], vae=prior["vae"][s]))


def locate(rows, case, truth, stencil, current, null):
    panel, layout, state = case
    target = int(state in ("XU", "XV"))
    segment = 1+target
    route = "UV".index(state[target])
    check(truth[route]["target"] == segment and truth[1-route]["target"] > segment,
          "invalid risk set")
    for method, source in dict(**current, xx=null).items():
        at, other, swapped, away, did = contrast(source, target, route, segment, stencil)
        rows.append(dict(panel=panel, layout=layout, state=state, segment=segment,
                         route="UV"[route], method=method, target=at, distractor=other,
                         other_target=swapped, other_distractor=away, did=did))


def counts(rows):
    stats = {}
    for panel in PANELS:
        group = [r for r in rows if r["panel"] == panel]
        y = np.array([r["block"] for r in group], dtype=bool)
        base = np.array([r["original"] >= .5 for r in group])
        for k in ("original", "plus", "minus", "rgb", "vae"):
            p = np.array([r[k] >= .5 for r in group])
            stats[panel+"_"+k] = dict(n=len(y), hazards=int(y.sum()), miss=int((~p & y).sum()),
                                       false_alarm=int((p & ~y).sum()),
                                       fixed=int(((base != y) & (p == y)).sum()),
                                       harmed=int(((base == y) & (p != y)).sum()))
    return stats


def main(out, prior, prep, roots):
    check(sha(prep/"ready.json") == PREP and (prep/"exit").read_text().strip() == "0"
          and sha(prep/"fields.npz") == read(prep/"ready.json")["sha"], "gradient archive")
    with np.load(prep/"fields.npz", allow_pickle=False) as data:
        z = {k: data[k] for k in data.files if k not in ("g0", "g1", "decoder")}
    z["ids"] = z["ids"].tolist()
    lookup = labels(prior)
    scores = old_table("scores.csv")
    base, _ = previous(prior, "s55inputs")
    rows, points, sources = [], [], {}
    maxerr = 0.
    for panel, root in zip(PANELS, roots, strict=True):
        check((root/"exit").read_text().strip() == "0", "unfinished")
        private = read(base/panel/"private.json")
        meta = read(root/"sources.json")
        files = meta["files"]
        check(meta["panel"] == panel and meta["pin"] == PREP and
              set(files) == {u for key, u in lookup.items() if key[0] == panel}, "map census")
        sources[panel] = sha(root/"sources.json")
        for layout in LAYOUTS:
            spec = scene.make_layout(layout)
            if panel == "warp":
                spec = motion(spec)
            for state in ("XX",)+tuple(s for s in scene.STATES if s != "XX"):
                case = panel, layout, state
                uid = lookup[case]
                path = root/(uid+".npz")
                check(sha(path) == files[uid], "map hash")
                with np.load(path, allow_pickle=False) as d:
                    current = maps(d)
                    maxerr = max(maxerr, float(d["error"].max()))
                    truth = scene.truth(spec, state)
                    check(truth == private[uid]["rows"], "physical reference changed")
                    endpoints(z, points, uid, case, truth, scores, d["delta"])
                if state == "XX":
                    null = current["original"]
                if state in ("UV", "VU", "XU", "XV"):
                    stencil = ownership(spec, state, private[uid])
                    locate(rows, case, truth, stencil, current, null)
            print(panel, layout, len(points), len(rows), flush=True)
    check(len(points) == 2592 and len(rows) == 1728 and maxerr < 1.e-7, "census or closure")
    stats = intervals(rows)
    gate = all(stats["warp_1"][k]["lo"] > 0 for k in
               ("original", "vs_xx", "vs_pair", "vs_content"))
    pins = dict(density=table(out, "density", rows), endpoints=table(out, "endpoints", points))
    store(out/"result.json", dict(intervals=stats, counts=counts(points), gate=gate,
                                   closure=maxerr, sources=sources, files=pins))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), list(map(Path, sys.argv[4:])))
