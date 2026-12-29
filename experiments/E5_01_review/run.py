"""Offline C5 replay. Choices consume old observations and logged proposals only."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C5_value import panel
from experiments.E4_67C4_safety.physical import replay, queries
from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C25_response.rays import compare
from wms.study.dispatch import Measurement, gate, review
from .archive import check, read_archive, unlock
from .tree import compute

QUERIES = ("risk", "source", "union", "always", "frozen", "post")


def candidates(center, old, pose, axis, prefix):
    """Rank only the incumbent frame-4 measurements."""
    row, col = divmod(center, 26)
    check(0 < row < 14 and 0 < col < 25, "border")
    ids = [center+26*y+x for y in (-1, 0, 1) for x in (-1, 0, 1)]
    old_hits = [read_tile(old, u, pose, axis)["count"][prefix] for u in ids]
    order = sorted(range(9), key=lambda j: (-old_hits[j], (j//3-1)**2+(j%3-1)**2, j))
    return tuple(ids[k] for k in order), old_hits


def evaluate(base, center, ranked, proposals, fetch, lookup, names):
    """No label, measured high-resolution reply or historical number is a policy feature."""
    outcomes = {}
    def add(arm, address, budget=1, then=None):
        outcomes[arm] = review(base, address, fetch, budget=budget, after_miss=then)
    add("v3", None, 0)
    add("center", center)
    add("old_count", ranked[0])
    alternative = next(k for k in ranked if k != center)
    add("center_old", center, 2, lambda _: alternative)
    for model in names:
        if base == "REJECT":
            for policy in QUERIES:
                add(f"{policy}/{model}", None)
            continue
        p = proposals[model]
        check(p.address in ranked, "address outside the shared slate")
        for label, r, q in [("risk", True, False), ("source", False, True),
                            ("union", True, True)]:
            address = p.address if gate(p, risk=r, support=q) else None
            add(f"{label}/{model}", address)
        add("always/"+model, p.address)
        add("frozen/"+model, center, 2, lambda _: p.address if p.address != center else None)
        add("post/"+model, center, 2, lambda obs: lookup(model, obs))
    return outcomes


class Meter:
    """Memoized physical kernels. Every policy still pays per read, including shared pixels."""
    def __init__(self, old, pose, axis, prefix, addresses, fresh):
        self.old, self.pose, self.axis = old, pose, axis
        self.prefix, self.slate, self.fresh = prefix, addresses, fresh
        self.paid = {}
        self.charges = 0

    def buy(self, site):
        check(site in self.slate, "unavailable review address")
        self.charges += 1
        return self._kernel(site)

    def _kernel(self, site):
        if site not in self.paid:
            depth = self.fresh()
            hit = read_tile(depth, site, self.pose, self.axis)["count"][self.prefix]
            replies = [compare(self.old, depth, site, self.pose, self.axis, length)
                       for length in panel.LENGTHS[:self.prefix+1]]
            check(hit == replies[-1]["fresh"], "inconsistent registered rays")
            mask = sum(int(reply["state"] == "LOCAL_REFUTATION") << j
                       for j, reply in enumerate(replies))
            self.paid[site] = Measurement(site, int(hit), replies[-1]["state"] == "LOCAL_REFUTATION",
                                          mask)
        return self.paid[site]

    def audit_paid(self, site, expected):
        check(site in self.slate, "nonlocal original purchase")
        got = self._kernel(site)
        check((got.hits, int(got.refuted)) == expected[:2], f"original receipt mismatch at {site}")
        check(expected[2] is None or expected[2] == got.prefix_mask, "wrong prefix feedback")


def record_line(key, arm, final, calls):
    cells = []
    for receipt in calls:
        cells.extend((receipt.address, receipt.hits, int(receipt.refuted)))
    return [key, arm, final, len(calls), *cells, *([""] * (6-len(cells)))]


def work(args):
    group, names, proposals, after, actual, labels = args
    old = panel.setup(group)
    depth4 = panel.scene._render(old, 4, 832, 480)[1]
    centers = panel.targets(depth4, old.poses[4], old.axes)
    check(np.array_equal(old.poses[4], old.poses[8]), "unregistered camera")
    menus = {(s, j): candidates(c, depth4, old.poses[4], old.axes[s], j)
             for s, c in enumerate(centers) for j in range(3)}
    table, receipts, traces = [], [], []
    for idx, event in enumerate(panel.EVENTS):
        h = group*7 + idx
        post = panel.changed(old, event)
        low = np.stack([panel.scene._render(old if t < 7 else post, t, 80, 60)[1]
                        for t in range(13)])
        snapshot, _ = replay(low, old.poses @ np.diag([1., -1., -1., 1.]))
        base = queries(snapshot, old.axes)
        rendered = []
        def depth8():
            # Simulation of an addressable store. Price a slice, not the full render.
            if not rendered:
                rendered.append(panel.scene._render(post, 8, 832, 480)[1])
            return rendered[0]
        for side, axis in enumerate(old.axes):
            for j, length in enumerate(panel.LENGTHS):
                key = h*6 + side*3 + j
                decision = base[side][j]["decision"]
                check(decision in ("PASS", "REJECT"), "unexpected V3 state")
                center = centers[side]
                ranked, old_hits = menus[side, j]
                meter = Meter(depth4, old.poses[8], axis, j, ranked, depth8)
                def lookup(model, paid):
                    return unlock(after[key][model], paid)
                outcomes = evaluate(decision, center, ranked, proposals.get(key, {}),
                                    meter.buy, lookup, names)
                check(meter.charges == sum(len(paid) for _, paid in outcomes.values()), "billing")
                # Only the scorer and receipt auditor now access the labels and historical bills.
                truth = panel.scene.truth(post, side, length)
                check((truth, decision) == labels[key], f"reconstruction mismatch at {key}")
                table.append([key, group, h, side, j, truth, decision, center, *old_hits])
                for arm, (final, paid) in outcomes.items():
                    check(truth == "PENETRATION" or not any(x.hits for x in paid),
                          "false physical claim")
                    traces.append(record_line(key, arm, final, paid))
                trial = set(meter.paid)
                for site, value in actual[key].items():
                    meter.audit_paid(site, value)
                for site, receipt in sorted(meter.paid.items()):
                    receipts.append([key, site, receipt.hits, int(receipt.refuted),
                                     receipt.prefix_mask, int(site in trial), int(site in actual[key])])
    return table, receipts, traces


def assemble(config):
    raw, priors, after, actual, counts = read_archive(config)
    names = tuple(m+str(seed) for m in config["models"] for seed in config["seeds"])
    bills = defaultdict(dict)
    for (key, site), value in actual.items():
        bills[key][site] = value
    def chunk(d, g):
        return {k: v for k, v in d.items() if k//42 == g}
    jobs = [(g, names, chunk(priors, g), chunk(after, g),
             {k: bills[k] for k in range(g*42, g*42+42)}, chunk(raw, g)) for g in range(24)]
    return jobs, counts


def summarize(rows, traces):
    panel_by = {r[0]: r for r in rows}
    groups, cells = defaultdict(Counter), defaultdict(dict)
    for k, arm, final, cost, *rest in traces:
        label, v3 = panel_by[k][5:7]
        r = groups[arm]
        r["rows"] += 1
        r["blocks"] += cost
        r["corrected"] += int(label == "PENETRATION" and v3 == "PASS" and final == "REJECT")
        r[label + "/" + final] += 1
        cells[k][arm] = (final, cost, *rest)
    paired = defaultdict(Counter)
    for k, data in cells.items():
        if data["center"][0] != "PASS":
            continue
        for arm, post in data.items():
            if not arm.startswith("post/"):
                continue
            name = arm.split("/")[1]
            fixed, geo = data["frozen/"+name], data["center_old"]
            r = paired[name]
            r["center_miss"] += 1
            r["all_post_repair"] += int(post[0] == "REJECT")
            r["all_fixed_repair"] += int(fixed[0] == "REJECT")
            r["unpaired"] += int(fixed[1] != 2)
            if fixed[1] == 2:
                r["paired"] += 1
                for tag, run in (("post", post), ("fixed", fixed), ("old", geo)):
                    r[tag] += int(run[0] == "REJECT")
                r["changed"] += int(fixed[5] != post[5])
                r["gain"] += int(fixed[0] == "PASS" and post[0] == "REJECT")
                r["loss"] += int(fixed[0] == "REJECT" and post[0] == "PASS")
    return dict(arms=groups, second=paired)


def dump(folder, name, data):
    with (folder/name).open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def run(folder):
    cfg = json.loads((folder/"plan.json").read_bytes())
    dump(folder, "tree.json", compute())
    jobs, bills = assemble(cfg)
    rows, receipts, traces = [], [], []
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for g, (panel_rows, purchases, decisions) in enumerate(pool.map(work, jobs)):
            print("verified layout", g, len(panel_rows), len(purchases), len(decisions), flush=True)
            rows.extend(panel_rows)
            receipts.extend(purchases)
            traces.extend(decisions)
    for file, header, records in (
        ("panel.csv", "request group history side prefix truth V3 center " +
         " ".join(f"old{i}" for i in range(9)), rows),
        ("purchases.csv", "request site hits refuted mask counterfactual historical", receipts)):
        with (folder/file).open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(records)
    with (folder/"traces.csv.gz").open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as z:
            with io.TextIOWrapper(z, encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow("request arm final blocks first n1 ref1 second n2 ref2".split())
                writer.writerows(traces)
    summary = summarize(rows, traces)
    summary["original_purchases"] = bills
    summary["unique_original"] = sum(r[-1] for r in receipts)
    check(summary["unique_original"] == 1202 and len(rows) == 1008, "replay incomplete")
    dump(folder, "summary.json", summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
