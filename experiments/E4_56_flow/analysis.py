"""Close independent reconstructions and freeze individual and paired observations."""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.scene import LENGTHS
from experiments.E4_55_evidence.inputs import LAYOUTS
from .attribute import GROUPS, GRADIENTS, load_gradients
from .manifest import NAMES, PANELS
from .rollup import (MAIN, CONTROLS, CROSS, SELF, TERMS, add_sources, cumulative_parts,
                     interaction_pairs, layer_terms, source_check, split)
from .paired import LAYOUT_IDS, P, bootstrap, verdict
from .queries import separate_queries


def write_csv(folder, name, rows):
    check(len(rows) > 0, "empty table "+name)
    with (folder/(name+".csv")).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            check(row.keys() == rows[0].keys() and
                  all(isinstance(v, str) or np.isfinite(v) for v in row.values()), "invalid row "+name)
            writer.writerow(row)


def run_path(jobs, name):
    root = Path((jobs/name/"run").read_text().strip()).resolve(strict=True)
    check(root.parent.name == "E4_56_flow" and (root/"exit").read_text().strip() == "0"
          and (jobs/name/"exit").read_text().strip() == "0"
          and (root/"branch").read_text().strip() == "research/e4-v2", "run receipt")
    return root


def load_panel(jobs, panel, args):
    name, pin, label, ref = args
    attr, src = run_path(jobs, name), run_path(jobs, label)
    check(sha(attr/"components.json") == pin and sha(src/"sources.json") == ref, "manifest pins")
    a, b = read(attr/"components.json"), read(src/"sources.json")
    check(a["panel"] == b["panel"] == panel and a["coverage"] == 1728
          and a["terms"] == NAMES and a["gradients"] == GRADIENTS
          and a["flow"] == b["source"] and b["chunk"] == 2
          and b["tags"] == list(TERMS)+["condition"] and
          set(b["files"]) == {f"{l}.npz" for l in LAYOUTS}, "component inputs")
    check(sha(attr/"contributions.npz") == a["data"] and sha(attr/"audit.json") == a["audit"]
          and max(a["closure"], a["quadrature"], a["exchange_closure"],
                  a["exchange_order"]) < 1e-7, "component closure")
    with np.load(attr/"contributions.npz", allow_pickle=False) as f:
        data = dict(f)
    check(len(set(data["rows"])) == 1728 and all(np.isfinite(k).all() for k in data.values()),
          "invalid contribution data")
    audit = read(attr/"audit.json")
    check(len({row["uid"] for row in audit}) == len(audit) == 216, "audit coverage")
    meta = dict(panel=panel, gradients=GRADIENTS, components=pin, sources=ref, flow=a["flow"],
                signed_closure=a["closure"], signed_quadrature=a["quadrature"],
                exchange_closure=a["exchange_closure"], exchange_order=a["exchange_order"])
    return data, audit, src, b, meta


def consequences(table, xy):
    x, y = (np.array([r[side] for r in table]) for side in ("left", "right"))
    t = np.array([r["segment"] for r in table])
    check(np.all(x % 3 == t) and np.all(y % 3 == t), "segment binding")
    out = {}
    for j, suffix in enumerate(("_b", "")):
        z, risk = xy["logit"][j], xy["risk"][j]
        u, v, r0, r1 = z[x], z[y], risk[x], risk[y]
        h0, h1 = expit(u), expit(v)
        s0, s1 = (np.where(t > 0, risk[np.maximum(idx-1, 0)], 0.) for idx in (x, y))
        prev, now = cumulative_parts(h0, h1, s0, s1, r0, r1)
        columns = dict(before_logit=u, after_logit=v, before_hazard=h0, after_hazard=h1,
                       before_risk=r0, after_risk=r1, delta_hazard=h1-h0, delta_risk=r1-r0,
                       delta_prefix=prev, delta_current=now,
                       delta_alert=(r1 >= .5).astype(int)-(r0 >= .5).astype(int))
        out.update({k+suffix: val for k, val in columns.items()})
    return out


def profiles(panel, layout, table, z, v, output):
    """One layout per row and edge. The principal contrast has four paired observations."""
    for t in range(3):
        sel = [i for i, row in enumerate(table) if (row["post"], row["move"]) == MAIN
               and row["bg"] in CONTROLS[MAIN] and row["segment"] == t]
        check(len(sel) == 4 and all(table[i]["at_risk"] for i in sel), "main panel coverage")
        key = dict(panel=panel, layout=layout, segment=t)
        f = layer_terms(z[sel]).mean(0).sum(2)
        initial = z[sel, 0].mean(0).sum(0)
        trail = initial+np.cumsum(f.sum(1), axis=0)
        for i, layer in enumerate(f):
            row = dict(**key, layer=i, input_b=initial[0], input_c=initial[1])
            for k, name in enumerate(("reg", "cam", "mlp", "round")):
                row[name+"_b"], row[name+"_c"] = layer[k]
            row["sum_b"], row["sum_c"] = trail[i]
            output["layers"].append(row)
        y = v[sel].mean(0)
        for j, branch in enumerate(GROUPS):
            flows = y[j].sum(0)
            for r in range(4):
                for s in range(4):
                    row = dict(**key, branch=branch, receiver=r, sender=s)
                    for m, name in enumerate(TERMS):
                        row[name+"_b"], row[name+"_c"] = flows[r, s, m]
                    output["links"].append(row)
            for h, moves in enumerate(y[j]):
                row = dict(**key, branch=branch, head=h)
                for k, mask in (("cross", CROSS), ("same", SELF)):
                    terms = moves[mask].sum((0, 2))
                    for i in range(3):
                        row[k+"_"+TERMS[i]] = terms[i]
                row["condition"] = moves[..., 6, :].sum()
                output["heads"].append(row)


def panel_tables(panel, jobs, args, rows, ids, xy, output):
    data, audit, root, src, meta = load_panel(jobs, panel, args)
    selected = data["rows"]
    check(np.array_equal(selected, [i for i, r in enumerate(rows) if r["panel"] == panel]),
          "contrast binding")
    table = [rows[i] for i in selected]
    position = {i: j for j, i in enumerate(selected)}
    z = data["score"]
    a = split(z)
    other = split(data["other"])
    a.update(consequences(table, xy))
    for k, suffix in (("total", ""), ("logit_b", "_b")):
        err = (a["after_logit"+suffix]-a["before_logit"+suffix])-a[k]
        check(abs(err).max() < 1e-7, "reader mismatch")
    close = []
    visited = set()
    for layout in LAYOUTS:
        file = root/f"{layout}.npz"
        check(sha(file) == src["files"][file.name], "source hash")
        with np.load(file, allow_pickle=False) as f:
            indices, v, err = f["keys"], f["values"], float(f["order_error"])
        pick = np.array([position[i] for i in indices])
        check(len(set(indices)) == len(indices) == 72 and all(rows[i]["layout"] == layout
              and i not in visited for i in indices) and err < 1e-7, "unpaired sources")
        visited.update(indices)
        close.append([*source_check(z[pick], v), err])
        extra = add_sources(v)
        for key, col in extra.items():
            if key not in a:
                a[key] = np.empty(len(table))
            a[key][pick] = col
        profiles(panel, layout, [rows[i] for i in indices], z[pick], v, output)
        del v
    check(visited == set(selected), "source coverage")
    for name, prefix in (("cross", ""), ("same", "same_")):
        for suffix in ("", "_b", "_c"):
            delta = a[name+suffix]-a[prefix+"preference"+suffix]-a[prefix+"value"+suffix]
            check(abs(delta).max() < 1e-7, "message mismatch")
    output["interactions"] += interaction_pairs(table, a, other, a["delta_risk"])
    output["switches"] += separate_queries(table, z, data["exchanged"])
    for i, edge in enumerate(table):
        record = dict(index=selected[i], **edge, end_m=LENGTHS[edge["segment"]],
                      uid_before=ids[edge["left"]//6], uid_after=ids[edge["right"]//6])
        output["pairs"].append(dict(**record, **{k: col[i] for k, col in a.items()}))
    check({r["uid"] for r in audit} == {ids[r[k]//6] for r in table for k in ("left", "right")},
          "uncounted capture")
    for row in audit:
        entry = dict(panel=panel, **{k: v for k, v in row.items() if not k.startswith("branch_")})
        for key in ("branch_b", "branch_c"):
            for name, val in zip(GROUPS, row[key], strict=True):
                entry[key+"_"+name] = val
        output["audit"].append(entry)
    for name, val in zip(("relative_error", "common_error", "condition_error", "order_error"),
                         np.max(close, axis=0), strict=True):
        meta[name] = float(val)
    print("reconciled", panel, meta, flush=True)
    return meta


def main(out, jobs, args):
    check(P == PANELS and LAYOUTS == LAYOUT_IDS and len(args) == 8, "input specification")
    rows, ids, xy, _ = load_gradients(run_path(jobs, "s56grad"))
    sizes = dict(audit=432, pairs=3456, interactions=288, layers=4896, links=9216, heads=9216,
                 switches=768)
    output = {key: [] for key in sizes}
    check(len(NAMES) == 181 and GROUPS == ["27.reg", "27.cam", "33.reg", "33.cam"], "index")
    meta = [panel_tables(p, jobs, args[4*j:4*j+4], rows, ids, xy, output)
            for j, p in enumerate(PANELS)]
    check(all(len(output[k]) == size for k, size in sizes.items()), "output table sizes")
    output["intervals"] = bootstrap(output["pairs"], output["interactions"], output["switches"])
    result = verdict(output["intervals"])
    print("primary", result, flush=True)
    dst = out/"data"
    dst.mkdir()
    for name, table in output.items():
        write_csv(dst, name, table)
    store(dst/"verdict.json", dict(audit=meta, results=result,
                                   counts={k: len(v) for k, v in output.items()}))
    pins = {file.name: sha(file) for file in sorted(dst.iterdir())}
    with (dst/"SHA256SUMS").open("x") as f:
        for name, pin in pins.items():
            print(pin, name, sep="  ", file=f)
    store(out/"result.json", dict(index=sha(dst/"SHA256SUMS"), pins=pins, inputs=args))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
