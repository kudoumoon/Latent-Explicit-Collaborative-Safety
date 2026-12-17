"""Read-only accounting on archived E2.08 rows. Cross terms are algebraic, not runs."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

SOURCE = Path("outputs/E2_08_screen/run_20261215_200410_766536")
PINS = {"config.json": "757f3fa687fc0239a95fec3071db428c7d7a2297d6089a4d956f7bd9676c66ad",
        "results.csv": "ceed07b72bd85bf39056d9ea519485db0df0d19f06622b4c364ef5da8c39b7e8",
        "events.csv": "8be5993c7938fac9d880034858480a2ce30c9b834ef67ec1f026894b4aaad08e"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def index(rows, fields):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[f] for f in fields)
        group = groups[row["panel"], row["arm"]]
        require(key not in group, ("duplicate", key))
        group[key] = row
    return groups


def classify(gap):
    if gap < -.001:
        return "PENETRATION"
    return "CONTACT" if gap <= .001 else "FREE"


def decision(surface, free):
    require(surface["physical"] in ("PENETRATION", "CONTACT", "FREE", ""), "physical")
    if not surface["physical"]:
        require(surface is free and not surface["gap"], "missing witness in cross term")
    require(surface["required"] == free["required"] and int(free["required"]) > 0, "body")
    require(int(free["index_hits"]) == 0, "index")
    if surface["physical"] == "PENETRATION":
        return "REJECT"
    return "UNKNOWN" if int(free["missing"]) else "PASS"


def write(path, rows):
    with path.open("x") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main(dest):
    for name, pin in PINS.items():
        require(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == pin, name)
    keys = ["seed", "scene", "stratum", "condition", "tick"]
    with (SOURCE/"events.csv").open() as f:
        events = index(csv.DictReader(f), keys)
    with (SOURCE/"results.csv").open() as f:
        rows = index(csv.DictReader(f), keys+["cid"])
    cfg = json.loads((SOURCE/"config.json").read_text())
    details, summary, updates = [], [], []
    for panel in ("arms", "tight"):
        arms = ["base", "priority"]
        if panel == "arms":
            arms += ["write_wide", "write_hint", "retain_hint", "front", "narrow"]
        require(dict(cfg[panel]["base"], rank="movement") == cfg[panel]["priority"], "rank")
        ref = rows[panel, "base"]
        original = events[panel, "base"]
        require(len(ref) == 952 and len(original) == 972, "coverage")
        for arm in arms:
            group = rows[panel, arm]
            trace = events[panel, arm]
            require(group.keys() == ref.keys() and trace.keys() == original.keys(), arm)
            for key, r in group.items():
                require(r["ref"] == ref[key]["ref"] and key[:-1] in trace, key)
                if r["gap"]:
                    require(classify(float(r["gap"])) == r["physical"], key)
                else:
                    require(not r["physical"] and int(trace[key[:-1]]["surface"]) == 0, key)
                require(decision(r, r) == r["decision"], key)
            updates.append(dict(panel=panel, arm=arm,
                different_counts=sum(any(v[col] != original[k][col] for col in ("surface","free"))
                                     for k,v in trace.items()),
                input_bytes=sum(int(r["input_bytes"]) for r in trace.values()),
                peak_payload=max(int(r["payload"]) for r in trace.values()),
                surface_cap_frames=sum(int(r["cap_surface"])>0 for r in trace.values()),
                free_cap_frames=sum(int(r["cap_free"])>0 for r in trace.values())))
        pairs = [(a,a) for a in arms]+[("priority","base"), ("base","priority")]
        for sa, fa in pairs:
            counters = defaultdict(Counter)
            for key, base in ref.items():
                s, f = rows[panel, sa][key], rows[panel, fa][key]
                d = decision(s,f)
                truth = classify(float(base["ref"]))
                old, new = base["decision"] == "PASS", d == "PASS"
                danger, touch = truth == "PENETRATION", truth == "CONTACT"
                details.append(dict(zip(keys+["cid"],key),panel=panel,surface=sa,free=fa,
                                    kind="archived" if sa==fa else "derived",reference=truth,
                                    physical=s["physical"],gap=s["gap"],missing=f["missing"],
                                    decision=d,baseline=base["decision"]))
                for scope in ("all",key[2],key[0]+"_"+key[2]):
                    c=counters[scope]
                    c.update(dict(n=1,danger=danger,miss=danger and new,safe=not danger,
                        stop=not danger and not new,reject_safe=not danger and d=="REJECT",
                        unknown_safe=not danger and d=="UNKNOWN",unknown=d=="UNKNOWN",
                        contact=touch,pass_contact=touch and new,identified=touch and s["physical"]=="CONTACT",
                        no_witness=not s["physical"],unwitnessed_pass=not s["physical"] and new,
                        passed=new,changed=d!=base["decision"],rescued=danger and old and not new,
                        added_miss=danger and new and not old,reopened=not danger and new and not old,
                        added_stop=not danger and old and not new,
                        changed_physics=s["physical"]!=base["physical"],
                        changed_missing=f["missing"]!=base["missing"]))
            for scope,c in counters.items():
                summary.append(dict(panel=panel,surface=sa,free=fa,scope=scope,**c))
    write(dest/"paired.csv", details)
    write(dest/"counts.csv", summary)
    write(dest/"updates.csv", updates)
    print(len(details), "rows including derived combinations")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
