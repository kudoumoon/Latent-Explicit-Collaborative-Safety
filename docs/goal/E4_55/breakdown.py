"""Descriptive first-penetration counts from archived predictions, with no new fit or threshold."""
import csv
from pathlib import Path
import sys

from recount import BASE, METHODS, PANELS, index, layout_keys, read, require, verify


def breakdown():
    pairs = index(read("pairs"), "panel", "method", "layout", "path")
    rates = index(read("rates"), "panel", "method", "end_m")
    result = []
    for panel in PANELS:
        for name in METHODS:
            labels = ("qq", "qr", "qX", "rq", "Xq", "rr", "rX", "Xr", "XX")
            errors = {k: 0 for k in labels}
            transitions = dict(no_to_yes=0, yes_to_no=0)
            for i in layout_keys(panel):
                for q in "UV":
                    r = pairs[panel, name, i, q]
                    old = pairs[panel, BASE, i, q]
                    for k in labels:
                        risk = float(r[k])
                        call = (1-risk < .8) if name == "prediction" else (risk >= .5)
                        errors[k] += int(call != (k[0] == "q"))
                    transitions["no_to_yes"] += int(r["nine"] == "1" and old["nine"] == "0")
                    transitions["yes_to_no"] += int(r["nine"] == "0" and old["nine"] == "1")
            miss = errors["qq"] + errors["qr"] + errors["qX"]
            early = errors["rq"] + errors["Xq"]
            outside = sum(errors[k] for k in labels[-4:])
            row = rates[panel, name, "0.6"]
            require(int(row["false_safe"]) == miss and int(row["false_block"]) == early+outside,
                    "inconsistent nine-state thresholds")
            result.append(dict(panel=panel, method=name, missed_near_of_144=miss,
                               early_on_far_of_96=early, alarm_on_clear_of_192=outside,
                               **transitions, **errors))
    return result


if __name__ == "__main__":
    verify()
    records = breakdown()
    with Path(sys.argv[1]).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
