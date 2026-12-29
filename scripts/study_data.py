"""Reconcile public counts, validate locally produced index rows, or plan independent units."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from wms.study.evaluation import require
from wms.study.intake import (Receipt, paired_planning, partition,
                              required_zero_event_trials, validate_roster)
from wms.study.reporting import digest, rows, strict_json, write_json


def coverage():
    fingerprints = {}

    def get(f):
        path = ROOT/"docs/goal"/(f+".json")
        fingerprints[path.relative_to(ROOT).as_posix()] = digest(path)
        return strict_json(path.read_bytes())

    source = get("SAFEMOVEBENCH/checks")
    support = get("SAFEMOVEBENCH/support")
    control = get("E4_67C20/co28a2")
    native = get("E4_67C20/co28b2")
    contrast = get("E4_67C20/co28e1")
    anchor = get("E4_68E/intake")
    profile = get("E4_68E_data/profile")
    selection = get("E4_68E_data/sets")
    opportunity = get("E4_68E_data/opportunities")
    fitted = get("E4_68F/results/f68score1")
    routes = ("main", "f1_control", "diverse", "counterfactual")
    catalog, dynamic, reversal = {}, {}, {}
    for split in ("train", "dev"):
        catalog[split] = {}
        for route in routes:
            ref = source["catalog"][split][route]
            decoded = source[route][split]["requests"]
            require(sum(ref["labels"].values()) == ref["actions"] and
                    0 < decoded <= ref["requests"], "labels or historical decode count")
            catalog[split][route] = dict(groups=ref["groups"], requests=ref["requests"],
                                         actions=ref["actions"], labels=ref["labels"],
                                         previously_decoded=decoded)
        f1 = control[split]["F1"]["counts"]
        require(f1["requests"] == catalog[split]["f1_control"]["requests"] == f1["groups"]*5,
                "F1 control branches")
        catalog[split]["f1_control"]["controlled"] = f1
        cf = support[split]
        require(cf["pairs"] == 3 * cf["groups"] == catalog[split]["counterfactual"]["requests"],
                "counterfactual triples")
        reversal[split] = dict(history_pairs=cf["pairs"], two_nonoriginal=cf["counts"]["opposite"],
                               mirror=cf["counts"]["opposite_mirrored"],
                               original=source["catalog"][split]["counterfactual"]
                               ["history_action_support"])
        by, diff = native[split], contrast[split]
        require(set(by) == {"F1", "F2", "F3", "F5", "F6"}, "reference or missing route")
        full = diff["all"]
        for key, v in by.items():
            c = v["counts"]
            require(c["requests"] == diff[key]["histories"] and
                    sum(v["labels"].values()) == c["requests"]*34 and
                    c["same_last"] == c["pairs"] == diff[key]["pairs"], "dynamic denominator")
            require(c["groups"] == source["catalog"][split]["diverse"]["family_groups"][key],
                    "dynamic catalog version")
        for k, v in (("histories", "requests"), ("groups", "groups"), ("pairs", "pairs")):
            require(sum(z["counts"][v] for z in by.values()) == full[k], "inconsistent coverage")
        for k in ("flip", "stable_equal", "reverse", "reverse_equal", "contact"):
            require(sum(diff[i][k]["n"] for i in by) == full[k]["n"], "nonadditive count")
        reference = catalog[split]["diverse"]["requests"] - full["histories"]
        contacts = sum(z["labels"].get("CONTACT", 0) for z in by.values())
        require(sum(diff[i]["contacts"] for i in by) == full["contacts"] <= contacts,
                "contact actions and histories conflated")
        dynamic[split] = dict(nonreference=full, actions=34*full["histories"],
                              contact_actions=contacts, contact_original=contacts-full["contacts"],
                              contact_alternatives=full["contacts"],
                              excluded_F4_requests=reference, other_actions=32*full["histories"])
    totals = {k: sum(v[k] for d in catalog.values() for v in d.values())
              for k in ("requests", "actions", "previously_decoded")}
    require(totals == {"requests": 2115, "actions": 34092, "previously_decoded": 417},
            "snapshot changed")
    require(all(v["pin"] == anchor["stamp"] for v in (profile, selection, opportunity)),
            "F3 delivery mismatch")
    f = anchor["f3lecs1"]["data"]
    counts = f["counts"]
    labels = counts["labels"]
    groups = profile["groups"]
    by_group, by_length = Counter(), Counter()
    for g in groups:
        by_group.update(g["labels"])
        require(sum(g["labels"].values()) == 3*34, "F3 group size")
    for row in profile["by_length"].values():
        by_length.update(row)
    require(len(groups) == len({g["group"] for g in groups}) == native["train"]["F3"]["counts"]["groups"]
            and by_group == by_length == labels == native["train"]["F3"]["labels"] and
            f["candidates"] == sum(labels.values()) == sum(counts["dispatch"].values()) and
            3*sum(counts["trios"].values()) == f["candidates"], "invalid F3 nesting")
    for label in labels:
        require(sum(n for k, n in counts["evidence"].items() if k.startswith(label+"_")) ==
                labels[label], "F3 evidence coverage")
    exposure = set()
    for value in fitted["methods"].values():
        loc = value["all"]["local"]
        exposure.add((loc["full"]["active"]["available49"], loc["full"]["active"]["n"],
                      loc["pre48"]["active"]["n"], loc["full"]["static"]["n"]))
    require(len(exposure) == 1, "inconsistent source support")
    active49, active5, active4, static5 = exposure.pop()
    require(counts["evidence"]["BLOCK_LOCATABLE_PROXY"] == active49 >= active5 >= active4,
            "F3 denominators")
    sets, opp = selection["total"], opportunity["total"]
    require(sets["triads"] == opp["triads"] == profile["counts"]["trio_flip"] and
            sets["action_pairs"] == opp["pairs"] == sets["disjoint"]+sets["overlap"] and
            sets["disjoint"] == opp["disjoint"] and
            sets["sites"] == profile["counts"]["aligned_points"], "inconsistent proxy coverage")
    bf = bc = 0
    for statuses, n in counts["trios"].items():
        states = statuses.split("_")
        bf += n * states.count("BLOCK") * states.count("FREE")
        bc += n * states.count("BLOCK") * states.count("CONTACT")
    base = native["train"]["F3"]["counts"]
    require(bf == base["original_flip"]+base["other_flip"] and
            bf+bc == profile["counts"]["binary_pairs"], "incompatible legality definitions")
    joint = dict(block_free_pairs=bf, block_contact_pairs=bc, stamp=anchor["stamp"], nested_in="train/diverse/F3", groups=len(groups),
                 histories=len(groups)*3, candidates=f["candidates"], labels=labels,
                 dispatch=counts["dispatch"], joint=dict(Counter(g["joint"] for g in groups)),
                 by_length=profile["by_length"], evidence=counts["evidence"],
                 active49=active49, active5=active5, active4=active4, static5=static5,
                 condition_counts=profile["counts"], sets=sets, contrasts=opp)
    return dict(inputs=fingerprints, scope="public development aggregates only",
                catalog=catalog, raw_protocol_totals=totals, cf_comparisons=reversal,
                strict_diverse=dynamic, f3_train=joint,
                planning_examples=dict(zero_events_one_sided_95={
                    str(p): required_zero_event_trials(p) for p in (.05, .02, .01, .005)},
                    paired_scene_mean_sd_point10_margin_point03=paired_planning(sd=.10, margin=.03)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="operation", required=True)
    audit = cmd.add_parser("audit")
    audit.add_argument("--out", type=Path)
    verify = cmd.add_parser("partition")
    verify.add_argument("receipts", type=Path)
    verify.add_argument("--roster", type=Path, required=True)
    verify.add_argument("--folds", type=int, default=0)
    verify.add_argument("--by-asset", action="store_true")
    verify.add_argument("--out", type=Path, required=True)
    plan = cmd.add_parser("plan")
    for field in ("sd", "margin", "upper"):
        plan.add_argument("--"+field, type=float, required=True)
    args = parser.parse_args()
    if args.operation == "plan":
        print(json.dumps(dict(independent_scene_means=paired_planning(sd=args.sd, margin=args.margin),
                              independent_zero_event_units=required_zero_event_trials(args.upper))))
        return
    if args.operation == "audit":
        result = coverage()
        if args.out is None:
            path = ROOT/"docs/cpu_study/results/T6/coverage.json"
            require(strict_json(path.read_bytes()) == result, "changed public inputs or aggregates")
            print("Public development counts match. No private input or holdout opened.")
            return
    else:
        roster = strict_json(args.roster.read_bytes())
        checked = validate_roster(rows(args.receipts, Receipt), roster)
        result = partition(checked, folds=args.folds, by_asset=args.by_asset)
        result["roster"] = digest(args.roster)
        result["source_index"] = digest(args.receipts)
        result["scope"] = "provided rows only; not a release authorization"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
