"""Recompute E2.08 candidate metrics from public CSVs with no simulator.

python experiments/E2_08_memory/metrics.py rows.csv events.csv > metrics.json

All rates are micro-averages. Penetration means ref < -1 mm. The critical
subset starts at -12 mm inclusive. Safe includes contact (both endpoints
+/-1 mm included). A safe REJECT or UNKNOWN is a false stop. Coverage means
PASS/all, determined means (PASS + REJECT)/all. Contact recognition uses
the physical output regardless of decision. Gap errors use gap - ref in
metres wherever a gap exists, even for UNKNOWN. Positive means optimistic.
Bytes are the recorded input sum and two separate event maxima. Event costs
include updates without queries. Timings use linear percentiles in ns.

Paired deltas are arm minus baseline in fractions. For error rates recovered
counts baseline errors removed, added counts new errors. For coverage the
transitions are gains/losses of PASS. Seed clusters preserve all scenes,
ticks and candidates together. Repeated seeds repeat their counts before
division. Intervals omit only draws with zero denominator and report their
number. No eligible draws gives null. Percentile intervals are descriptive,
especially with fewer than 20 contributing seeds. These are counterfactual
queries, not executed collisions. Pairing checks cannot detect omissions
shared by every arm without an external manifest.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from typing import NamedTuple

import numpy as np


_STATES = ("FREE", "CONTACT", "PENETRATION")
_STRATA = ("normal", "stress")
_BOOT_SEED = 280913


class Query(NamedTuple):
    ref: float
    gap: float | None
    physical: str
    decision: str
    query_ns: int


class Update(NamedTuple):
    update_ns: int
    payload: int
    input_bytes: int
    temp_bytes: int


def _label(row, field):
    value = row.get(field)
    if value is None or not str(value).strip():
        raise ValueError(f"missing {field}")
    return str(value)


def _count(row, field):
    n = int(_label(row, field))
    if n < 0:
        raise ValueError(f"negative {field}")
    return n


def _metres(row, field):
    x = float(_label(row, field))
    if not math.isfinite(x):
        raise ValueError(f"nonfinite {field}")
    return x


def _index(rows, events, baseline):
    queries, updates = defaultdict(dict), defaultdict(dict)
    strata = {}
    for table, index in ((events, updates), (rows, queries)):
        for row in table:
            arm = _label(row, "arm")
            scene = (_count(row, "seed"), _label(row, "scene"))
            stratum = _label(row, "stratum")
            if stratum not in _STRATA or strata.setdefault(scene, stratum) != stratum:
                raise ValueError(f"invalid or inconsistent stratum for {scene}")
            key = (*scene, _count(row, "tick"))
            if index is updates:
                value = Update(*(_count(row, k) for k in Update._fields))
            else:
                if key not in updates.get(arm, {}):
                    raise ValueError(f"missing update for {arm} {key}")
                key = (*key, _label(row, "cid"))
                if "physical" not in row or "gap" not in row:
                    raise ValueError(f"missing physical or gap column for {arm} {key}")
                physical = row["physical"] if row["physical"] is not None else ""
                decision = _label(row, "decision")
                if physical not in (*_STATES, "") or decision not in ("PASS", "REJECT", "UNKNOWN"):
                    raise ValueError(f"invalid physical or decision for {arm} {key}")
                gap = None if row["gap"] in ("", None) else _metres(row, "gap")
                ref = _metres(row, "ref")
                if gap is not None and not math.isfinite(gap - ref):
                    raise ValueError(f"nonfinite gap error for {arm} {key}")
                value = Query(ref, gap, physical or "MISSING", decision, _count(row, "query_ns"))
            if key in index[arm]:
                raise ValueError(f"duplicate {arm} {key}")
            index[arm][key] = value

    if baseline not in queries or queries.keys() != updates.keys():
        raise ValueError("missing baseline or different arms in query and update tables")
    for arm, data in queries.items():
        if data.keys() != queries[baseline].keys() or updates[arm].keys() != updates[baseline].keys():
            raise ValueError(f"unpaired query or update keys for {arm}")
        for key, query in data.items():
            if query.ref != queries[baseline][key].ref:
                raise ValueError(f"inconsistent reference for {arm} {key}")
    return queries, updates, strata


def _percentiles(values, ps):
    if not len(values):
        return {f"p{p}": None for p in ps}
    return {f"p{p}": float(q) for p, q in zip(ps, np.percentile(values, ps))}


def _errors(rows):
    err = np.array([r.gap - r.ref for r in rows if r.gap is not None])
    return dict(n=len(err), missing=len(rows) - len(err),
                mean=float(err.mean()) if len(err) else None,
                **_percentiles(err, (5, 50, 95, 99)),
                absolute={**_percentiles(abs(err), (95, 99)),
                          "max": float(abs(err).max()) if len(err) else None})


def _ratio(num, den):
    n, d = int(num.sum()), int(den.sum())
    return dict(num=n, den=d, rate=n / d if d else None)


def _summarize(rows, events):
    ref = np.array([r.ref for r in rows])
    hazard = ref < -.001
    contact = abs(ref) <= .001
    critical = hazard & (ref >= -.012)
    total = np.ones(len(rows), dtype=bool)
    passed = np.array([r.decision == "PASS" for r in rows], dtype=bool)
    unknown = np.array([r.decision == "UNKNOWN" for r in rows], dtype=bool)
    physical = np.array([r.physical for r in rows], dtype=str)
    confusion = {
        truth: {label: int((mask & (physical == label)).sum()) for label in (*_STATES, "MISSING")}
        for truth, mask in zip(_STATES, (ref > .001, contact, hazard))
    }
    masks = dict(miss=(passed & hazard, hazard),
                 critical_miss=(passed & critical, critical),
                 false_stop=(~passed & ~hazard, ~hazard),
                 coverage=(passed, total))
    summary = {name: _ratio(*pair) for name, pair in masks.items()}
    summary.update(
        n=len(rows), updates=len(events),
        pass_risk=_ratio(passed & hazard, passed),
        contact_recognition=_ratio(contact & (physical == "CONTACT"), contact),
        contact_pass=_ratio(contact & passed, contact),
        unknown=_ratio(unknown, total), determined=_ratio(~unknown, total),
        confusion=confusion, gap_error_m=_errors(rows),
        query_ns=_percentiles([r.query_ns for r in rows], (50, 95)),
        update_ns=_percentiles([e.update_ns for e in events], (50, 95)),
        input_bytes=sum(e.input_bytes for e in events),
        peak_payload_bytes=max((e.payload for e in events), default=None),
        peak_temp_bytes=max((e.temp_bytes for e in events), default=None))
    return summary, masks, unknown


def _paired(name, before, after, den, unknown, clusters, draws):
    """Both arms have the same denominator mask for these four metrics."""
    lost = before & ~after
    gained = after & ~before
    if name == "coverage":
        result = dict(gained=int(gained.sum()), lost=int(lost.sum()))
    else:
        result = dict(recovered=int(lost.sum()), added=int(gained.sum()))
        if name in ("miss", "critical_miss"):
            result["recovered_to_unknown"] = int((lost & unknown).sum())

    def counts(mask):
        return np.bincount(clusters[mask], minlength=draws.shape[1])

    change = counts(gained) - counts(lost)
    eligible = counts(den)
    totals = eligible[draws].sum(axis=1)
    valid = totals > 0
    ratios = change[draws].sum(axis=1)[valid] / totals[valid]
    support = int((eligible > 0).sum())
    result.update(den=int(eligible.sum()), contributing_seeds=support,
                  fewer_than_20=support < 20, zero_denominator=int((~valid).sum()),
                  delta=float(change.sum() / eligible.sum()) if support else None,
                  ci95=np.percentile(ratios, [2.5, 97.5]).tolist() if len(ratios) else None)
    return result


def compute(rows, events, baseline="base", resamples=3000):
    """Validate aligned query and update tables, then return a JSON-ready dict."""
    if type(resamples) is not int or resamples <= 0:
        raise ValueError("resamples must be a positive integer")
    queries, updates, strata = _index(rows, events, baseline)
    arms = {a: {} for a in sorted(queries)}
    paired = {a: {} for a in arms if a != baseline}
    bootstrap = dict(unit="seed", seed=_BOOT_SEED, resamples=resamples,
                     method="paired percentile 95%, pooled counts, arm minus baseline",
                     limitation="Intervals with <20 contributing seeds are especially unstable.",
                     clusters={})
    for group in ("overall", *_STRATA):
        def selected(data):
            return sorted(k for k in data if group == "overall" or strata[k[:2]] == group)

        keys = selected(queries[baseline])
        ticks = selected(updates[baseline])
        seeds, clusters = np.unique([k[0] for k in keys], return_inverse=True)
        size = len(seeds)
        bootstrap["clusters"][group] = size
        # Reuse the very same draw for all arms and metrics within each stratum.
        draws = np.random.default_rng(_BOOT_SEED).integers(size, size=(resamples, size))
        for arm in (baseline, *paired):
            summary, masks, unknown = _summarize(
                [queries[arm][k] for k in keys], [updates[arm][k] for k in ticks])
            arms[arm][group] = summary
            if arm == baseline:
                base_masks = masks
            else:
                paired[arm][group] = {
                    name: _paired(name, base_masks[name][0], num, den, unknown, clusters, draws)
                    for name, (num, den) in masks.items()
                }
    return dict(baseline=baseline, bootstrap=bootstrap, arms=arms, paired=paired)


def _read(path):
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"missing or duplicate CSV header in {path}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"wrong CSV field count in {path}")
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows")
    parser.add_argument("events")
    parser.add_argument("--baseline", default="base")
    parser.add_argument("--resamples", type=int, default=3000)
    args = parser.parse_args()
    report = compute(_read(args.rows), _read(args.events), args.baseline, args.resamples)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
