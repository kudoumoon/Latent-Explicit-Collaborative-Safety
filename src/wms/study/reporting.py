"""Generate machine-readable paired metrics; never fit or retune a model."""
import csv
from dataclasses import fields, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from .episodes import Episode, Execution, score_episodes
from .evaluation import (Case, Outcome, calibration, contrasts, paired, readout,
                         require, reversals, summary)


def strict_json(raw):
    def unique(fields):
        result = {}
        for key, value in fields:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(token):
        raise ValueError(f"nonfinite JSON number {token}")

    def number(token):
        value = float(token)
        require(isfinite(value), "nonfinite JSON number")
        return value

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite, parse_float=number)


def rows(path, kind):
    names = {f.name for f in fields(kind)}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            data = strict_json(line)
            require(type(data) is dict and set(data) <= names, "unknown or label-bearing column")
            for k in ("ranked", "valid_sites"):
                if k in data and data[k] is not None:
                    require(type(data[k]) is list, "expected list of source keys")
                    data[k] = tuple(data[k])
            yield kind(**data)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def score(panel, results, limits, baseline, draws, seed):
    data, arms = paired(panel, results, limits)
    require(baseline in arms, "baseline missing")
    report = {}
    for arm, row in sorted(arms.items()):
        timely = {k: x if x.status == "OK" else replace(x, probability=None, ranked=None)
                  for k, x in row.items()}
        report[arm] = dict(summary=summary(data, row),
                           readout=readout(data, timely),
                           reversals=reversals(data, timely),
                           calibration=calibration(data, timely),
                           timing="deadline" if next(iter(data.values())).deadline_ms is not None
                           else "unclocked",
                           excluded_incomplete_outputs=sum(x.status != "OK" and
                               (x.probability is not None or x.ranked is not None) for x in row.values()),
                           paired=contrasts(data, arms[baseline], row, draws=draws, seed=seed),
                           cap=limits[arm], baseline=baseline)
    return report


def export(folder, report):
    write_json(folder/"report.json", report)
    with (folder/"counts.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        first = next(iter(report.values()))
        keys = sorted(first["summary"]["counts"])
        writer.writerow(["arm", "cap", "assigned", *keys, "latency_n", "p50_ms", "p95_ms"])
        for arm, record in report.items():
            totals = record["summary"]
            require(keys == sorted(totals["counts"]), "noncomparable summaries")
            writer.writerow([arm, record["cap"], totals["n"], *[totals["counts"][k] for k in keys],
                             totals["latency_n"], totals["latency_median"], totals["latency_p95"]])
    with (folder/"paired.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("arm reference metric delta low95 high95 n clusters net_nonzero_clusters valid_resamples reason".split())
        for arm, record in report.items():
            for field, row in record["paired"]["deltas"].items():
                writer.writerow([arm, record["baseline"], field, row["delta"],
                                 *(row["ci95"] or [None, None]), row["denominator"],
                                 row["contributing_clusters"], row["net_nonzero_clusters"],
                                 row["valid_draws"], row["note"]])


def external(config, assignments, outcomes, out):
    cfg = strict_json(config.read_bytes())
    require(cfg["mode"] == "development", "formal study not unlocked")
    require(set(cfg) == {"mode", "task", "unit", "caps", "baseline", "draws", "seed"},
            "expected the evaluation-only configuration")
    require(cfg["unit"] and type(cfg["unit"]) is str, "cost unit required")
    if cfg["task"] == "single_original_request":
        data = score(rows(assignments, Case), rows(outcomes, Outcome), cfg["caps"],
                     cfg["baseline"], cfg["draws"], cfg["seed"])
        out.mkdir(parents=True, exist_ok=False)
        export(out, data)
    elif cfg["task"] == "forked_executed_episodes":
        data = score_episodes(rows(assignments, Episode), rows(outcomes, Execution), cfg["caps"],
                              baseline=cfg["baseline"], draws=cfg["draws"], seed=cfg["seed"])
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"episodes.json", data)
    else:
        raise ValueError("unknown study track")
    write_json(out/"inputs.json", dict(config=digest(config), assignments=digest(assignments),
                                       outcomes=digest(outcomes), specification=cfg))
