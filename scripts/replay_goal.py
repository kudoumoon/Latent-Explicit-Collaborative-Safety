"""Public arithmetic replay only. No GPU, rendering, fitting or holdout reuse."""
import io
from contextlib import redirect_stdout
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, SIDES, WORLDS, check
from experiments.E4_30_decode import score as decoded
from experiments.E4_31_observability import run as observe
from experiments.E4_32_interference import run as interference
from experiments.E4_33_support import run as direct
from experiments.E4_34_prefix import score as prefix
from experiments.E4_35_pose import score as pose
from experiments.E4_36_constraint import metrics as stereo
from experiments.E4_37_ray_support import run as support
from experiments.E4_39_confirmation import score as confirm
from experiments.E4_41_image_shift import score as shift
from experiments.E4_42_action_axis import metrics as axis
from experiments.E4_45_revisit_bound import stats as revisit
from experiments.E4_46_factorial import metrics as factorial
from experiments.E4_47_switch_bound import run as switch
from experiments.E4_50_write_order.score import replay_score
from scripts import (check_e427_join, check_e428_29, check_e438, check_e442_bound, check_e443,
                     check_e444, check_e449, check_e450)
from scripts.check_goal_archive import DOC, ROOT, collect, summary


def data(n):
    return DOC / ("E4_" + str(n)) / ("score" if n in (30, 34) else "data")


def lines(n, name):
    return list(map(json.loads, (data(n) / (name + ".jsonl")).read_bytes().splitlines()))


def archived(n):
    return json.loads((data(n) / "summary.json").read_bytes())


def compare(x, y, name):
    if isinstance(x, dict):
        check(set(x) == set(y), name + " keys")
        for key, val in x.items():
            compare(val, y[key], name + "." + key)
    elif isinstance(x, list):
        for left, right in zip(x, y, strict=True):
            compare(left, right, name)
    elif isinstance(x, float):
        check(type(y) is float and abs(x - y) <= 1e-12, name + " numeric mismatch")
    else:
        check(type(x) is type(y) and x == y, name + " mismatch")


def verify(n, result):
    saved = archived(n)
    actual = json.loads(json.dumps(result, allow_nan=False))
    check(set(actual) <= set(saved), "summary keys")
    compare(actual, {k: saved[k] for k in actual}, "E4." + str(n))


def from_scores():
    rows = lines(30, "scores")
    lookup = {(r["seed"], r["side"], r["stage"], r["n"], r["world"]): r for r in rows}
    check(len(rows) == len(lookup) == 384, "decode census")
    pairs = []
    for seed, side in product(SEEDS, SIDES):
        for stage, n in (("natural", 0), ("natural", 1), ("roundtrip", None), ("current", None)):
            values = {w: lookup[seed, side, stage, n, w] for w in WORLDS}
            for r in values.values():
                check(r["p"] == r["mse_off"] - r["mse_on"] and
                      r["accuracy"] == decoded.credit(r["p"] * (2*r["bit"] - 1)), "E4.30 sign")
            pairs.extend(dict(seed=seed, side=side, stage=stage, n=n, **r)
                         for r in decoded.paired(values, side))
    compare(pairs, lines(30, "pairs"), "E4.30 pairs")
    draws = np.random.default_rng(430).integers(12, size=(10000, 12))
    result = {a: decoded.summarize(rows, pairs, a, draws) for a in
              ("natural", "roundtrip", "current")}
    calibration = result["roundtrip"]
    ok = calibration["accuracy"][0] >= .9 and calibration["same_rank"][0] >= .9
    rank = result["natural"]["same_rank"]
    result.update(calibrated=ok, detectable=(rank[0] >= .6 and rank[1] > .5) if ok else None)
    verify(30, result)


def counterexamples():
    motion = lines(31, "moving")
    check(len(motion) == 12 and len({r["t"] for r in motion}) == 1, "motion cases")
    verify(31, observe.summarize(lines(31, "observations"), motion, motion[0]["t"]))
    verify(32, interference.summarize(lines(32, "layouts")))
    verify(33, direct.summarize(lines(33, "coverage")))


def matrix():
    rows = lines(34, "groups")
    for r in rows:
        cell = prefix.estimate(np.asarray(r["matrix"]))
        compare(cell, {k: r[k] for k in cell}, "E4.34 cell")
    stats = prefix.bootstrap(rows)
    rank = stats["d"]["rank"]
    positive = rank[0] >= .60 and rank[1] > .5 and min(stats[k]["rank"][0] for k in ("d0", "d1")) > .5
    check(archived(30)["calibrated"] is True, "decoder calibration")
    verify(34, dict(stats=stats, calibrated=True, directional=positive,
                    reversals=sum(r["reversal"] for r in rows)))


def spatial():
    verify(35, pose.summarize(lines(35, "scores")))
    table, _ = stereo.summarize(lines(36, "pairs"))
    verify(36, table)
    verify(37, support.report(lines(37, "coverage")))
    # Read the single-use trial's existing scores only. No estimate is recomputed.
    verify(39, confirm.summarize(lines(39, "scores")))
    shift.replay(data(41))


def switching():
    pin = "671fb92bba844b03050b70dd0adb502cecd6df6e6d94cfb443cbec72dfba84cc"
    saved = archived(47)
    check(saved["score_record"] == pin, "E4.38 reviewed score record")
    raw = switch.pinned(data(47) / "layouts.jsonl", saved["layouts_sha256"])
    rows, stats = switch.analyze(pin)
    switch.compare(rows, switch.lines(raw))
    switch.compare(stats, {k: saved[k] for k in stats})


def remaining():
    compare(json.loads(json.dumps(axis.summarize(lines(42, "pairs")), allow_nan=False)),
            archived(42)["statistics"], "E4.42")
    check_e442_bound.main()
    check_e443.main()
    revisit.replay(data(45))
    factorial.verify(data(46))


def main():
    check(Path.cwd().resolve() == ROOT, "run from repository root")
    check(os.environ.get("OPENBLAS_NUM_THREADS") == "1", "set OPENBLAS_NUM_THREADS=1")
    print(json.dumps(summary(collect(False)), sort_keys=True))
    for title, callback in (
            ("27 binding", check_e427_join.main),
            ("28 readout", check_e428_29.readout),
            ("29 increment", check_e428_29.increment),
            ("30 decoded", from_scores),
            ("31–33 counterexamples and coverage", counterexamples),
            ("34 crossed decoder", matrix),
            ("35–37, 39, 41 calibration and coverage", spatial),
            ("38 intervention and provenance", check_e438.audit),
            ("42, 43, 45, 46 numerical bounds", remaining),
            ("44 identical-future codec", check_e444.replay),
            ("47 switching ceiling", switching),
            ("49 sensor challenge", check_e449.main),
            ("50 engineering", check_e450.replay),
            ("50 formal", lambda: replay_score(DOC / "E4_50/score"))):
        with redirect_stdout(io.StringIO()):
            callback()
        print("checked", title, flush=True)


if __name__ == "__main__":
    main()
