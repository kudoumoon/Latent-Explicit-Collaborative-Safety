"""C52 CPU compatibility regression, not new sampling, training or latency claims."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from .v4_posts import PostBank, permit, require
from .window import write

INPUTS = {
    "schedule.json": "1b3fd11583190a455f284531896a610fbfe3d5c242706fe5c92b761ced1699d7",
    "replay.json": "2aea0a5df5f5174022198ffd0aa87891a2e20dcd769d08ad33991ebe70118d4f",
}


def load(parent, file):
    data = (parent / file).read_bytes()
    require(hashlib.sha256(data).hexdigest() == INPUTS[file], "C47 pin")
    return json.loads(data)


def run(out, folder, fresh, parent):
    bank = PostBank(folder, fresh)
    plan = load(parent, "schedule.json")
    require(tuple(map(tuple, plan["keys"])) == bank.keys and len(bank.keys) == 189, "keys")
    replay = load(parent, "replay.json")
    require(set(replay) == {"fixed", "approach", "depart", "inward", "outward", "reverse"},
            "known development continuations")
    totals = {arm: Counter() for arm in permit.ARMS}
    seen = set()
    mismatches = 0
    with (out/"checks.jsonl").open("x") as log:
        for branch, arms in replay.items():
            require(arms.keys() == totals.keys(), "arms")
            for arm, cases in arms.items():
                budget = totals[arm]
                group = zip(bank.keys, plan["gates"][arm], cases, strict=True)
                for key, probe, case in group:
                    first = case["paid"][0]["raw"][0]
                    session, seq = first[:2]
                    require((session, seq) not in seen, "duplicate request")
                    seen.add((session, seq))
                    review = bank.begin(key, session, seq, probe=probe)
                    budget["requests"] += 1
                    for p, prior in zip(case["paid"], case["trace"], strict=True):
                        token, _, _, z = p["raw"]
                        order = review.issue(p["armed"], token[3])
                        result = review.receive(tuple(token), p["t"], p["cols"], z,
                                                committed_ns=p["committed"])
                        actual = dict(state=result.state, contact=result.contact,
                                      next_q=result.wait_until_s, more=result.wait_until_s is not None,
                                      forced=result.reason == "late", q=order.brake_at_s,
                                      t=order.sampled, count=len(order.columns))
                        diffs = [k for k, value in actual.items() if value != prior[k]]
                        mismatches += bool(diffs)
                        budget.update(calls=1, paid=actual["count"], late=int(actual["forced"]))
                        log.write(json.dumps(dict(branch=branch, arm=arm, key=key, seq=seq,
                                                  stage=order.stage, differences=diffs, **actual),
                                             allow_nan=False) + "\n")
                    require(review.closed, "incomplete trace")
                    budget[result.state] += 1
                    budget["contact"] += int(result.contact)
    data = dict(inputs=INPUTS, per_arm=totals, mismatches=mismatches,
                calls=sum(t["calls"] for t in totals.values()), requests=len(seen))
    write(out/"compatibility.json", data)
    print(json.dumps(data, sort_keys=True))
    require(data["requests"] == 5670 and data["calls"] == 7998 and not mismatches,
            "C47 compatibility failed")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
