"""Read-only adapter. Do not expose evaluation or unpaid responses to a policy."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path

from wms.study.dispatch import Proposal

ROOT = Path(__file__).resolve().parents[2]


def check(test, message):
    if not test:
        raise ValueError(message)


def read_archive(config):
    file = ROOT / config["inputs"][0]
    check(sha256(file.read_bytes()).hexdigest() == config["archive_sha256"], "dispatch archive pin")
    labels, priors, after, actual, ledger = {}, defaultdict(dict), defaultdict(dict), {}, Counter()
    masks = {}
    names = set(m+str(seed) for m in config["models"] for seed in config["seeds"])
    keys = set()
    with file.open(newline="") as f:
        for r in csv.DictReader(f):
            model, stage = r["model"], r["stage"]
            h, s, j = (int(r[k]) for k in ("history", "side", "prefix"))
            key = h*6+s*3+j
            check(h in range(168) and s in (0, 1) and j in range(3), "unknown candidate")
            check(stage in ("self", "center") and (model, stage, key) not in keys, "duplicate")
            keys.add((model, stage, key))
            pair = (r["truth"], r["V3"])
            check(labels.setdefault(key, pair) == pair, "inconsistent truth or V3")
            passed = r["V3"] == "PASS"
            check(passed == bool(r["proposal"]) == bool(r["q"]), "proposal availability")
            check(not r["second"] or (r["first"] and r["first"] != r["second"]
                                      and int(r["count1"]) == 0), "second purchase order")
            verdict = r["V3"]
            for i, col in enumerate(("first", "second"), 1):
                if not r[col]:
                    continue
                site = int(r[col])
                got = (int(r[f"count{i}"]), int(r[f"refuted{i}"]))
                check(passed and actual.setdefault((key, site), got) == got, "paid reply changed")
                check(i == 2 or site == int(r["proposal"]), "initial site mismatch")
                if got[0]:
                    verdict = "REJECT"
                ledger[f"{stage}{i}"] += 1
            if r["refuted_bits"]:
                tag = (key, int(r["first"]))
                mask = int(r["refuted_bits"])
                check(masks.setdefault(tag, mask) == mask and 0 <= mask < 2**(j+1),
                      "original prefix reply mismatch")
            check(verdict == r["final"], "inconsistent archived verdict")
            if not passed or model not in names:
                continue
            if stage == "self":
                priors[key][model] = Proposal(int(r["proposal"]), float(r["p"]), float(r["q"]))
            else:
                check(r["first"] and r["first"] == r["proposal"], "missing center request")
                address = int(r["first"])
                if int(r["count1"]) == 0:
                    check(r["post_site"] and int(r["post_site"]) != address, "missing new site")
                    after[key][model] = (address, int(r["refuted1"]), int(r["refuted_bits"]), int(r["post_site"]))
    models = {m for m, _, _ in keys}
    check(len(models) == 36 and len(keys) == 36*2*1008 and len(labels) == 1008, "scope")
    check(ledger == dict(center1=23040, center2=22, self1=3022, self2=12)
          and len(actual) == 1202, "receipt totals")
    check(len(priors) == 640 and len(after) == 616, "eligible requests")
    check(all(set(row) == names for table in (priors, after) for row in table.values()),
          "incomplete selected model family")
    paid = {k: (*v, masks.get(k)) for k, v in actual.items()}
    return labels, dict(priors), dict(after), paid, ledger


def unlock(entry, observation):
    address, flag, mask, new_site = entry
    check(observation.address == address and observation.hits == 0
          and observation.refuted == flag and observation.prefix_mask == mask, "post proposal requires a matching paid miss")
    return new_site
