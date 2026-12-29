"""Portable C5 example. Decisions use archived proposals and paid replies only."""
from dataclasses import asdict
from hashlib import sha256
from importlib.resources import files

from .dispatch import Measurement, Proposal, gate, review
from .evaluation import require
from .reporting import strict_json


EXAMPLE_PIN = "f15267de0e24247406a49e556b1df423c483bfcb66d88ac5ee65a1988580473d"


def load_example():
    raw = files("wms.study").joinpath("example.json").read_bytes()
    require(sha256(raw).hexdigest() == EXAMPLE_PIN, "packaged example differs from release")
    return strict_json(raw)


def select(case, model, read):
    """Read is a paid address oracle. case contains neither truth nor point counts.

    Here a post lookup is an archived, conditional proposal. Only the
    matching paid miss can open it. All policies incur their own charges.
    """
    base, center, old = case["base"], case["center"], case["old"]
    require(model in case["readers"], "missing archived reader")
    item = case["readers"][model]
    proposal = None if item is None else Proposal(**item["proposal"])
    require((proposal is None) == (base == "REJECT"), "incomplete record")
    results = {}

    def run(arm, addr, cap=1, after=None):
        decision, paid = review(base, addr, read, budget=cap, after_miss=after)
        results[arm] = dict(final=decision, blocks=len(paid), reads=[asdict(p) for p in paid])

    def after(obs):
        address, flag, mask, update = item["conditional"]
        require(obs.address == address == center and obs.hits == 0 and
                obs.refuted == bool(flag) and obs.prefix_mask == mask,
                "unmatched first reply")
        return update

    run("v3", None, 0)
    run("center", center)
    run("old_count", old[0])
    run("center_old", center, 2, lambda _: next(a for a in old if a != center))
    suffix = "/" + model
    for arm, alarm, source in (("risk", True, False), ("source", False, True),
                               ("union", True, True)):
        active = proposal is not None and gate(proposal, risk=alarm, support=source)
        run(arm+suffix, proposal.address if active else None)
    target = proposal.address if proposal is not None else None
    run("always"+suffix, target)
    run("frozen"+suffix, center, 2, lambda _: target if target != center else None)
    run("post"+suffix, center, 2, after)
    return results


def replay(data, model):
    """Exercise all strategies for one model. Outcomes are joined after selection."""
    require(model in data["models"], "unknown reader")
    results = []
    for case in data["cases"]:
        key = case["request"]
        def read(site):
            return Measurement(**data["bills"][key][str(site)])
        result = select(case, model, read)
        # Append provenance after selection. An overlap can be with a different
        # reader, so it must not be treated as a purchase by this policy.
        for policy in result.values():
            for obs in policy["reads"]:
                obs["in_c5_ledger"] = obs["address"] in data["archive_overlap"][key]
        item = case["readers"][model]
        results.append(dict(request=key, side=case["side"], distance_mm=case["distance_mm"],
                            initial=case["base"], proposal=item["proposal"] if item else None,
                            policies=result, label=data["truth"][key]))
    return dict(model=model, history=data["history"], scope=data["scope"], rows=results,
                model_inference=False, physical_execution=False,
                pass_semantics="Inherited V3 approval. A miss cannot authorize a path.",
                read_semantics="T4 replay. in_c5_ledger means some C5 policy paid for this "
                               "request and site. Other replies are offline reconstructions.",
                source_sha256=dict(proposals=data["original_proposals"], **data["source"]))


def format_example(report):
    model = report["model"]
    lines = ["LECS   /   Offline C5 replay   /   History 34   /   "+model,
             "Each column is a separate policy. A read shows address:hits. * = local refutation.",
             "~ marks a reconstructed address absent from the C5 ledger for this request.",
             "ID   side  mm   label        V3      risk    center       direct       after center"]
    for row in report["rows"]:
        def show(key):
            p = row["policies"][key]
            paid = ",".join(f"{m['address']}:{m['hits']}" + ("*" if m["refuted"] else "")
                            + ("" if m["in_c5_ledger"] else "~")
                            for m in p["reads"])
            return (paid or "-") + " " + p["final"][0]
        p = row["proposal"]
        risk = "-" if p is None else f"{p['risk']:.3f}"
        lines.append(f"{row['request']:4} {row['side']:>4} {row['distance_mm']:>4}   "
                     f"{row['label']:12} {row['initial']:7} {risk:7} {show('center'):12} "
                     f"{show('always/'+model):12} {show('post/'+model)}")
    lines.extend(["P = inherited approval, R = rejection. A miss cannot authorize a path.",
                  "No model inference, physical execution, latency estimate or held-out evaluation."])
    return "\n".join(lines)
