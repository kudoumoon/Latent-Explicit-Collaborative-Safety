"""A finite response law for a hand-solvable test. No model scores are used."""
from fractions import Fraction as Q

from wms.study.review import Query, Reply, Scenario, State, plan


def example():
    menu = tuple(Query(k) for k in "ABCD")
    worlds = []
    for left in (True, False):
        for safe in (True, False):
            # A certifies segment 0. Neither status nor truth is supplied by its symbol.
            a = Reply("left" if left else "right", covers=1)
            b = Reply("supported", covers=2) if left and safe else Reply("no_hit")
            c = Reply("supported", covers=2) if not left and safe else Reply("no_hit")
            d = Reply("no_hit") if safe else Reply("wall", blocks=2)
            worlds.append(Scenario(4 if safe else 1, (a, b, c, d)))
    return State(3), menu, tuple(worlds)


def serialize(p):
    return dict(next=p.query.key if p.query else "STOP",
                passed=str(p.passed), rejected=str(p.rejected), unknown=str(p.unknown),
                cost=str(p.cost), value=str(p.value),
                replies=[dict(symbol=r.symbol, mass=str(prob), continuation=serialize(child))
                         for r, prob, child in p.children])


def compute():
    out = {}
    for veto_weight in (1, 5):
        for horizon in (1, 2):
            for mode in ("stop", "fixed", "greedy", "adaptive"):
                record = plan(*example(), budget=2, deadline=horizon, mode=mode,
                              price=Q(1, 100), reject_reward=veto_weight)
                out[f"{veto_weight}/{horizon}/{mode}"] = serialize(record)
    return out
