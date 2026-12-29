"""Finite, exact conditional review plans. Decisions require verified segment masks.

A response law is a *prior* over possible complete replies, not a test-time
oracle. A caller follows branches only after paying and receiving that reply.
Certificates in this finite model are valid for the entire specified horizon.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations

from .physical import Decision, integer, name


@dataclass(frozen=True)
class Reply:
    symbol: str
    covers: int = 0
    blocks: int = 0

    def __post_init__(self):
        name(self.symbol)
        integer(self.covers)
        integer(self.blocks)


@dataclass(frozen=True)
class Query:
    key: str
    cost: int = 1
    delay: int = 1

    def __post_init__(self):
        name(self.key)
        integer(self.cost, 1)
        integer(self.delay, 1)


@dataclass(frozen=True)
class Scenario:
    weight: int
    observations: tuple[Reply, ...]

    def __post_init__(self):
        integer(self.weight, 1)
        if type(self.observations) is not tuple or not all(isinstance(r, Reply)
                                                          for r in self.observations):
            raise ValueError("ordered joint outcomes required")


@dataclass(frozen=True)
class State:
    required: int
    clear: int = 0
    blocked: int = 0

    def __post_init__(self):
        integer(self.required, 1)
        integer(self.clear)
        integer(self.blocked)
        if (self.clear | self.blocked) & ~self.required:
            raise ValueError("proof for an unrelated segment")

    def update(self, response: Reply):
        if not isinstance(response, Reply):
            raise TypeError("physical response required")
        return State(self.required, self.clear | response.covers, self.blocked | response.blocks)

    def status(self) -> Decision:
        if self.clear & self.blocked:
            return "UNKNOWN"
        if self.blocked:
            return "REJECT"
        if self.clear == self.required:
            return "PASS"
        return "UNKNOWN"


@dataclass(frozen=True)
class Plan:
    query: Query | None
    children: tuple
    passed: Q
    rejected: Q
    unknown: Q
    cost: Q
    value: Q

    def follow(self, observation):
        for reply, _, branch in self.children:
            if reply == observation:
                return branch
        raise ValueError("unexpected reply outside specified observation support")


def _best(plans):
    # Stable construction order breaks exact ties. STOP always comes first.
    return max(plans, key=lambda t: (t.value, -t.cost))


def plan(state: State, menu: tuple[Query, ...], scenarios: tuple[Scenario, ...], *,
         budget: int, deadline: int, mode: str, price=Q(1, 100),
         pass_reward=1, reject_reward=1) -> Plan:
    """Solve a small finite problem; all time is measured from this state.

    fixed optimizes a single order ex ante and stops at a certificate.
    greedy takes a query only if its one-step expected net benefit is positive.
    adaptive enumerates feasible conditional continuations.
    All modes pay the same costs including inconclusive queries.
    """
    integer(deadline)
    integer(budget)
    integer(pass_reward)
    integer(reject_reward)
    if not isinstance(price, Q) or price < 0:
        raise ValueError("nonnegative exact query price required")
    if mode not in {"stop", "fixed", "greedy", "adaptive"}:
        raise ValueError(mode)
    if (not scenarios or any(len(w.observations) != len(menu) for w in scenarios)
            or len({q.key for q in menu}) != len(menu)):
        raise ValueError("incomplete law or duplicate query")
    for scenario in scenarios:
        # Validate masks without giving the policy the realized scenario.
        for reply in scenario.observations:
            state.update(reply)

    def stop(s):
        d = s.status()
        a, b, u = (Q(int(d == k)) for k in ("PASS", "REJECT", "UNKNOWN"))
        return Plan(None, (), a, b, u, Q(0), pass_reward*a + reject_reward*b)

    @lru_cache(None)
    def solve(s, rows, options, money, time, strategy):
        done = stop(s)
        if (done.unknown == 0 or s.clear & s.blocked or strategy == "stop"
                or not options or money == 0 or time == 0):
            return done

        def evaluate(i, onward):
            q = menu[i]
            groups = {}
            for r in rows:
                groups.setdefault(scenarios[r].observations[i], []).append(r)
            total = sum(scenarios[r].weight for r in rows)
            rest = tuple(k for k in options if k != i)
            def branch(obs, subset):
                prob = Q(sum(scenarios[r].weight for r in subset), total)
                subtree = solve(s.update(obs), tuple(subset), rest, money-q.cost, time-q.delay, onward)
                return obs, prob, subtree
            branches = tuple(branch(obs, ids) for obs, ids in groups.items())
            a, b, u, cost = [sum(p*getattr(child, field) for _, p, child in branches)
                             for field in ("passed", "rejected", "unknown", "cost")]
            cost += q.cost
            return Plan(q, branches, a, b, u, cost, a*pass_reward + b*reject_reward - cost*price)

        feasible = [i for i in options if menu[i].cost <= money and menu[i].delay <= time]
        if strategy == "fixed":
            return evaluate(options[0], "fixed") if options[0] in feasible else done
        extension = "stop" if strategy == "greedy" else strategy
        best = _best([done, *(evaluate(i, extension) for i in feasible)])
        if strategy == "greedy" and best.query is not None:
            return evaluate(menu.index(best.query), "greedy")
        return best

    ids = tuple(range(len(scenarios)))
    choices = tuple(sorted(range(len(menu)), key=lambda i: menu[i].key))
    if mode == "fixed":
        return _best(solve(state, ids, order, budget, deadline, "fixed")
                     for size in range(min(len(menu), budget, deadline)+1)
                     for order in permutations(choices, size))
    return solve(state, ids, choices, budget, deadline, mode)
