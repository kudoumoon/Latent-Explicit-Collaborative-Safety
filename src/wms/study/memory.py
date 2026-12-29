"""Bounded research ledger. Only explicit, arrived evidence is writable.

The optional C index holds provenance and no geometry. Physical capacity here
is a record count, not the byte budget of V3. The caller persists audit events.
"""
from dataclasses import dataclass, replace
from typing import Literal

from .physical import (Body, ClearBox, Evidence, Movement, Proof, Surface,
                       applicable, contradictions, integer, name, verify)


@dataclass(frozen=True)
class Feedback:
    key: str
    source: str
    kind: Literal["not_seen", "occluded", "no_hit", "contradiction", "withdraw"]
    available: int

    def __post_init__(self):
        name(self.key)
        name(self.source)
        integer(self.available)
        if self.kind not in ("not_seen", "occluded", "no_hit", "contradiction", "withdraw"):
            raise ValueError("unknown physical feedback code")


@dataclass(frozen=True)
class Event:
    key: str
    operation: str
    source: str
    lost: tuple[int, ...] = ()


@dataclass(frozen=True)
class Index:
    key: str
    measured: int


def removal_loss(records, key, probes, now, body=Body()):
    """Find lost current certificates on *supplied* requests, never future truth."""
    retained = tuple(r for r in records if r.key != key)
    if len(records) - len(retained) != 1:
        raise ValueError("one unique source required")
    lost = []
    for i, probe in enumerate(probes):
        origin = verify(probe, records, now=now, body=body)
        if origin.reason == "conflict":
            raise ValueError("resolve contradictions before ranking")
        after = verify(probe, retained, now=now, body=body)
        if origin.decision != "UNKNOWN" and origin.decision != after.decision:
            lost.append(i)
    return tuple(lost)


@dataclass(frozen=True)
class Snapshot:
    slots: int
    index_slots: int = 0
    now: int = 0
    records: tuple[Evidence, ...] = ()
    index: tuple[Index, ...] = ()
    quarantined: bool = False

    def __post_init__(self):
        integer(self.slots, 1)
        integer(self.index_slots)
        integer(self.now)
        if (type(self.records) is not tuple or type(self.index) is not tuple
                or len(self.records) > self.slots or len(self.index) > self.index_slots
                or type(self.quarantined) is not bool):
            raise ValueError("invalid ledger capacity or type")
        for r in self.records:
            if applicable(r, self.now) != "active":
                raise ValueError("snapshot must contain only active facts")
        for item in self.index:
            if not isinstance(item, Index):
                raise TypeError("index must contain references only")
            name(item.key)
            integer(item.measured)
            if item.measured > self.now:
                raise ValueError("future index entry")
        ids = [r.key for r in self.records + self.index]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate source")

        if any(contradictions([r for r in self.records if isinstance(r, Surface)],
                              [r for r in self.records if isinstance(r, ClearBox)])):
            object.__setattr__(self, "quarantined", True)

    def read(self, motion: Movement, body=Body(), *, whole_horizon=False) -> Proof:
        result = verify(motion, self.records, now=self.now, body=body,
                        whole_horizon=whole_horizon)
        if self.quarantined:
            return replace(result, decision="UNKNOWN", reason="quarantine")
        return result

    def advance(self, now, observations=(), feedback=(), *, probes=(), body=Body()):
        """Return a new snapshot and write audit. Only measured facts enter observations.

        Probes are known present requests for retention priority, not actions to
        execute. A conflict latches quarantine even when a slot is later evicted.
        A new, independently validated snapshot is required to start a new epoch.
        """
        integer(now, self.now)
        records = {r.key: r for r in self.records}
        index = {r.key: r for r in self.index}
        events = []
        quarantine = self.quarantined
        probes = tuple(probes)
        if any(a.knots[0].t != now for a in probes):
            raise ValueError("only probes from the current decision time are valid")
        seen = set(records) | set(index)
        for signal in feedback:
            if not isinstance(signal, Feedback) or not self.now <= signal.available <= now:
                raise ValueError("unavailable or backdated feedback")
            if signal.key not in records:
                raise ValueError("feedback for a missing record")
            if signal.kind == "withdraw":
                # Explicit withdrawal from the trusted measurement owner.
                del records[signal.key]
            elif signal.kind == "contradiction":
                quarantine = True
            events.append(Event(signal.key, signal.kind, signal.source))
        received = list(records.values())
        for key, record in tuple(records.items()):
            if record.expires < now:
                del records[key]
                events.append(Event(key, "expired", key))
        for obs in observations:
            status = applicable(obs, now)
            if obs.available < self.now or obs.key in seen:
                raise ValueError("backdated or duplicate physical information")
            seen.add(obs.key)
            received.append(obs)
            if status == "active":
                records[obs.key] = obs
                events.append(Event(obs.key, "write", obs.key))
            else:
                events.append(Event(obs.key, status, obs.key))
        walls = [r for r in received if isinstance(r, Surface)]
        clear = [r for r in received if isinstance(r, ClearBox)]
        for wall, *sources in contradictions(walls, clear):
            quarantine = True
            events.extend(Event(wall, "conflict", key) for key in sources)
        # Recompute marginal support after each removal. Redundant pairs may
        # become indispensable when the first is deleted.
        while len(records) > self.slots:
            bundle = tuple(records.values())
            loss = {r.key: () if quarantine else removal_loss(bundle, r.key, probes, now, body)
                    for r in bundle}
            victim = min(bundle, key=lambda r: (len(loss[r.key]), r.measured, r.key))
            del records[victim.key]
            events.append(Event(victim.key, "evict", victim.key, loss[victim.key]))
            if self.index_slots:
                index[victim.key] = Index(victim.key, victim.measured)
                while len(index) > self.index_slots:
                    old = min(index.values(), key=lambda r: (r.measured, r.key))
                    del index[old.key]
                    events.append(Event(old.key, "drop_index", old.key))
        return (Snapshot(self.slots, self.index_slots, now, tuple(records.values()),
                         tuple(index.values()), quarantine), tuple(events))
