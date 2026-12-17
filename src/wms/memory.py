"""Three explicit memory policies over observed, color-associated surface points."""
import time
import numpy as np


class SpatialMemory:
    def __init__(self, policy, radius_m):
        if policy not in ("full_eviction", "full_retention", "lightweight_archive"):
            raise ValueError(policy)
        self.policy = policy
        self.radius_m = radius_m
        self.dense = {}
        self.archive = {}
        self.last_seen = {}

    def update(self, camera, observations, tick):
        start = time.perf_counter()
        camera = np.asarray(camera, float)
        evicted = 0
        for label, points in list(self.dense.items()):
            if not np.any(np.linalg.norm(points - camera, axis=1) <= self.radius_m):
                if self.policy == "full_eviction":
                    del self.dense[label]
                    evicted += 1
                elif self.policy == "lightweight_archive":
                    self.archive[label] = {"lower": points.min(axis=0).tolist(),
                                           "upper": points.max(axis=0).tolist(),
                                           "last_seen": self.last_seen[label], "confidence": 0.5}
                    del self.dense[label]
                    evicted += 1
        matches = 0
        retrieval_start = time.perf_counter()
        for label in observations:
            if label in self.dense or label in self.archive:
                matches += 1
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        for label, points in observations.items():
            selected = points[np.linalg.norm(points - camera, axis=1) <= self.radius_m]
            if len(selected):
                self.dense[label] = selected.copy()
                self.archive.pop(label, None)
                self.last_seen[label] = tick
        return {"evicted": evicted, "matches": matches,
                "update_ms": (time.perf_counter() - start) * 1000,
                "retrieval_ms": retrieval_ms, "dense_objects": len(self.dense),
                "archived_objects": len(self.archive), "memory_bytes": self.memory_bytes()}

    def active_envelopes(self, camera):
        camera = np.asarray(camera, float)
        return {label: {"lower": points.min(axis=0).tolist(), "upper": points.max(axis=0).tolist()}
                for label, points in self.dense.items()
                if np.any(np.linalg.norm(points - camera, axis=1) <= self.radius_m)}

    def memory_bytes(self):
        # Payload estimate. Python object/container overhead is excluded.
        dense = sum(points.nbytes for points in self.dense.values())
        archive = sum(6 * 8 + 8 + 8 + len(label.encode()) for label in self.archive)
        return dense + archive
