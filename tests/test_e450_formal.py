"""Admission and finite budgets, synthetic control data only."""
import json
import os
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.E4_50_write_order import formal as gate, protocol
from scripts import goal_series as series, write_jobs as jobs


class Admission(unittest.TestCase):
    def test_finite_schedule(self):
        total = 0
        for family, count in gate.FORMAL.items():
            module = jobs.WRITE if family == "write" else jobs.DISPLAY
            self.assertEqual(count, series.LIMITS[family])
            self.assertNotEqual(jobs.STAGE[family], jobs.STAGE[family+"_probe"])
            total += series.budget(family+"_probe", 0)
            for i in range(count):
                total += series.budget(family, i)
                self.assertEqual(series.args_for(family, i), [module, "formal", str(i)])
            for i in (-1, count):
                with self.assertRaisesRegex(ValueError, "part out of range"):
                    series.budget(family, i)
                with self.assertRaisesRegex(ValueError, "invalid formal command"):
                    gate.worker_args(["formal", str(i)], family)
        self.assertEqual(total, 25800)

    def test_real_pilot_telemetry(self):
        from scripts.gpu_plan import profile
        for name, units in (("write", [60]+[56]*5), ("display", [108]*4)):
            for i, count in enumerate(units):
                p = profile(name, i)
                self.assertEqual((p.family, p.units, p.rank), (name, count, 0))
                self.assertLessEqual(p.seconds, series.budget(name, i))
                self.assertGreater(p.need, p.allocator)
                self.assertGreater(p.allocator, p.observed[1])
            with self.assertRaises(ValueError):
                profile(name, len(units))
        self.assertGreater(profile("write", 0).seconds, profile("write", 1).seconds)

    def test_missing_decision(self):
        with patch.dict(os.environ, {}, clear=True):
            for family in gate.FORMAL:
                self.assertEqual(gate.worker_args(["probe", "0"], family), (0, True))
                with self.assertRaises(KeyError):
                    gate.worker_args(["formal", "0"], family)

    def test_immutable_evidence(self):
        with TemporaryDirectory() as d, patch.object(gate, "DOC", Path(d)), patch.object(
                gate, "PILOT", Path(d)/"E4_50/pilot"), patch.object(gate.subprocess, "run") as proc:
            decision = dict(verdict="GO", design=gate.DESIGN, parts=gate.FORMAL,
                            part_limit=gate.SECONDS, total_limit=25800, reviewed_code="7"*40)
            root = gate.PILOT.parent
            root.mkdir()
            for name in ("engineering_postreview", "formal_preflight"):
                (root/(name+".md")).write_bytes(b"synthetic")
                decision[name] = protocol.digest(b"synthetic")
            for name in gate.FORMAL:
                folder = gate.PILOT/name/"0"
                folder.mkdir(parents=True)
                pin = protocol.digest(b"seal")
                (folder/"seal.json").write_bytes(b"seal")
                stub = dict(exit=0, child_exit=dict(code=0, seconds=897), files={"seal.json": pin})
                raw = json.dumps(stub).encode()
                (folder/"record.json").write_bytes(raw)
                decision[name+"_pilot"] = protocol.digest(raw)
            record = json.dumps(decision).encode()
            (root/"formal_admission.json").write_bytes(record)
            with patch.dict(os.environ, E450_APPROVAL=protocol.digest(record)):
                self.assertEqual(gate.worker_args(["formal", "5"], "write"), (5, False))
                self.assertEqual(proc.call_count, 2)
                (gate.PILOT/"write/0/seal.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    gate.accepted()
                (root/"formal_preflight.md").write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    gate.accepted()
