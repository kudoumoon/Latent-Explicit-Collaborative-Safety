"""Synthetic CPU-only tests for cache provenance, admission and ordinal checks."""
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.E4_27_binding.capacity import State
from experiments.E4_50_write_order import protocol as p
from scripts import write_jobs as jobs
from scripts.goal_series import args_for, budget, history
from scripts.gpu_allocation import Conflict, Continuity, supervise
from scripts.gpu_plan import profile
from wms.write_attention import audit_vision


class Protocol(unittest.TestCase):
    def test_ledger_and_scores_exclusion(self):
        enc, measured, query, final = p.sources()
        self.assertEqual(list(map(len, (enc, measured, query, final))), [48, 48, 192, 192])
        self.assertEqual(jobs.original()[p.PILOT]["y"][:8], "2358c738")
        self.assertEqual(jobs.original(True)[(*p.PILOT[:3], None)]["y"][:8], "25266531")
        saved = final[p.PILOT]
        trace = deepcopy(saved["trace"])
        for field, val in (("t", 15.), ("after", "0"*64), ("velocity_dtype", "torch.float32")):
            edited = deepcopy(trace)
            edited[1][field] = val
            with self.assertRaises(ValueError):
                p.validate_trace(edited, query[p.PILOT]["noise"], saved["saved"]["final"])
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"x"
            raw = b'{"stage": "query", "arm": "left", <unparsed>\n' + \
                  b'{"stage": "query", "arm": "final", "x": 1}\n{"stage": "end", "n": 1}\n<unread>'
            file.write_bytes(raw)
            self.assertEqual(p.parse_prefix(file, p.digest(raw), True),
                             [dict(stage="query", arm="final", x=1)])
            file.write_bytes(b'{"stage": "target"}\n{"stage": "end"}')
            with self.assertRaisesRegex(ValueError, "target"):
                p.parse_prefix(file, p.digest(file.read_bytes()))

    def test_counts_and_design(self):
        self.assertEqual(p.configurations(0, True), [p.PILOT])
        natural, control = p.selection(0, True)
        self.assertEqual(natural, [(*p.PILOT, "joint")])
        self.assertEqual(control, [(41501, "O", "left", None, "roundtrip")])
        keys = [key for i in range(6) for key in p.configurations(i, False)]
        self.assertEqual(keys, p.keys())
        rows = [k for i in range(4) for k in p.selection(i, False)[0]]
        self.assertEqual(rows, [(*k, a) for k in keys for a in p.ARMS])
        self.assertEqual(sum(k[-2:] != (1, "history") for k in rows), 336)
        self.assertEqual(sum(len(p.selection(i, False)[1]) for i in range(4)), 48)
        with self.assertRaises(ValueError):
            p.selection(1, True)
        with self.assertRaises(ValueError):
            p.selection(4, False)
        with self.assertRaises(ValueError):
            p.configurations(-1, False)

    def test_drift_must_be_measurable(self):
        row = {k: [{"k_vision": [0., 0.], "v_vision": [0., 0.]} for _ in range(54)]
               for k in ("H", "G")}
        jobs.check_drift(row, False)
        with self.assertRaisesRegex(ValueError, "not distinct"):
            jobs.check_drift(row, True)
        for k in row:
            row[k][-1]["v_vision"][1] = 1.
        jobs.check_drift(row, True)
        for where, value in ((0, .0001), (13, -1.), (30, float("inf"))):
            bad = deepcopy(row)
            bad["G"][where]["k_vision"][0] = value
            with self.assertRaises(ValueError):
                jobs.check_drift(bad, True)

    def test_probe_stage_and_prior_exclusion(self):
        for name, module in (("write_probe", jobs.WRITE), ("display_probe", jobs.DISPLAY)):
            self.assertEqual(args_for(name, 0), [module, "probe", "0"])
            self.assertEqual(budget(name, 0), 900)
            self.assertGreater(profile(name).need, profile("gen").need)
            with self.assertRaises(ValueError):
                budget(name, 1)
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.assertEqual(history(root, name, 0, {}), [])
                run = root/"run_01"
                run.mkdir()
                (run/"command").write_text("python -m "+module+" probe 0")
                with self.assertRaisesRegex(ValueError, "active"):
                    history(root, name, 0, {})
        self.assertNotEqual(profile("write_probe").allocator, profile("display_probe").allocator)

    def test_calibration_requires_success_and_shared_deadline(self):
        state = State("GPU-test", 32*2**30, 100, 99, ())
        for rc, count, timeout in ((1, 1, False), (0, 1, True), (0, 2, False)):
            guard = Continuity(state, profile("display_probe"))
            device = Mock()
            device.sample.return_value = replace(state, owned=4*2**30)
            a, b = Mock(returncode=rc, pid=1), Mock(returncode=0, pid=2)
            a.poll.return_value = rc
            b.poll.return_value = 0
            with TemporaryDirectory() as d, patch("scripts.gpu_allocation.report"), patch(
                    "scripts.gpu_allocation.subprocess.Popen", side_effect=[a, b]) as create:
                args = (device, guard, ["decode"], {}, 0 if timeout else 900,
                        Path(d)/"data", io.StringIO())
                if rc or timeout:
                    with self.assertRaises(Conflict):
                        supervise(*args, successor=["reference"])
                else:
                    peak, _ = supervise(*args, successor=["reference"])
                    self.assertEqual(peak, 4*2**30)
                    self.assertEqual(create.call_args.args[0], ["reference"])
                self.assertEqual(create.call_count, count)


@unittest.skipUnless(find_spec("torch"), "requires server PyTorch")
class Attention(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        g = torch.Generator().manual_seed(450)
        self.draw = lambda *shape: torch.randn(*shape, generator=g)
        self.blocks = [[self.draw(1, 4, 2, 3) for _ in range(2)] for _ in range(3)]

    def verify(self, writing=False, prefix=0, retain=False, flaw=None):
        t = self.t
        cache = [{k+suffix: (self.draw(1, 2, 2, 3) if suffix == "_txt" else
                             self.draw(2, 2, prefix, 3) if prefix else None)
                  for k in ("k", "v") for suffix in ("_txt", "_vision")}]
        functional = t.nn.functional
        standard = functional.scaled_dot_product_attention

        def layer(q, k, v, *, block_idx, cache_vision, kv_cache):
            qq, kk, vv = (t.cat(x).transpose(1, 2) for x in (q, k, v))
            sequences = []
            for field, part in zip(("k", "v"), (kk, vv), strict=True):
                text = kv_cache[0][field+"_txt"].repeat(2, 1, 1, 1)
                old = [kv_cache[0][field+"_vision"]] if prefix else []
                if flaw == "reverse":
                    old = [old[0].flip(2)]
                if flaw == "branch":
                    part = part.flip(0)
                sequences.append(t.cat([text, *old, part], 2))
            out = functional.scaled_dot_product_attention(
                qq, *sequences, dropout_p=0., is_causal=False)
            return out, None, dict(k_vision=kk, v_vision=vv)

        module = SimpleNamespace(sequence_parallel_attention_vision=layer)
        params = dict(block_idx=0, kv_cache=cache, cache_vision=writing)
        try:
            with audit_vision(module, cache, writing=writing, prefix=prefix,
                              count=4, layers=1, retain=retain) as new:
                if flaw != "missing":
                    value = module.sequence_parallel_attention_vision(*self.blocks, **params)
        finally:
            self.assertIs(functional.scaled_dot_product_attention, standard)
            self.assertIs(module.sequence_parallel_attention_vision, layer)
        expected = layer(*self.blocks, **params)
        self.assertTrue(t.equal(expected[0], value[0]))
        self.assertEqual(len(new), int(retain))
        if retain:
            self.assertTrue(t.equal(new[0]["v_vision"], expected[2]["v_vision"]))
            self.assertIs(new[0]["k_txt"], cache[0]["k_txt"])

    def test_native_and_capture(self):
        for params in ((True, 0, False), (False, 0, True), (False, 4, True),
                       (False, 4, False), (False, 8, False)):
            self.verify(*params)

    def test_bad_inputs_and_restoration(self):
        for flaw in ("reverse", "branch", "missing"):
            with self.assertRaises(ValueError):
                self.verify(False, 4, True, flaw)
        with self.assertRaises(ValueError):
            self.verify(True, 4, False)


if __name__ == "__main__":
    unittest.main()
