"""Artifact-backed checks on the public CPU package. No training or execution."""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
import unittest

from scripts.study_example import build, parity
from wms.study.cli import certificate, main
from wms.study.replay import load_example, replay, select
from wms.study.dispatch import Measurement

ROOT = Path(__file__).resolve().parents[1]


class PortableInterface(unittest.TestCase):
    def test_provenance_and_parity(self):
        sample = load_example()
        self.assertEqual(build(), sample)
        self.assertEqual(parity(sample), 6 * 76)
        self.assertEqual(len(sample["models"]), 12)
        for case in sample["cases"]:
            self.assertEqual(set(case), {"request", "side", "base", "center",
                                         "old", "readers", "distance_mm"})
            self.assertEqual(len(set(case["old"])), 9)

    def test_alarm_and_local_refutation(self):
        data = load_example()
        result = replay(data, "delta_old6801")
        a, b = result["rows"][-2:]
        self.assertEqual(a["request"], "208")
        self.assertLess(a["proposal"]["risk"], .5)
        self.assertEqual(a["policies"]["risk/delta_old6801"]["blocks"], 0)
        self.assertEqual(a["policies"]["source/delta_old6801"]["final"], "REJECT")
        reads = b["policies"]["post/delta_old6801"]["reads"]
        self.assertTrue(reads[0]["refuted"])
        self.assertEqual(reads[1]["hits"], 224)
        failed = replay(data, "pixels6801")["rows"][-2]
        self.assertEqual(failed["policies"]["always/pixels6801"]["final"], "PASS")
        self.assertEqual(failed["label"], "PENETRATION")

    def test_provenance_attached_only_after_selection(self):
        data = load_example()
        distinct = {}
        for name in data["models"]:
            report = replay(data, name)
            self.assertFalse(report["model_inference"] or report["physical_execution"])
            self.assertIn("Inherited V3", report["pass_semantics"])
            self.assertIn("in_c5_ledger", report["read_semantics"])
            for row in report["rows"]:
                for result in row["policies"].values():
                    for reply in result["reads"]:
                        key = row["request"], reply["address"]
                        self.assertEqual(reply, distinct.setdefault(key, reply))
        self.assertEqual(len(distinct), 27)
        self.assertEqual(sum(item["in_c5_ledger"] for item in distinct.values()), 13)
        self.assertTrue(all(item["in_c5_ledger"] for item in distinct.values() if item["hits"]))
        self.assertNotIn("archive_overlap", data["cases"][0])
        self.assertNotIn("in_c5_ledger", data["bills"]["204"]["16"])

    def test_unmatched_post_response_rejected(self):
        scene = load_example()
        before = deepcopy(scene)
        case = scene["cases"][-1]
        def fetch(k):
            p = dict(scene["bills"]["209"][str(k)])
            if k == 59:
                p["prefix_mask"] = 0
            return Measurement(**p)
        with self.assertRaisesRegex(ValueError, "unmatched first reply"):
            select(case, "delta_old6801", fetch)
        self.assertEqual(scene, before)

    def test_no_buy_on_preexisting_rejection(self):
        case = load_example()["cases"][2]
        results = select(case, "geometry6801", lambda _: self.fail("charged on rejection"))
        self.assertTrue(all(r == dict(final="REJECT", blocks=0, reads=[]) for r in results.values()))

    def test_wall_177_with_original_inputs_and_censored_sensor(self):
        wall = json.loads((ROOT/"configs/cpu_study/wall_177.json").read_bytes())
        with (ROOT/"docs/cpu_study/results/T3/cases.csv").open() as f:
            ref, = [x for x in csv.DictReader(f) if x["request"] == "177" and x["arm"] == "arrival"]
        proof = certificate(wall)["proof"]
        self.assertEqual(proof["decision"], ref["decision"])
        self.assertEqual("|".join(f"{k}@{s}..{t}" for k,s,t in proof["windows"]),
                         ref["windows_or_bounds"])
        self.assertEqual(certificate(dict(wall, observations=[]))["proof"]["decision"], "UNKNOWN")
        with self.assertRaises(ValueError):
            certificate(dict(wall, truth=ref["truth"]))
        wall["observations"][0]["available"] = wall["now"]+1
        with self.assertRaises(ValueError):
            certificate(wall)

    def test_json_interface(self):
        stream = StringIO()
        with redirect_stdout(stream):
            main(["example", "--json", "--model", "pixels6801"])
        doc = json.loads(stream.getvalue())
        self.assertEqual(doc, replay(load_example(), "pixels6801"))
        stream = StringIO()
        with redirect_stdout(stream):
            main(["certify", str(ROOT/"configs/cpu_study/wall_177.json")])
        self.assertEqual(json.loads(stream.getvalue())["proof"]["covered"], [["500", "1500"]])
