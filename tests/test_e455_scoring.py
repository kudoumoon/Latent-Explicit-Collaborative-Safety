"""Small synthetic unit fixtures only. No access to study inputs or the scored tables."""
from copy import deepcopy
import unittest

import numpy as np

from experiments.E4_53_segment.scene import STATES, LENGTHS
from experiments.E4_55_evidence import score
from experiments.E4_55_evidence.unblind import validate_replay


class ScoringTests(unittest.TestCase):
    def test_replay_requires_both_paths_per_uid_and_candidate_order(self):
        keys = range(216)
        rec = [dict(key=k, command=i, same=True, error=1e-9, order_error=0.)
               for i in (0, 1) for k in keys]
        self.assertEqual(validate_replay(rec, keys)["same"], 432)
        for wrong in (rec[:-1], rec[:-1]+[rec[0]], rec[:-1]+[dict(rec[-1], command=3)],
                      rec[:-1]+[dict(rec[-1], order_error=2.1e-6)]):
            with self.assertRaises(ValueError):
                validate_replay(wrong, keys)

    def test_first_event_and_gates(self):
        y = np.array([.0, .5, .0, .0, .0, .0])
        v = score.reshape({"b33": y, "prediction": np.array([.8, .79, .91]*2)}, 3)
        self.assertEqual(v["prediction"][3].tolist(), [[False, True, False]]*2)
        self.assertIsNone(v["prediction"][2])
        self.assertEqual(v["b33"][3].tolist(), [[False, True, True], [False]*3])
        m = score.confusion(v["b33"][2], np.array([1, 3]), {})
        self.assertEqual([x["correct"] for x in m], [0, 1, 0, 1])
        z = score.confusion(np.eye(3)[[1, 2]], np.array([1, 2]), {})
        self.assertEqual([x["correct"] for x in z], [0, 1, 1])

    def test_nine_state_definition_and_matched_census(self):
        rows = [dict(layout=i, variant=k, rows=[{"target": k.find(q)+1 if q in k else 3}
                                                for q in "UV"]) for i in score.LAYOUTS for k in STATES]
        self.assertEqual(len(rows), 216)
        self.assertEqual(len(LENGTHS), 3)
        obs = np.array([r["target"] for x in rows for r in x["rows"]])
        perfect = (obs[:, None] == np.arange(3)).astype(float).reshape(-1)
        data = {k: perfect.copy() for k in score.METHODS}
        for key in ("action", "current"):
            data[key][:] = 0.
        # Remove the qq positive for only the first path. The six-state test misses it.
        data["offset_c"][1] = 0.
        z = np.zeros((len(perfect), 27))
        phase = {"target": z, **{k+"_"+t: z for k in ("b33", "vae")
                                for t in ("c", "reverse", "shift")}}
        table = score.synth("warp", rows, data, phase, {"base": perfect},
                            np.zeros((13, len(perfect), 3)))
        pairs = [r for r in table["pairs"] if r["method"] == "offset_c"]
        self.assertEqual(len(pairs), 48)
        self.assertEqual(sum(r["double"] for r in pairs), 48)
        self.assertEqual(sum(r["nine"] for r in pairs), 47)
        self.assertEqual(sum(r["margin"] for r in pairs), 48.)
        self.assertEqual(sum(r["harm_b33"] for r in table["rates"]
                             if r["method"] == "offset_c"), 2)

    def test_eligibility_requires_all_prespecified_conditions(self):
        t = dict(intervals=[dict(panel="warp", left="offset_c", right=k, metric=metric, lo=.01)
                            for k in ("b33", "offset_g", *score.MISALIGN)
                            for metric in ("double", "margin")],
                 equivalence=[dict(panel="warp", equivalent=False, control=k)
                              for k in ("reverse", "shift", "frozen_reverse", "frozen_shift")],
                 pairs=[], events=[], rates=[], ue_by_map=[])
        for name in ("b33", "offset_c"):
            for p in score.PANELS:
                i = dict(method=name, panel=p)
                t["pairs"].append(dict(**i, nine=48))
                t["events"].append(dict(**i, correct=432))
                t["rates"].extend(dict(**i, end_m=end, false_safe=0, false_block=0)
                                  for end in LENGTHS)
            t["ue_by_map"].extend(dict(method=name, family=case, label="body", end_m=end,
                                       false_safe=0, false_block=0) for case in ("A", "D2")
                                  for end in (.46, .92))
        self.assertTrue(score.verdict(t)["eligible"])
        for key, field, v in (("equivalence", "equivalent", True), ("intervals", "lo", 0.),
                              ("ue_by_map", "false_block", 1), ("pairs", "nine", 47),
                              ("events", "correct", 431), ("rates", "false_safe", 1)):
            alt = deepcopy(t)
            alt[key][-1][field] = v
            self.assertFalse(score.verdict(alt)["eligible"])
