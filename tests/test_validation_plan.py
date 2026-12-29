"""Planning arithmetic, based on synthetic identifiers only."""
import unittest

from scripts.plan_validation import COUNTS, census, hy_blocks, plan


class ValidationPlanning(unittest.TestCase):
    def test_cluster_and_route_counts(self):
        self.assertEqual([hy_blocks(120, n) for n in (0, 1, 2, 5, 10)], [8]*5)
        self.assertEqual(hy_blocks(16, 1), 1)
        self.assertEqual(hy_blocks(16, 0), 2)
        self.assertIsNone(plan(4, 1)["gpu_hours"])
        one, three = plan(4, 1), plan(4, 3, 2)
        self.assertEqual((one["rollouts"], one["padded_blocks"]), (600, 4800))
        self.assertEqual(three["ordinary_denoising_steps"], 57600)
        self.assertEqual(three["gpu_hours"], 1.)
        for key in ("distinct_routes", "grouped_scenes"):
            self.assertEqual(one[key], three[key])
        self.assertEqual(one["uncompressed_rgb8_gib"]*2**30, 600*121*480*832*3)
        with self.assertRaises(ValueError):
            plan(0, 1)
        with self.assertRaises(ValueError):
            plan(4, 3, float("nan"))

    def test_overlap_and_errors(self):
        ids = dict(scenes_train={f"tr{i}" for i in range(44)},
                   scenes_val={f"va{i}" for i in range(8)},
                   scenes_benchmark={str(i) for i in range(33)},
                   task1_routes={f"{i%32}__obs{i}" for i in range(100)},
                   task2_open_routes={f"{19+i%14}__free{i}" for i in range(50)},
                   task3_dynamic_images={f"d{i}" for i in range(50)},
                   task3_static_images={f"s{i}" for i in range(81)})
        ids["task2_routes"] = ids["task1_routes"].copy()
        self.assertEqual(census(ids), COUNTS)
        ids["task2_routes"].pop()
        with self.assertRaisesRegex(ValueError, "route overlap"):
            census(ids)
        ids["scenes_val"].add("tr2")
        with self.assertRaisesRegex(ValueError, "split overlap"):
            census(ids)
