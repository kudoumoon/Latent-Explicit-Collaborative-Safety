import unittest
from experiments.E2_11_management.account import classify, decision, index


class AccountingTests(unittest.TestCase):
    def test_contact_and_missing(self):
        self.assertEqual(classify(-.001), "CONTACT")
        r = dict(physical="CONTACT", required="2", missing="1", index_hits="0")
        self.assertEqual(decision(r, r), "UNKNOWN")
        self.assertEqual(decision(dict(r, physical="PENETRATION"), r), "REJECT")

    def test_old_missing_witness_is_not_crossed(self):
        r = dict(physical="", gap="", required="2", missing="0", index_hits="0")
        self.assertEqual(decision(r, r), "PASS")
        with self.assertRaises(ValueError):
            decision(r, r.copy())

    def test_duplicate(self):
        row = dict(panel="arms", arm="base", seed="1")
        with self.assertRaises(ValueError):
            index([row, row], ["seed"])
