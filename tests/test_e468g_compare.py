from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.E4_68G_relations import compare as c


ARCHIVE = Path(__file__).resolve().parents[1]/'docs/goal/E4_68F/results'


class TestComparison(unittest.TestCase):
    def test_omissions_count_strict_reversals_separately_from_ties(self):
        other = [.5]*13
        report = c.sensitivity([.25]+[.515625]*12, other)
        self.assertLess(report['delta'], 0)
        self.assertEqual((report['lower'], report['higher']), (1, 12))
        self.assertEqual(report['reversed_omissions'], [1])
        self.assertEqual(report['maximum'], .015625)
        report = c.sensitivity([.25]+[.5]*12, other)
        self.assertEqual((report['reversals'], report['tied_omissions']), (0, [1]))
        report = c.sensitivity([.25, .75]+[.5]*11, other)
        self.assertEqual((report['tied'], report['delta'], report['reversals']), (11, 0., 0))
        with self.assertRaises(ValueError):
            c.sensitivity(other, other[:-1])

    def test_incomplete_seeds_cannot_be_paired_by_rank(self):
        for suffix in c.SUFFIXES:
            with self.assertRaises(ValueError):
                c.complete(['early'+s for s in c.SUFFIXES if s != suffix])
        self.assertEqual(c.complete(['sweep_noaux'+s for s in c.SUFFIXES]), ['sweep_noaux'])

    def test_archive_integrity_checks(self):
        row = json.loads((ARCHIVE/'f68score1.json').read_bytes())['methods']['future']
        for key in ('brier', 'missed'):
            bad = deepcopy(row)
            bad['parents']['01']['risk'][key] += 1
            with self.assertRaises(ValueError):
                c.summarize(bad)
        row['all']['alt']['tie'] += 1
        with self.assertRaises(ValueError):
            c.summarize(row)

    def test_public_archives_and_synthetic_g_namespace(self):
        # Rename two F arms only inside a temporary test fixture. No prediction changes.
        doc = json.loads((ARCHIVE/'f68score1.json').read_bytes())
        doc['private_sha256'] = '0'*64
        doc['methods'] = {alias+s: doc['methods'][source+s] for s in c.SUFFIXES
                          for alias, source in [('early', 'anchor'), ('depth', 'global')]}
        files = [ARCHIVE/f'f68score{i}.json' for i in (0, 1, 3)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'summary.json').write_text(json.dumps(doc))
            c.main(folder, ARCHIVE/'f68min1.json', *files, folder)
            result = json.loads((folder/'done.json').read_text())
            doc['targets'] = 'mismatch'
            (folder/'summary.json').write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                c.compare(ARCHIVE/'f68min1.json', folder)
        methods = result['methods']
        self.assertEqual(methods['raw']['swap']['tie'], 90)
        self.assertNotIn('active', methods['raw'])
        self.assertEqual(methods['F.future']['active']['hit4'], 39)
        self.assertEqual(methods['F.future']['sync']['hit4'], 72)
        for s in c.SUFFIXES:
            primary = methods['G.early'+s]
            pairs = result['vs_early']['G.early'+s]
            self.assertIn('raw', pairs)
            self.assertIn('G.depth'+s, pairs)
            self.assertIn('F.depth'+s, pairs)
            self.assertIn('F.sweep'+s, pairs)
            self.assertEqual(pairs['F.anchor'+s]['tied'], 13)
            self.assertEqual(set(primary['attribution']), {'without', 'mean_action', 'mean_history'})
            self.assertAlmostEqual(pairs['raw']['delta'],
                                   primary['risk']['brier']-methods['raw']['risk']['brier'])
            self.assertEqual(len(pairs['F.signed'+s]['leave_one_out']), 13)
