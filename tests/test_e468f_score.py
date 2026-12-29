import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68F_relations import score


def bank():
    a = np.zeros((34, 3))
    a[0, 0] = .5
    a[2::2, 0] = np.arange(1, 17) / 10
    a[3::2, 1] = -a[2::2, 0]
    return np.repeat(a[None], 39, axis=0)


class Score(unittest.TestCase):
    def test_equal_length_alt_excludes_original_stop_and_duplicate_endpoint(self):
        a = bank()[0]
        self.assertEqual(len(score.equal_alt(a)), 16)
        a[2, 0] += .9e-6
        a[4, 0] -= 1.1e-6
        a[6] = a[7]
        self.assertEqual(score.equal_alt(a)[:2].tolist(), [[2, 3], [8, 9]])

    def test_global_shift_cancels_and_did_tracks_sign_for_either_alt(self):
        y = np.zeros((3, 34), bool)
        y[0, [0, 3, 4]] = True
        y[:, 5] = True
        contact = np.zeros_like(y)
        contact[1, 3] = True
        p = np.broadcast_to([[.75], [.25], [.25]], y.shape).copy()
        report = score.comparisons(bank()[:3], y, contact, p)
        self.assertEqual(report['swap']['win'], 6)  # includes the original
        self.assertEqual(report['alt']['tie'], 3)
        self.assertEqual(report['did']['tie'], 4)
        self.assertEqual(report['did_free']['n'], 1)  # excludes legal contact
        self.assertEqual(report['did_block']['n'], 2)
        p[0, 3] += .125
        p[0, 4] -= .125
        report = score.comparisons(bank()[:3], y, contact, p)
        self.assertEqual(report['did_free']['margin'], .125)
        self.assertEqual(report['did_block']['margin'], -.125)
        self.assertEqual(report['did']['margin'], 0)
        self.assertEqual(report['did']['win'], 2)
        self.assertEqual(report['did']['loss'], 2)
        y[1:, 2] = True  # simultaneous reversal has no stable control
        report = score.comparisons(bank()[:3], y, contact, p)
        self.assertEqual(report['did']['n'], 2)
        self.assertIsNone(report['did_free']['margin'])
        self.assertEqual(report['alt_free']['n'] + 1, report['alt']['n'])

    def test_logit_did_exposes_sigmoid_artifact_and_saturated_quartets(self):
        y = np.zeros((3, 34), bool)
        y[0, 2] = True
        logits = np.zeros_like(y, float)
        logits[:, 3] = 5.
        logits[0] += .75
        p = 1./(1. + np.exp(-logits))
        r = score.comparisons(bank()[:3], y, np.zeros_like(y), p)
        self.assertGreater(r['did']['margin'], .1)
        self.assertAlmostEqual(r['logit']['did']['margin'], 0., places=11)
        p[2, 3] = 1.
        r = score.comparisons(bank()[:3], y, np.zeros_like(y), p)
        self.assertEqual(r['did']['n'], 2)
        self.assertEqual(r['logit']['saturated'], 1)
        self.assertEqual(r['logit']['did']['saturated'], 1)
        self.assertEqual(r['logit']['did']['n'], 1)
        p[0, 2] = 0.
        r = score.comparisons(bank()[:3], y, np.zeros_like(y), p)
        self.assertEqual(r['logit']['did']['total'], 2)
        self.assertEqual(r['logit']['did']['saturated'], 2)
        self.assertIsNone(r['logit']['did']['margin'])

    @patch.object(score, 'SHAPE', (3, 4))
    def test_full_grid_frame_match_rerank_unknown_and_contact(self):
        y = np.zeros((3, 4), bool)
        y[0] = True
        contact = np.zeros_like(y)
        contact[1, 1] = True
        z = dict(y=y, contact=contact, gap=np.zeros(y.shape),
                 source=np.array([[0, 0, 24, 3], [0, 1, 47, 3]]),
                 static=np.array([[0, 2, 48, 3]]),
                 future=np.array([[0, 3, 48, 3, 1], [1, 1, 48, 9, 0]]))
        truth = score.labels(z)
        site = np.zeros((*y.shape, 5, 30, 52))
        site[:, :, :, 0, 3] = [1, 2, 0, 0, 3]
        # First slot at 48 points to the wrong frame for active dispatch 0.
        p = np.zeros(y.shape)
        p[0, 2] = p[1, 1] = .5
        picks, point = score.nominations(dict(risk=p, site=site, point=site[:, :, 2]))
        self.assertEqual(picks['future'][0, 0].tolist(), [0, 1, 2, 3])
        c = score.cases(truth, picks, point)
        result = score.aggregate(bank()[:3, :4], c)
        self.assertEqual(result['risk']['false_contact'], 1)
        self.assertEqual(result['risk']['false_free'], 0)
        self.assertEqual(result['risk']['missed'], 3)
        self.assertEqual(result['risk']['missed_missing'], 1)
        full = result['local']['full']
        self.assertEqual(full['active'], dict(available49=2, n=1, hit1=0, hit4=1,
                                              joint1=0, joint4=0))
        self.assertEqual(full['static']['joint1'], 1)
        self.assertEqual(result['local']['pre48']['active']['hit1'], 1)
        self.assertEqual(result['local']['pre48']['static']['n'], 0)
        future = result['future']
        self.assertEqual((future['known'], future['known1'], future['known4']), (2, 0, 1))
        self.assertEqual((future['positive_actions'], future['hit1'], future['hit4']), (1, 0, 1))
        self.assertEqual(future['brier'], .25)
        for bad in [dict(future=np.array([[0, 3, 47, 3, 1]])),
                    dict(source=np.array([[0, 1, 48, -1]])),
                    dict(static=np.array([[0, 0, 48, 11]]))]:
            with self.assertRaises(ValueError):
                score.labels(dict(z, **bad))
        site[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score.nominations(dict(risk=p, site=site, point=site[:, :, 2]))

    def test_two_methods_private_trace_denominators_and_exclusive_files(self):
        # Synthetic 45 flipping triplets, 9 with two positives, and 97 always positive.
        y = np.zeros((13, 34, 3), bool)
        t = y.reshape(-1, 3)
        t[:45, 0] = True
        t[:9, 1] = True
        t[45:142] = True
        y = y.transpose(0, 2, 1).reshape(39, 34)
        contact = np.zeros_like(y)
        contact[-1, -4:] = True
        src = np.column_stack((*np.where(y), np.zeros((345, 2), int)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'scores'
            public, targets, pred = (root/(s+'.npz') for s in ('public', 'targets', 'pred'))
            np.savez(public, action=bank())
            np.savez(targets, y=y, contact=contact, gap=np.zeros(y.shape),
                     source=src[:79], static=src[79:107], future=np.empty((0, 5), int))
            site = np.zeros((39, 34, 5, 30, 52), np.int8)
            shifted = site.copy()
            shifted[:, :, 4, 0, 2] = 3
            np.savez(pred, risk=y.astype(float), site=site, point=site[:, :, 0],
                     displaced=(~y).astype(float), displaced_site=shifted,
                     alternate=y.astype(float), alternate_site=site)
            with self.assertRaises(ValueError):
                score.main(out, public, targets, 'a', pred, 'a', pred)
            score.main(out, public, targets, 'a', pred, 'b', pred)
            data = json.loads((out/'summary.json').read_bytes())
            self.assertEqual(data['methods']['a'], data['methods']['b'])
            a = data['methods']['a']
            self.assertEqual(a['all']['swap']['win'], 90)
            self.assertEqual(a['macro']['risk']['brier'], 0)
            self.assertEqual(a['macro']['swap']['parents'], 2)
            self.assertIsNone(a['macro']['future']['hit1'])
            self.assertEqual(len(a['parents']), 13)
            alt = a['interventions']['alternate']['all']
            self.assertEqual(alt['change']['mae'], 0)
            self.assertNotIn('future', alt)
            shifted = a['interventions']['displaced']['all']
            self.assertEqual(shifted['change']['alert_flips'], 1326)
            self.assertEqual(shifted['change']['new_miss'], 345)
            self.assertEqual(shifted['change']['site_top1_flips'], 1326)
            self.assertEqual(shifted['change']['pre48_top1_flips'], 0)
            self.assertEqual(shifted['local']['full']['any']['hit1'], 0)
            self.assertEqual(shifted['local']['pre48']['any']['hit1'], 107)
            path = out/'private.csv'
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            with path.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2 * 3 * 39 * 34)
            with self.assertRaises(FileExistsError):
                score.main(out, public, targets, 'b', pred)
            self.assertEqual(data['private_sha256'], score.digest(path))


if __name__ == '__main__':
    unittest.main()
