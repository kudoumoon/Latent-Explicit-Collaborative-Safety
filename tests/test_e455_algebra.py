import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit

from experiments.E4_53_segment.kernel import fit, kernel, normalized
from experiments.E4_54_phase.reader import decode_phase
from experiments.E4_55_evidence import algebra as a
from experiments.E4_55_evidence.reader import Readout, PRIMARY, CONTROLS, arrays, selected, sha


class AlgebraTests(unittest.TestCase):
    def test_auxiliary_array_cannot_be_deserialized_in_primary_pass(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"test.npz"
            np.savez(file, action=[1], support=[1], b33=[1], b33_bank=[1],
                     vae=np.array([object()]), vae_bank=[1])
            entries = [(Path(tmp), "test", [sha(file)])]
            self.assertEqual(set(selected(entries, False)[0]), {"action", "support", "b33", "b33_bank"})
            with self.assertRaises(ValueError):
                selected(entries, True)

    def test_standalone_control_file_to_decoder(self):
        for s in (2, 3):
            data = dict(vae=self.r.normal(size=(2, s, 384)),
                        vae_bank=self.r.normal(size=(2, s, 3, 3, 4, 32)))
            with TemporaryDirectory() as tmp:
                file = Path(tmp)/"test.npz"
                np.savez(file, action=[1], support=[1], b33=[1], b33_bank=[1], **data)
                ctrl = selected([(Path(tmp), "test", [sha(file)])], True)
                self.assertEqual(set(ctrl[0]), set(data))
                take = np.arange(2*s)[::-1]
                m, z = arrays(ctrl, "vae", self.r.normal(size=(32, 12)), take)
                np.testing.assert_array_equal(m, data["vae"].reshape(2*s, -1)[take])
                self.assertEqual(z["c"].shape, (2*s, 27))

    def setUp(self):
        self.r = np.random.default_rng(455)
        self.x = self.r.normal(size=(25, 8))
        self.n = 16
        self.y = np.arange(16) % 2

    def test_rectangular_matches_original(self):
        train = np.arange(self.n)
        expected = kernel(normalized(self.x @ self.x.T, train), train)
        h, d, m, rms = a.linear(self.x, self.n)
        np.testing.assert_allclose(1+a.radial(h, d), expected, atol=1e-13)
        k, diag, params = a.increment(self.x, self.n)
        w = np.eye(len(h))
        w[:, :self.n] -= 1/self.n
        x = (self.x-m)/rms
        full = x @ x.T
        delta = x[:, None]-x
        full = .125*(full+np.exp(-.5*(delta**2).sum(-1)))
        direct = w @ full @ w.T
        np.testing.assert_allclose(direct[:, :self.n], k, atol=1e-13)
        np.testing.assert_allclose(np.diag(direct), diag, atol=1e-13)
        changed = self.x.copy()
        changed[self.n:] *= 37
        other, _, scale = a.increment(changed, self.n)
        for key in params:
            np.testing.assert_array_equal(params[key], scale[key])
        np.testing.assert_array_equal(k[:self.n], other[:self.n])
        with self.assertRaises(ValueError):
            a.increment(np.ones_like(self.x), self.n)

    def test_offset_stationary_identity_and_equivalence(self):
        k, d, _ = a.increment(self.x, self.n)
        ref = k[:self.n]
        b = self.x[:self.n, 0]
        alpha, _ = a.fit_increment(ref, self.y, b)
        grad = alpha+expit(b+ref @ alpha+1e-9*alpha)-self.y
        self.assertLess(float(np.linalg.norm(ref @ grad)), 2e-5)
        np.testing.assert_array_equal(a.join_logits(b, np.zeros_like(b)), b)
        other, diag, _ = a.increment(self.x[:, ::-1], self.n)
        self.assertTrue(a.equivalence(other, diag, k, d, slice(16, 25))["equivalent"])
        diag[-1] += .1
        self.assertFalse(a.equivalence(other, diag, k, d, slice(16, 25))["equivalent"])
        effects = a.algebra(k, alpha, other+.13, alpha+1.5)
        np.testing.assert_allclose(effects["kernel"]+effects["coefficient"],
                                   (other+.13) @ (alpha+1.5)-k @ alpha, atol=1e-12)

    def test_phase_and_covariance(self):
        bank = self.r.normal(size=(2, 3, 3, 3, 4, 9))
        weight = self.r.normal(size=(9, 12))
        old, z = decode_phase(bank, weight), a.phase(bank, weight)
        for name, key in (("align", "a"), ("mean", "g"), ("reverse", "r")):
            np.testing.assert_array_equal(z[key], old[name])
        expected = sum(bank[..., i, :] @ weight.reshape(9, 4, 3)[:, (i+1) % 4]
                       for i in range(4))/4
        np.testing.assert_allclose(expected.reshape(6, -1)-z["g"], z["shift"], atol=1e-12)
        v = a.variance(z["a"], z["g"], z["c"])
        self.assertAlmostEqual(v["g"]+v["c"]+v["cross"], 1.)

    def test_complete_model_and_frozen_substitutions(self):
        n, x = self.n, self.x
        m = Readout(self.y, {"warp": slice(n, len(x))}, x)
        b = self.r.normal(size=x.shape)
        vae = self.r.normal(size=x.shape)
        z = {k: self.r.normal(size=(len(x), 27)) for k in ("g", "c", "reverse", "shift")}
        z.update(a=z["g"]+z["c"], r=z["g"]+z["reverse"])
        ctrl = {k: self.r.normal(size=(25, 36)) for k in ("current", "rgb", "rgb_exact")}
        ctrl["p"] = expit(x[:, 0])
        old = {}

        def gram(v):
            return normalized(v @ v.T, np.arange(n))

        def record(name, g):
            k = kernel(g, np.arange(n))[:n]
            old["gram_"+name] = k
            old["alpha_"+name] = fit(k, self.y)[0]

        act = gram(x)
        record("action", act)
        for key, v in {"b33": b, "vae": vae, **ctrl}.items():
            if key != "p":
                record(key, .5*(act+gram(v)))
        for tag, k in (("align", "a"), ("mean", "g"), ("reverse", "r")):
            record("b33_"+tag, .5*act+.25*(gram(b)+gram(z[k])))
        record("vae_align", .5*act+.25*(gram(vae)+gram(z["a"])))
        m.primary(b, z, old)
        self.assertEqual(set(m.values), set(PRIMARY))
        for tag in ("shift", "reverse"):
            other = np.concatenate([z["c"][:n], z[tag][n:]])
            frozen = a.increment(other, n)[0][n:]
            np.testing.assert_allclose(m.values["frozen_"+tag],
                                       expit(m.raw["b33"][n:]+frozen @ m.files["alpha_offset_c"]))
        m.values.clear()
        m.controls(vae, z, ctrl, old)
        self.assertEqual(set(m.values), set(CONTROLS))
