"""Synthetic snapshots on disposable Git fixtures only."""
import json
import unittest

from scripts import e19_gate as base, e206_gate, e206spare_gate

if __package__:
    from . import test_e19_gate as fixtures
else:
    import test_e19_gate as fixtures


class E206Gates(unittest.TestCase):
    def fixture(self,gate,scope):
        c = fixtures.AdmissionTests()
        self.addCleanup(c.doCleanups)
        c.setUp()
        config = json.dumps(dict(id=gate.EXPERIMENT_ID)).encode()
        del c.files['code/'+c.source], c.files[base.DESIGN_REVIEW]
        c.design.update(experiment_id=gate.EXPERIMENT_ID,config_hash=base.sha(config))
        c.files[gate.DESIGN_REVIEW] = c.design
        c.files['checks.json'].update(zip(('n_rows','n_episodes','frames'),scope))
        c.files['config.json'] = config
        claim, = gate.CLAIMS
        c.files['metrics.json']['hypotheses'] = {claim:{'outcome':'SUPPORTED'}}
        for name in gate.SOURCES | {'code/'+gate.EXPERIMENT+'/run.py'}:
            value = config if name==gate.CONFIG else b'# fixture'
            fixtures.write(c.root/name[5:],value)
            c.files[name]=value
        fixtures.write(c.root/gate.EXPERIMENT/'design.md',c.files['design.md'])
        fixtures.write(c.root/gate.EXPERIMENT/'preflight/v1.json',c.design)
        base.git(c.root,'add','experiments','src')
        base.git(c.root,'-c','user.name=fixture','-c','user.email=test@example.invalid',
                 '-c','commit.gpgsign=false','commit','-qm','e206 fixture')
        c.identity.update(experiment_id=gate.EXPERIMENT_ID,
                          reviewed_commit=base.git(c.root,'rev-parse','HEAD').decode().strip())
        c.review.update(c.identity,supported_claims=[claim])
        c.seal()
        return c,claim

    def test_profiles(self):
        for gate,scope in [(e206_gate,(81120,240,3840)),(e206spare_gate,(23400,600,9600))]:
            with self.subTest(profile=gate.EXPERIMENT_ID):
                c,claim = self.fixture(gate,scope)
                self.assertEqual(gate.check(c.run,c.pins,claim,c.root)['status'],'PASS')
                self.assertNotIn(gate.EXPERIMENT_ID,base.PROFILES)
                c.files['metrics.json']['hypotheses'][claim]['outcome']='REFUTED'
                c.review['supported_claims']=[]
                c.seal()
                self.assertEqual(gate.check(c.run,c.pins,claim,c.root)['status'],'HOLD')
                self.assertEqual(gate.check(c.run,c.pins,None,c.root)['status'],'PASS')
                (c.run/'results.csv').write_text('modified')
                with self.assertRaises(ValueError):
                    gate.check(c.run,c.pins,None,c.root)
