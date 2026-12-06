import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.self_evolving_forge import SelfEvolvingForge


class GuidanceSnapshotTests(unittest.TestCase):
    def test_code_forge_exposes_language_contract_as_read_only_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            status=SelfEvolvingForge(Path(tmp)).snapshot()['language_weight_acceptance']
            self.assertEqual(status['contract'],'evaluation/language_forge_acceptance_v2.json')
            self.assertFalse(status['may_install_weights'])
            self.assertIn('not_connected',status['status'])


if __name__=='__main__':unittest.main()
