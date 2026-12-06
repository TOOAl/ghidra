import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare_v5_snapshots_on_probe import ROOT,compare


class LocalSnapshotComparisonTests(unittest.TestCase):
    def test_exposed_probe_cannot_qualify_for_promotion(self):
        if not (ROOT/'state/language_understanding/help_role_token_v5_run01/V5-Role_final.npz').is_file():
            self.skipTest('optional local V5 snapshots unavailable')
        result=compare()
        self.assertFalse(result['promotion_eligible'])
        self.assertEqual(result['arms']['V5-Role']['updates'],result['arms']['V5-Joint']['updates'])
        self.assertEqual(result['arms']['V5-Role']['exposures'],result['arms']['V5-Joint']['exposures'])
        self.assertEqual(result['arms']['V5-Role']['strict_author_label_audit']['wrong_among_answered'],3)
        self.assertEqual(result['arms']['V5-Joint']['strict_author_label_audit']['wrong_among_answered'],3)
        diagnostic=compare(manifest_name='language_forge_counterfactual_dev_20261108.json')
        for arm in ('V5-Role','V5-Joint'):
            self.assertEqual(diagnostic['arms'][arm]['null_role_outputs'],2)
            self.assertFalse(diagnostic['arms'][arm]['null_is_calibrated_abstention'])
            self.assertEqual(diagnostic['arms'][arm]['strict_author_label_audit']['wrong_among_answered'],4)


if __name__=='__main__':unittest.main()
