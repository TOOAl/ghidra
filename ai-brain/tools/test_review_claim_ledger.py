import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_review_claim_ledger import check_ledger

SOURCE = Path(__file__).resolve().parents[1] / 'research/role_span_review/CLAIM_LEDGER_THREE_SENTENCES.json'


class LedgerTests(unittest.TestCase):
    def test_real_development_ledger_not_truth(self):
        result = check_ledger(SOURCE)
        self.assertEqual((result['cases'], result['answer_blocks']), (3, 6))
        self.assertFalse(result['interpretation_verified'])

    def test_fabricated_surface_rejected(self):
        data = json.loads(SOURCE.read_text())
        data['sentences'][2]['claims'][1]['outcome_goal_surface'] = '문장에 없는 대상'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ledger.json'
            path.write_text(json.dumps(data, ensure_ascii=False))
            with self.assertRaisesRegex(ValueError, 'not found'):
                check_ledger(path)

    def test_gold_relabel_rejected(self):
        data = json.loads(SOURCE.read_text())
        data['purpose'] = 'independent_gold'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ledger.json'
            path.write_text(json.dumps(data, ensure_ascii=False))
            with self.assertRaisesRegex(ValueError, 'gold'):
                check_ledger(path)


if __name__ == '__main__':
    unittest.main()
