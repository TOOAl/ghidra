import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.scope_conflict_review import review_scope_prediction


class ScopeReviewTests(unittest.TestCase):
    def test_observed_three_frozen_predictions(self):
        cases = [
            ('오래된 지도는 여행자의 길 찾기에 도움이 되었다.', 'conditional', 'conflict_under_template'),
            ('도서관의 안내문을 도왔다고 말한 사람은 없었다.', 'affirmed', 'unsupported_label_set'),
            ('그가 도왔다면 마을의 다리는 더 빨리 완성되었을 것이다.', 'conditional', 'compatible_under_template')]
        for text, predicted, expected in cases:
            with self.subTest(text=text):
                out = review_scope_prediction(text, predicted)
                self.assertEqual(out['decision'], expected)
                self.assertFalse(out['correctness_verified'])

    def test_help_negation_is_not_quoted_report_negation(self):
        self.assertEqual(review_scope_prediction('지도가 길 찾기에 도움이 되지 않았다.', 'denied')['decision'],
                         'compatible_under_template')
        self.assertEqual(review_scope_prediction('지도가 길 찾기에 도움이 되지 않았다.', 'affirmed')['decision'],
                         'conflict_under_template')
        self.assertEqual(review_scope_prediction('그가 도왔다고 말한 사람은 없었다.', 'denied')['decision'],
                         'unsupported_label_set')

    def test_complex_sentence_is_not_force_scored(self):
        r = review_scope_prediction('도왔다고 한다면 완성되었을 것이다.', 'conditional')
        self.assertEqual(r['decision'], 'need_review')


if __name__ == '__main__':
    unittest.main()
