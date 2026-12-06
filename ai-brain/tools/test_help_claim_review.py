import hashlib
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_claim_review import review_role_claims


def claim(text, role, phrase, head, evidence, source_id='worker-A'):
    a = text.index(phrase)
    h = a + phrase.index(head)
    e = text.index(evidence)
    return dict(source_sha256=hashlib.sha256(text.encode()).hexdigest(), role=role,
                span=[a, a+len(phrase)], head_span=[h, h+len(head)],
                evidence_span=[e, e+len(evidence)], source_id=source_id)


class ReviewTests(unittest.TestCase):
    def test_valid_anchors_remain_unverified(self):
        text = '고구려의 정책이 많은 도움이 되었다'
        result = review_role_claims(text, [claim(text, 'helper', '고구려의 정책', '정책', '도움이 되었다')])
        self.assertEqual(result['claims'][0]['head'], '정책')
        self.assertEqual(result['status'], 'unverified_proposal')
        self.assertFalse(result['semantic_entailment_verified'])

    def test_conflicting_workers_need_reassessment(self):
        text = '그는 정책을 도왔다'
        result = review_role_claims(text, [claim(text, 'helper', '그', '그', '도왔다'),
                                           claim(text, 'helper', '정책', '정책', '도왔다', 'worker-B')])
        self.assertEqual(result['status'], 'needs_reassessment')
        self.assertEqual(result['conflicting_roles'], ['helper'])

    def test_stale_source_and_fabricated_spans_rejected(self):
        text = '그는 정책을 도왔다'
        c = claim(text, 'helper', '그', '그', '도왔다')
        with self.assertRaisesRegex(ValueError, 'different source'):
            review_role_claims('그는 정책을 돕지 않았다', [c])
        c['head_span'] = [50, 52]
        with self.assertRaises(ValueError):
            review_role_claims(text, [c])


if __name__ == '__main__':
    unittest.main()
