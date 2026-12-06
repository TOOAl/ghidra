import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.typed_role_presentation import present_role_candidate


class PresentationTests(unittest.TestCase):
    def test_role_candidate_does_not_claim_personhood(self):
        text = '마을은 다리를 도왔다.'
        for role, word in (('helper', '마을'), ('recipient', '다리')):
            a = text.index(word)
            out = present_role_candidate(text, {'span': [a, a+len(word)]}, role)
            self.assertEqual(out['status'], 'provisional_expression')
            self.assertEqual(out['type'], 'unknown')
            self.assertFalse(out['person_answer_allowed'])
            self.assertFalse(out['role_verified'])

    def test_partial_word_and_person_context(self):
        text = '민수가 지수를 도왔다.'
        self.assertEqual(present_role_candidate(text, {'span': [1, 2]}, 'helper')['status'], 'withhold')
        named = '계유정난이라는 사람이 도왔다.'
        # Explicit contextual apposition allows a candidate despite the ordinary
        # suffix guard, but cannot certify the helper role or real-world identity.
        out = present_role_candidate(named, {'span': [0, 4]}, 'helper')
        self.assertEqual(out['status'], 'provisional_expression')
        self.assertEqual(out['type'], 'context_calls_person')
        self.assertFalse(out['role_verified'])
        self.assertFalse(out['person_answer_allowed'])


if __name__ == '__main__':
    unittest.main()
