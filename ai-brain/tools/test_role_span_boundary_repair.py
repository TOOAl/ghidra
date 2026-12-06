#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.role_span_boundary_repair import repair_one_character_person_fragment


class RoleSpanBoundaryRepairTests(unittest.TestCase):
    def test_repairs_observed_right_and_left_clipped_name_fragments(self):
        self.assertEqual(repair_one_character_person_fragment('보라는 다희에게 도움을 받았다.', [1, 2]), (0, 2))
        self.assertEqual(repair_one_character_person_fragment('하루를 재우가 돕지 않았다.', [0, 1]), (0, 2))
        self.assertEqual(repair_one_character_person_fragment('다희는 보라에게 도움을 받았다.', [1, 2]), (0, 2))

    def test_does_not_change_full_spans_or_noninitial_mentions(self):
        self.assertIsNone(repair_one_character_person_fragment('보라는 다희에게 도움을 받았다.', [0, 2]))
        self.assertIsNone(repair_one_character_person_fragment('나는 보라를 도왔다.', [3, 4]))

    def test_ambiguous_or_nonparticle_context_is_left_untouched(self):
        self.assertIsNone(repair_one_character_person_fragment('보라라는 이름이다.', [1, 2]))
        self.assertIsNone(repair_one_character_person_fragment('탕웨이.', [2, 3]))
        self.assertIsNone(repair_one_character_person_fragment('존 메이어는 공연했다.', [3, 4]))

    def test_invalid_spans_are_rejected(self):
        for span in (None, [0, 0], [0, 2], [-1, 0], [99, 100], ['0', '1']):
            self.assertIsNone(repair_one_character_person_fragment('보라는 문장이다.', span))


if __name__ == '__main__':
    unittest.main()
