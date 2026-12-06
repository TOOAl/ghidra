import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.meaning_unit_record import validate_meaning_units


def unit(text, phrase, head, role='helper', kind='policy'):
    a = text.index(phrase)
    h = a + phrase.index(head)
    return dict(role=role, start=a, end=a+len(phrase), head_start=h,
                head_end=h+len(head), kind=kind)


class MeaningUnitTests(unittest.TestCase):
    def test_same_words_different_roles_are_recorded_not_inferred(self):
        s = '고구려의 정책이 많은 도움이 되었다'
        t = '고구려의 정책을 도왔다'
        first = validate_meaning_units(s, [unit(s, '고구려의 정책', '정책')])
        second = validate_meaning_units(t, [unit(t, '고구려의 정책', '정책', 'direct_target')])
        self.assertEqual('고구려의 정책', first['units'][0]['surface'])
        self.assertEqual('정책', first['units'][0]['head'])
        self.assertEqual('helper', first['units'][0]['role'])
        self.assertEqual('direct_target', second['units'][0]['role'])
        self.assertFalse(first['semantic_roles_verified'])

    def test_head_must_be_inside_span(self):
        s = '고구려의 정책이 도움이 되었다'
        u = unit(s, '고구려의 정책', '정책')
        u['head_start'] = len(s)
        with self.assertRaises(ValueError):
            validate_meaning_units(s, [u])

    def test_bool_and_invented_ranges_rejected(self):
        s = '정책이 도움이 되었다'
        u = unit(s, '정책', '정책')
        u['start'] = False
        with self.assertRaises(ValueError):
            validate_meaning_units(s, [u])
        u = unit(s, '정책', '정책')
        u['end'] = len(s)+1
        with self.assertRaises(ValueError):
            validate_meaning_units(s, [u])


if __name__ == '__main__':
    unittest.main()
