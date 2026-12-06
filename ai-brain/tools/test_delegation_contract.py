import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.delegation_contract import DelegationContract, check_review_contract


class ContractTests(unittest.TestCase):
    def contract(self):
        return DelegationContract('도움 표현을 해석', '문장 하나',
            ('helper', 'direct_target', 'beneficiary'),
            ('도왔다의 행위자', '도왔다가 직접 향하는 정책·행위·목표 또는 대상',
             '직접 대상과 별도로 이익을 얻은 사람/집단; 불명확하면 모호'),
            '문장 안에 없음', '모호', '각 필드 별도 평가; 불명확은 채점 보류', '확인 대기')

    def test_freeze_and_shape_only(self):
        c = self.contract()
        result = check_review_contract(c, c.fingerprint,
            dict(helper='그', direct_target='쇄국정책', beneficiary='흥선 대원군'))
        self.assertTrue(result['structure_verified'])
        self.assertFalse(result['semantics_verified'])
        self.assertFalse(result['rights_verified'])

    def test_missing_field_and_posthoc_change_refused(self):
        c = self.contract()
        with self.assertRaises(ValueError):
            check_review_contract(c, c.fingerprint, dict(helper='그', beneficiary='흥선 대원군'))
        changed = DelegationContract(**{**c.__dict__, 'acceptance_rule': '다른 채점 기준'})
        with self.assertRaisesRegex(ValueError, 'changed'):
            check_review_contract(changed, c.fingerprint,
                dict(helper='그', direct_target='쇄국정책', beneficiary='흥선 대원군'))

    def test_ambiguous_spec_rejected_structurally(self):
        c = self.contract()
        with self.assertRaises(ValueError):
            DelegationContract(**{**c.__dict__, 'output_fields': ('target', 'target')})
        with self.assertRaises(ValueError):
            DelegationContract(**{**c.__dict__, 'field_definitions': ('뭔가',)})


if __name__ == '__main__':
    unittest.main()
