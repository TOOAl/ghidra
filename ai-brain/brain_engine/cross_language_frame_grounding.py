"""Fail-closed evidence check for a tiny authored bilingual arithmetic fragment."""
from .cross_language_nuance import compare_supplied_frames

_KO={
    '가격과 수량을 곱해 총액을 구해 주세요.':('multiply','positive'),
    '가격과 수량을 더해 총액을 구해 주세요.':('add','positive'),
}
_EN={
    'Please return the product of price and quantity.':('multiply','positive'),
    'Please return the sum of price and quantity.':('add','positive'),
}


def grounded_comparison(case):
    """Cannot infer unseen text or certify the supplied source/other frame fields."""
    if not isinstance(case,dict):
        return {'decision':'held','reason':'invalid_case','code_executed':False}
    ko=_KO.get(case.get('korean')) if isinstance(case.get('korean'),str) else None
    en=_EN.get(case.get('english')) if isinstance(case.get('english'),str) else None
    if ko is None or en is None:
        return {'decision':'held','reason':'text_outside_verified_fragment','code_executed':False}
    a,b=case.get('ko_frame'),case.get('en_frame')
    if (not isinstance(a,dict) or not isinstance(b,dict) or
            (a.get('operation'),a.get('polarity'))!=ko or
            (b.get('operation'),b.get('polarity'))!=en):
        return {'decision':'held','reason':'text_frame_evidence_conflict','code_executed':False}
    return compare_supplied_frames(a,b,case.get('python'))
