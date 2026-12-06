"""Compare supplied semantic frames; never infer them from free text."""
from .code_semantic_review import audit_binary_return

CORE=('operation','polarity','modality','condition','unit','referent','attribution')
VALUES={
    'operation':{'multiply','add'},
    'polarity':{'positive','negative'},
    'modality':{'request','assertion'},
    'condition':{'none','only_if_paid'},
    'unit':{'currency','unitless'},
    'referent':{'price_quantity','other'},
    'attribution':{'direct','reported','unknown'},
}


def compare_supplied_frames(left,right,source):
    """Return scoped compatibility, not translation or runtime correctness."""
    if any(not isinstance(frame,dict) or set(frame)!=set(CORE)|{'tone','evidence_source'}
           for frame in (left,right)):
        return {'decision':'held','reason':'missing_or_extra_frame_fields','code_executed':False}
    for frame in (left,right):
        if (any(type(frame[k]) is not str or frame[k] not in VALUES[k] for k in CORE) or
                type(frame['tone']) is not str or frame['tone'] not in ('neutral','polite') or
                not isinstance(frame['evidence_source'],str) or not frame['evidence_source'].strip()):
            return {'decision':'held','reason':'invalid_or_unsourced_frame','code_executed':False}
    if 'unknown' in (left['attribution'],right['attribution']):
        return {'decision':'held','reason':'unresolved_attribution','code_executed':False}
    mismatches=[k for k in CORE if left[k]!=right[k]]
    if mismatches:
        return {'decision':'critical_difference','fields':mismatches,'code_executed':False}
    if left['attribution']!='direct':
        return {'decision':'held','reason':'reported_intent_not_authorized_for_code','code_executed':False}
    # Only the exact multiplication request, without extra preconditions, can
    # be compared to the tiny AST audit. Even here modality, attribution,
    # units and real-world side effects are NOT proved by AST structure.
    if (left['operation']!='multiply' or left['polarity']!='positive' or
            left['condition']!='none' or left['modality']!='request' or
            left['referent']!='price_quantity'):
        return {'decision':'text_core_aligned_code_unverified',
                'tone_differs':left['tone']!=right['tone'],'code_executed':False}
    audit=audit_binary_return(source,function='calculate_total',left='price',right='quantity')
    return {'decision':'text_core_aligned',
            'tone_differs':left['tone']!=right['tone'],
            'code_operation':audit['decision'],
            'code_verified_fields':['operation','operand_names'] if audit['decision']=='supported_under_ast_subset' else [],
            'code_unverified_fields':['polarity','modality','condition','unit','attribution','runtime_effects'],
            'code_executed':False,'semantic_completeness_verified':False}
