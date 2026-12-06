"""Offline fail-closed delegation review. Structural checks are NOT truth verification.

No tools/agents are invoked. Text, context and evidence can all be fabricated by
one source; this contract only prevents unsupported/mismatched promotions.
"""
import hashlib
import json

CONTEXT_KEYS=frozenset(('goal','target_event','clause_scope','speaker_claim',
                        'actual_speaker','actual_event'))


def fingerprint(context):
    if (not isinstance(context,dict) or set(context)!=CONTEXT_KEYS or
            any(type(context[k]) is not str or not context[k].strip()
                for k in ('goal','target_event','clause_scope','speaker_claim')) or
            any(context[k]!='unverified' for k in ('actual_speaker','actual_event'))):
        raise ValueError('complete unverified situation required')
    data=json.dumps(context,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def review(context,plan,proposal,evidence):
    """Only status, never a trusted fact or permission to install a model."""
    def held(reason):
        return {'status':'held','reason':reason,'accepted_claim':None,
                'promotion_eligible':False,'model_installed':False}
    try:digest=fingerprint(context)
    except (TypeError,ValueError):return held('invalid_context')
    if (not isinstance(plan,dict) or set(plan)!={'context_sha256','task','delegate','verification','budget'} or
            plan['context_sha256']!=digest or
            any(type(plan[k]) is not str or not plan[k].strip()
                for k in ('task','delegate','verification')) or
            type(plan['budget']) is not int or not 0<plan['budget']<=100):
        return held('invalid_or_stale_plan')
    if (not isinstance(proposal,dict) or set(proposal)!={'context_sha256','delegate','claim','scope'} or
            proposal['context_sha256']!=digest or proposal['delegate']!=plan['delegate'] or
            type(proposal['claim']) is not str or not proposal['claim'].strip() or
            proposal['scope']!='under_supplied_claims'):
        return held('unbound_or_world_level_proposal')
    if (not isinstance(evidence,dict) or set(evidence)!={'context_sha256','proposal_sha256',
            'verifier','result','independent_review'}):
        return held('missing_verification')
    proposal_hash=hashlib.sha256(json.dumps(proposal,sort_keys=True,ensure_ascii=False,
                                             separators=(',',':')).encode()).hexdigest()
    if (evidence['context_sha256']!=digest or evidence['proposal_sha256']!=proposal_hash or
            evidence['verifier']!=plan['verification'] or
            evidence['result'] not in ('pass','fail') or
            evidence['independent_review'] is not True):
        return held('unbound_or_unreviewed_evidence')
    if evidence['result']=='fail':return held('verification_failed')
    # Even independently *labelled* evidence in this API is a caller claim, not
    # authenticated reviewer identity. Do not endorse the proposed conclusion.
    return held('evidence_identity_and_truth_not_authenticated')
