"""Very narrow positive evidence gate for explicit direct event clauses.

No inference of real-world occurrence or authentication of speaker identity.
"""
from .language_event_target import predict_target


def predict_direct_clause(model,case):
    def held(reason):
        return {'status':'held','referent':None,'state':None,'actual_help_occurred':None,'reason':reason}
    if not isinstance(case,dict) or not isinstance(case.get('utterance'),str) or not isinstance(case.get('events'),list):
        return held('invalid_contract')
    selected=[e for e in case['events'] if isinstance(e,dict) and e.get('event_id')==case.get('target_event_id')]
    if len(selected)!=1 or not isinstance(selected[0].get('span'),str):
        return held('missing_or_ambiguous_target')
    utterance=case['utterance'];span=selected[0]['span']
    if utterance.count(span)!=1:
        return held('unlinked_or_repeated_span')
    if not span.endswith(('도왔다.','돕지 않았다.')):
        return held('outside_supported_direct_assertion')
    # A whole multi-clause span lets a speech-event pronoun stand in for the
    # subject of a later help event. Require one bounded clause per target.
    if span.count('.')!=1:
        return held('unresolved_multiclause_target')
    position=utterance.index(span)
    prefix=utterance[:position]
    if prefix.strip():
        # Only a single explicitly supplied preceding direct event joined by
        # the supported separator can establish a second independent clause.
        # This is a narrow structural contract, not general discourse parsing.
        separator=' 그리고 '
        matched_direct=False
        if prefix.endswith(separator):
            earlier=prefix[:-len(separator)]
            matches=[e for e in case['events'] if isinstance(e,dict) and
                     e.get('event_id')!=case['target_event_id'] and e.get('span')==earlier and
                     e.get('attribution')=='direct']
            matched_direct=(len(matches)==1 and earlier.endswith(('도왔다.','돕지 않았다.')))
        matched_report=False
        reports=[e for e in case['events'] if isinstance(e,dict) and
                 e.get('event_id')!=case['target_event_id'] and
                 e.get('attribution')=='reported' and isinstance(e.get('span'),str) and
                 e['span'].endswith('다고')]
        if len(reports)==1:
            matched_report=prefix=='그는 '+reports[0]['span']+' 말했다. '
        if not (matched_direct or matched_report):
            return held('unresolved_prior_discourse')
    suffix=utterance[position+len(span):]
    if suffix.strip() and not suffix.startswith(' 그리고 '):
        return held('unresolved_following_discourse')
    return predict_target(model,case)
