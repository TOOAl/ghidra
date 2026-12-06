"""Flag narrow clause-state conflicts; template agreement is not proof.

Do not collapse quoted-not-asserted into affirmative/negative. The V5 label set
cannot express it, so a quoted sentence is unsupported even if the prediction
matches a word inside the quote.
"""
from .automatic_help_scope import analyze_help_scope


def review_scope_prediction(text, predicted_state):
    if predicted_state not in ('affirmed', 'denied', 'conditional'):
        raise ValueError('unknown model label')
    evidence = analyze_help_scope(text)
    if evidence['status'] != 'partial':
        return {'decision': 'need_review', 'reason': 'sentence scope not parsed',
                'prediction': predicted_state, 'correctness_verified': False}
    scope = evidence['scope']
    if scope == 'quoted_help_not_asserted':
        return {'decision': 'unsupported_label_set',
                'reason': 'quoted help is not asserted; model has no quoted/unknown label',
                'prediction': predicted_state, 'scope_evidence': scope,
                'correctness_verified': False}
    expected = {'affirmed_surface': 'affirmed', 'denied_help': 'denied',
                'conditional_help_not_asserted': 'conditional'}[scope]
    return {'decision': 'conflict_under_template' if predicted_state != expected else
                        'compatible_under_template',
            'reason': 'predicate and scope differ from model label' if predicted_state != expected else
                      'label matches a limited clause template',
            'prediction': predicted_state, 'scope_evidence': scope,
            'correctness_verified': False}
