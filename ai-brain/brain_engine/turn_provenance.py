"""Track current sender separately from an explicitly copied earlier utterance.

Trusted role metadata must be supplied by the conversation transport. Text or a
screenshot alone cannot establish who sent a message or why UI text is colored.
"""
from hashlib import sha256


def attribute_turn(turns, turn_index, quoted_text=None):
    if not isinstance(turns, list) or not 0 <= turn_index < len(turns):
        raise ValueError('valid turn required')
    for item in turns[:turn_index + 1]:
        if (not isinstance(item, dict) or set(item) != {'role', 'text'} or
                item['role'] not in ('user', 'assistant', 'tool') or
                not isinstance(item['text'], str)):
            raise ValueError('trusted role metadata and text required')
    current = turns[turn_index]
    result = {'current_sender': current['role'], 'current_sha256': sha256(current['text'].encode()).hexdigest(),
              'quoted_origin': 'not_checked', 'quoted_source_indices': [],
              'ui_color_cause': 'unknown'}
    if quoted_text is None:
        return result
    if not isinstance(quoted_text, str) or not quoted_text.strip() or quoted_text not in current['text']:
        raise ValueError('quoted text must occur in current turn')
    matches = [i for i, prior in enumerate(turns[:turn_index]) if quoted_text in prior['text']]
    result['quoted_source_indices'] = matches
    result['quoted_origin'] = (turns[matches[0]]['role'] if len(matches) == 1 else
                               'ambiguous' if matches else 'unconfirmed')
    # The current sender remains the current sender even when the quoted origin differs.
    return result

def check_attribution(turns, turn_index, *, current_sender=None, quoted_text=None,
                      quoted_origin=None):
    """Compare explicit attribution claims to metadata; never infer UI color.

    Only a unique exact prior match can establish the quoted origin here.
    A missing/ambiguous match stays unknown, not a contradiction.
    """
    if current_sender is None and quoted_origin is None:
        raise ValueError('at least one attribution claim required')
    if quoted_origin is not None and quoted_text is None:
        raise ValueError('quoted origin needs an exact quote')
    if any(x is not None and x not in ('user', 'assistant', 'tool')
           for x in (current_sender, quoted_origin)):
        raise ValueError('known sender role required')
    observed = attribute_turn(turns, turn_index, quoted_text)
    checks = {}
    if current_sender is not None:
        checks['current_sender'] = ('supported' if observed['current_sender'] == current_sender
                                    else 'contradicted')
    if quoted_origin is not None:
        checks['quoted_origin'] = ('unknown' if observed['quoted_origin'] in
                                   ('ambiguous', 'unconfirmed', 'not_checked') else
                                   'supported' if observed['quoted_origin'] == quoted_origin
                                   else 'contradicted')
    return {'checks': checks, 'observed': observed,
            'decision': 'revise' if 'contradicted' in checks.values() else
                        'hold' if 'unknown' in checks.values() else 'supported_under_metadata'}
