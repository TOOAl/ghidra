"""Conservative development-only abstention overlay, not a semantic parser."""
from .language_situation_evidence import reconcile_situation

# These are *narrow observed hazards*, not a complete Korean reporting grammar.
REPORTED_MARKERS=('고 말했다.', '고 전했다.', '다는 소문이 있다.')


def guarded_predict(model,utterance,claims):
    situation=reconcile_situation(claims)
    if any(situation[key]['status']=='conflict' for key in ('speaker','listener','utterance_attribution')):
        reason='conflicting_deictic_context'
    elif isinstance(utterance,str) and any(marker in utterance for marker in REPORTED_MARKERS):
        reason='possibly_reported_content'
    else:
        return model.predict(utterance,claims)
    return {'status':'held','referent':None,'state':None,'actual_help_occurred':None,'reason':reason}
