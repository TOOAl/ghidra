"""A manually supplied Korean nominative inductive bias, development only."""
from .language_event_focus_student import EventFocusStudent


class NominativeFeatureStudent(EventFocusStudent):
    def token_features(self,words,i):
        result=super().token_features(words,i)
        word=words[i]
        if word not in ('내가','네가') and len(word)>1 and word.endswith(('가','이')):
            # Same 512 features/parameters. Index 511 shares the hashed
            # feature space: collisions are possible, not a morphology parser.
            result=result.copy()
            result[511]+=1.
        return result
