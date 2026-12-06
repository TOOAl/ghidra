"""Non-operational text→help-trigger→surface-actor trial.

Only a *single* predicted help trigger is supported. No embedded event, speech
source, modality, question target, real-world fact or identity is inferred.
"""
from .language_event_trigger_student import EventTriggerStudent
from .actor_scope_trial import ScopeActorStudent


class ContextPipelineTrial:
    def __init__(self,trigger_model:EventTriggerStudent,actor_model:ScopeActorStudent):
        self.trigger_model=trigger_model
        self.actor_model=actor_model

    def predict(self,utterance,question):
        def held(reason,help_indices=()):
            return {'status':'held','reason':reason,'help_indices':list(help_indices),
                    'surface_actor':None,'actor_index':None,'target_event':None,
                    'clause_scope':None,'speaker_claim':None,'actual_speaker':None,
                    'actual_event':None,'model_installed':False}
        if (not isinstance(utterance,str) or not utterance.strip() or
                not isinstance(question,str) or not question.strip()):
            return held('missing_utterance_or_question')
        found=self.trigger_model.predict(utterance)
        if found['status']!='predicted':return held('trigger_not_available')
        helps=found['help_indices']
        if len(helps)!=1:return held('zero_or_multiple_help_triggers',helps)
        actor=self.actor_model.predict(utterance,helps[0])
        if actor['status']!='linked_surface':return held('actor_not_available',helps)
        words=utterance.split();index=actor['actor_index']
        if type(index) is not int or not 0<=index<helps[0]:
            return held('actor_not_before_trigger',helps)
        # The question is accepted for interface parity but not interpreted:
        # never present the actor as an answer to that question.
        output=held('question_target_and_event_scope_not_resolved',helps)
        output['diagnostic_only']={'help_index':helps[0],
                                   'actor_index':index,'surface_actor':words[index],
                                   'origin':'unverified_learned_candidate'}
        return output
