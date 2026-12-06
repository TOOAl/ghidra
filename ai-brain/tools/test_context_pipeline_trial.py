#!/usr/bin/env python3
import unittest
from audit_context_pipeline_trial import audit
from brain_engine.context_pipeline_trial import ContextPipelineTrial
from brain_engine.language_event_trigger_student import EventTriggerStudent
from brain_engine.actor_scope_trial import ScopeActorStudent


class ContextPipelineTests(unittest.TestCase):
    def test_end_to_end_bottleneck_not_hidden_by_gold_trigger(self):
        result=audit()
        self.assertFalse(result['question_interpreted'])
        self.assertFalse(result['full_event_graph_predicted'])
        dev=result['suites']['new_family'];stress=result['suites']['post_result_stress']
        self.assertEqual((dev['joint_candidate_correct'],dev['total'],dev['held']),(1,6,6))
        self.assertEqual((stress['joint_candidate_correct'],stress['total'],stress['held']),(1,4,4))
        self.assertIn('안쪽',next(r for r in dev['rows'] if r['id']=='inner')['question'])
        self.assertIn('두 번째',next(r for r in dev['rows'] if r['id']=='two_help')['question'])

    def test_question_swap_does_not_change_diagnostic(self):
        # The pipeline ignores question meaning; never mistake its indices for answers.
        from audit_context_pipeline_trial import actor_rows,trigger_rows,ROOT
        import json
        trigger=EventTriggerStudent();trigger.fit(trigger_rows())
        known=json.loads((ROOT/'evaluation/language_event_actor_nested_stress_v1.json').read_text())['cases']
        rows=actor_rows()+[{'text':c['utterance'],'help_index':c['help_trigger_index'],
                            'actor_index':c['gold_actor_index']} for c in known]
        actor=ScopeActorStudent();actor.fit(rows)
        model=ContextPipelineTrial(trigger,actor)
        text='민지가 지훈이 도와줬다는 말을 듣고 선배를 도왔다.'
        outer=model.predict(text,'바깥 도움 사건의 주어는?')
        inner=model.predict(text,'안쪽 도움 사건의 주어는?')
        self.assertEqual(outer['diagnostic_only'],inner['diagnostic_only'])
        self.assertEqual((outer['status'],inner['status']),('held','held'))

    def test_untrained_does_not_expose_actor_claim(self):
        p=ContextPipelineTrial(EventTriggerStudent(),ScopeActorStudent())
        result=p.predict('선배가 동생을 도왔다.','누가 도왔나?')
        self.assertEqual(result['status'],'held')
        self.assertIsNone(result['surface_actor'])
        self.assertIsNone(result['actual_event'])
        self.assertNotIn('diagnostic_only',result)


if __name__=='__main__':unittest.main()
