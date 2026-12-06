#!/usr/bin/env python3
import hashlib
import json
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


class SingleHelpProposalTests(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads((ROOT/'evaluation/single_help_pilot_proposal.json').read_text())
        self.measurement=json.loads((ROOT/'state/language_understanding/single_help_feasibility01/observations.json').read_text())

    def test_parameter_and_storage_estimates(self):
        m=self.measurement;head=m['proposed_status_head']
        self.assertEqual(m['existing_parameter_count'],62147)
        self.assertEqual(head['additional_parameters'],128*3+3)
        self.assertEqual(head['combined_parameter_count_if_shared'],self.plan['model_proposal']['proposed_parameter_count'])
        self.assertEqual(head['weights_plus_two_adam_moments_bytes_float64_only'],62534*8*3)
        self.assertFalse(head['implemented'])

    def test_data_denominators(self):
        data=self.plan['data_plan_not_generated'];total=0;families=0
        for name in ['train','observed_development','reserved_development_not_independent_blind']:
            row=data[name]
            n=row['families']*row['directions']*row['states']*row['surfaces_per_state']
            self.assertEqual(n,row['texts']);total+=n;families+=row['families']
        self.assertEqual(total,data['total_texts']);self.assertEqual(families,data['name_families'])

    def test_budget_and_threshold_proposals_do_not_authorize_execution(self):
        b=self.plan['budget_proposal'];c=self.plan['comparison_proposal']
        self.assertEqual(b['trained_runs'],len(c['seeds'])*len(c['conditions']))
        self.assertEqual(b['maximum_optimizer_updates_total'],b['trained_runs']*b['updates_per_run'])
        self.assertEqual(b['maximum_training_text_exposures_total'],b['maximum_optimizer_updates_total']*b['batch_size_texts'])
        self.assertFalse(self.plan['gates']['training_authorization'])
        self.assertFalse(self.plan['adoption_authorized']);self.assertEqual(self.plan['new_training_runs'],0)
        self.assertEqual(self.plan['proposed_success_not_adoption']['status'],'human_design_hypothesis_not_result_derived_thresholds')

    def test_forward_only_measurements_and_hashes(self):
        m=self.measurement
        self.assertEqual(m['forward_calls'],18);self.assertTrue(m['parameters_unchanged'])
        self.assertEqual(m['optimizer_updates'],0);self.assertFalse(m['accuracy_computed'])
        for row in m['measurements']:
            self.assertEqual(len(row['two_question_forward_seconds']),3)
            self.assertTrue(all(t>=0 for t in row['two_question_forward_seconds']))
        for name,sha in m['source_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)


if __name__=='__main__':unittest.main()
