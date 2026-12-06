#!/usr/bin/env python3
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.context_review_intake import inspect_packet


def sample():
    return {'schema':'context_review_v1',
            'metadata':{'author_affiliation':'self-reported reviewer','prior_exposure':'no',
                        'rights_reference':'self-reported; manual review pending',
                        'source_reference':'self-created; manual review pending',
                        'privacy_review_reference':'self-reported; manual review pending',
                        'creation_method':'self-written; not verified'},
            'cases':[{'id':'new_1','family':'nested_target','utterance':'친구가 동생을 도왔다.',
                      'question':'도움 사건의 주어는?', 'gold':{'target_event':'outer','surface_actor':'친구가',
                              'clause_scope':'asserted','speaker_claim':'미제공',
                              'actual_speaker':'unverified','actual_event':'unverified'}}]}


class IntakeTests(unittest.TestCase):
    def test_caller_rights_claim_does_not_authorize(self):
        packet=sample();result=inspect_packet(packet)
        self.assertEqual(result['case_count'],1)
        for k in ('independence_verified','rights_certified','semantic_certified',
                  'may_train','may_install_weights','eligible_for_blind_score'):
            self.assertFalse(result[k])
        self.assertEqual(inspect_packet(packet,['친구가 동생을 도왔다.'])['known_utterance_overlap'],1)

    def test_duplicate_or_world_fact_claim_rejected(self):
        packet=sample();packet['cases'].append(copy.deepcopy(packet['cases'][0]))
        with self.assertRaises(ValueError):inspect_packet(packet)
        packet=sample();packet['cases'][0]['gold']['actual_event']='true'
        with self.assertRaises(ValueError):inspect_packet(packet)

    def test_missing_provenance_and_invalid_exposure(self):
        packet=sample();packet['metadata']['prior_exposure']='maybe'
        with self.assertRaises(ValueError):inspect_packet(packet)
        packet=sample();del packet['metadata']['rights_reference']
        with self.assertRaises(ValueError):inspect_packet(packet)
        with self.assertRaises(ValueError):inspect_packet(sample(),[None])


if __name__=='__main__':unittest.main()
