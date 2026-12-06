#!/usr/bin/env python3
import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.delegation_review import fingerprint,review


def fixture():
    context={'goal':'도움 사건의 기록상 행위자','target_event':'outer_help',
             'clause_scope':'asserted_outer','speaker_claim':'미제공',
             'actual_speaker':'unverified','actual_event':'unverified'}
    digest=fingerprint(context)
    plan={'context_sha256':digest,'task':'표면 주어 제안','delegate':'outside_agent',
          'verification':'human_source_review','budget':3}
    proposal={'context_sha256':digest,'delegate':'outside_agent','claim':'선배가',
              'scope':'under_supplied_claims'}
    phash=hashlib.sha256(json.dumps(proposal,ensure_ascii=False,sort_keys=True,
                          separators=(',',':')).encode()).hexdigest()
    evidence={'context_sha256':digest,'proposal_sha256':phash,
              'verifier':'human_source_review','result':'pass','independent_review':True}
    return context,plan,proposal,evidence


class DelegationReviewTests(unittest.TestCase):
    def test_no_caller_claim_becomes_authenticated_review(self):
        args=fixture();r=review(*args)
        self.assertEqual(r['reason'],'evidence_identity_and_truth_not_authenticated')
        self.assertIsNone(r['accepted_claim'])
        self.assertFalse(r['promotion_eligible'])

    def test_context_changes_and_proposal_substitution_are_blocked(self):
        c,p,o,e=fixture();c['target_event']='embedded_help'
        self.assertEqual(review(c,p,o,e)['reason'],'invalid_or_stale_plan')
        c,p,o,e=fixture();o['claim']='친구가'
        self.assertEqual(review(c,p,o,e)['reason'],'unbound_or_unreviewed_evidence')
        c,p,o,e=fixture();o['scope']='verified_real_world'
        self.assertEqual(review(c,p,o,e)['reason'],'unbound_or_world_level_proposal')

    def test_fail_or_fake_verifier_stays_held(self):
        c,p,o,e=fixture();e['result']='fail'
        self.assertEqual(review(c,p,o,e)['reason'],'verification_failed')
        c,p,o,e=fixture();e['independent_review']=False
        self.assertEqual(review(c,p,o,e)['reason'],'unbound_or_unreviewed_evidence')
        c,p,o,e=fixture();p['budget']=True
        self.assertEqual(review(c,p,o,e)['reason'],'invalid_or_stale_plan')


if __name__=='__main__':unittest.main()
