#!/usr/bin/env python3
import unittest
from prepare_attribution_review_packet import packet


class ReviewPacketTests(unittest.TestCase):
    def test_packet_is_label_free_but_not_claimed_blind(self):
        p=packet()
        self.assertEqual(len(p['prompts']),10)
        self.assertIn('not blinding',p['warning'])
        for row in p['prompts']:
            self.assertEqual(set(row),{'review_id','utterance','target_span','question'})
            self.assertIn(row['target_span'],row['utterance'])
            self.assertNotIn('gold',row)
            self.assertNotIn('attribution',row)


if __name__=='__main__':unittest.main()
