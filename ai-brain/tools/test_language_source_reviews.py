#!/usr/bin/env python3
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from audit_language_source_reviews import audit


class SourceReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        raw = '한글 원문\n조건과 범위'.encode()
        (self.root / 'source.txt').write_bytes(raw)
        source = {'path': 'source.txt', 'sha256': hashlib.sha256(raw).hexdigest(),
                  'verbatim_spans': [{'quote': '한글 원문', 'start_character': 0,
                                     'end_character_exclusive': 5}]}
        self.record = {'status': 'assistant_source_rechecked_not_independently_semantically_approved',
                       'purpose': 'study_only', 'model_inference': False, 'weight_updates': 0,
                       'answer_already_seen': True,
                       'sources': {'passage': source, 'explanation': copy.deepcopy(source)}}

    def test_valid_unicode_character_offsets(self):
        self.assertEqual([], audit(self.record, self.root))

    def test_changed_source_or_quote_rejected(self):
        broken = copy.deepcopy(self.record)
        broken['sources']['passage']['verbatim_spans'][0]['quote'] = '다른 내용'
        self.assertTrue(audit(broken, self.root))
        (self.root / 'source.txt').write_text('변경')
        self.assertTrue(audit(self.record, self.root))

    def test_training_or_independence_claim_rejected(self):
        for key, value in [('weight_updates', 1), ('model_inference', True),
                           ('answer_already_seen', False), ('purpose', 'holdout'),
                           ('status', 'semantically_approved')]:
            broken = copy.deepcopy(self.record)
            broken[key] = value
            self.assertTrue(audit(broken, self.root))

    def test_missing_source_and_bad_offset_rejected(self):
        broken = copy.deepcopy(self.record)
        broken['sources']['passage']['verbatim_spans'][0]['start_character'] = -1
        self.assertTrue(audit(broken, self.root))
        broken['sources'] = {}
        self.assertTrue(audit(broken, self.root))


if __name__ == '__main__':
    unittest.main()
