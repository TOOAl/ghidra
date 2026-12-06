#!/usr/bin/env python3
import unittest
from copy import deepcopy
from audit_csat_reviews import audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.corpus={'answer_tables':[{'subject':'test','form':'odd','section':'common','items':[{'number':1,'choice':'2'}]}],
                     'pages':[{'id':'p','subject':'test','form':'odd','text':'This is evidence.'}]}
        self.reviews=[{'subject':'test','form':'odd','section':'common','number':1,'choice':'2','source_pages':['p'],
                       'author_kind':'assistant_draft','semantic_approval':'pending','evidence_quotes':['This is evidence.']}]

    def test_match_is_not_semantic_approval(self):
        row=audit(self.corpus,self.reviews)['rows'][0]
        self.assertTrue(row['choice_matches_supplied_key'])
        self.assertEqual('unverified',row['semantic_validity'])

    def test_incorrect_answer_preserved(self):
        self.reviews[0]['choice']='1'
        self.assertFalse(audit(self.corpus,self.reviews)['rows'][0]['choice_matches_supplied_key'])

    def test_invented_quote_rejected(self):
        self.reviews[0]['evidence_quotes']=['unsupported']
        with self.assertRaises(ValueError): audit(self.corpus,self.reviews)

    def test_wrong_form_rejected(self):
        self.corpus['pages'][0]['form']='even'
        with self.assertRaises(ValueError): audit(self.corpus,self.reviews)

    def test_duplicate_and_fake_approval_rejected(self):
        with self.assertRaises(ValueError): audit(self.corpus,self.reviews*2)
        self.reviews[0]['semantic_approval']='approved'
        with self.assertRaises(ValueError): audit(self.corpus,self.reviews)


if __name__=='__main__': unittest.main()
