#!/usr/bin/env python3
"""Synthetic parser tests, not exam capability tests."""
import unittest
from prepare_csat_study import parse_key


def fixture(subject):
    pages=[]
    for form in ('홀수','짝수'):
        lines=[form]
        for i in range(1,13 if subject=='english' else 18):
            ids=([i,i+12,i+24]+([i+36] if i<=9 else [])) if subject=='english' else ([i,i+17]+([i+34,i+34] if i<=11 else []))
            lines.append(''.join(f'{n}③2' for n in ids))
        pages.append('\n'.join(lines))
    return '\n\f\n'.join(pages)


class KeyTests(unittest.TestCase):
    def test_english_forms(self):
        tables=parse_key(fixture('english'),'english')
        self.assertEqual(2,len(tables))
        self.assertEqual([45,45],[len(t['items']) for t in tables])

    def test_korean_sections_do_not_overwrite_duplicate_numbers(self):
        tables=parse_key(fixture('korean'),'korean')
        self.assertEqual([34,11,11,34,11,11],[len(t['items']) for t in tables])
        self.assertEqual('language_media',tables[2]['section'])

    def test_unrecognized_residue_fails(self):
        with self.assertRaises(ValueError): parse_key(fixture('english').replace('1③2','1③2garbage',1),'english')

    def test_missing_row_fails(self):
        text=fixture('english');text=text.replace(text.splitlines()[1]+'\n','',1)
        with self.assertRaises(ValueError): parse_key(text,'english')

    def test_wrong_form_fails(self):
        with self.assertRaises(ValueError): parse_key(fixture('english').replace('짝수','홀수'),'english')


if __name__=='__main__': unittest.main()
