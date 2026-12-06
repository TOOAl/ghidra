#!/usr/bin/env python3
"""Audit provenance and bookkeeping only; never certify semantic correctness."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def audit(record, root=ROOT):
    errors = []
    if record.get('status') != 'assistant_source_rechecked_not_independently_semantically_approved':
        errors.append('unapproved semantic status changed')
    for key, expected in [('purpose', 'study_only'), ('model_inference', False),
                          ('weight_updates', 0), ('answer_already_seen', True)]:
        if key not in record or type(record[key]) is not type(expected) or record[key] != expected:
            errors.append('invalid bookkeeping: ' + key)
    sources = record.get('sources', {})
    if not sources or not {'passage', 'explanation'} <= sources.keys():
        errors.append('missing passage/explanation sources')
    for role, source in sources.items():
        try:
            raw = (root / source['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != source['sha256']:
                errors.append(role + ': hash mismatch')
            text = raw.decode('utf-8')
            spans = source['verbatim_spans']
            if not spans:
                errors.append(role + ': missing quotation')
            for span in spans:
                start, end = span['start_character'], span['end_character_exclusive']
                if (type(start) is not int or type(end) is not int or
                        not 0 <= start < end <= len(text) or
                        text[start:end] != span['quote']):
                    errors.append(role + ': invalid exact quotation span')
        except (OSError, UnicodeError, KeyError, TypeError) as exc:
            errors.append(role + ': ' + str(exc))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    paths = args.paths or sorted((ROOT / 'ai-brain/state/language_understanding').glob('source_review_*.json'))
    if not paths:
        parser.error('no source reviews found')
    failed = False
    for path in paths:
        errors = audit(json.loads(path.read_text()))
        print(json.dumps({'path': str(path), 'provenance_checks_passed': not errors,
                          'semantic_correctness_certified': False, 'errors': errors}, ensure_ascii=False))
        failed |= bool(errors)
    raise SystemExit(int(failed))


if __name__ == '__main__':
    main()
