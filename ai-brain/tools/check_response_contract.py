#!/usr/bin/env python3
"""Offline draft gate; no access to chat delivery and no semantic truth oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

REVIEW_ITEMS = ('meaning', 'conditions', 'evidence_scope', 'uncertainty')


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def render(draft):
    return ''.join(segment['text'] for segment in draft['segments'])


def check(draft):
    if draft.get('schema') != 1 or draft.get('expected_language') != 'ko':
        raise ValueError('schema 1 Korean draft required')
    segments = draft.get('segments')
    if not isinstance(segments, list) or not segments:
        raise ValueError('nonempty segments required')
    blockers, reviews, exemptions = [], [], []
    body_has_hangul = False
    for i, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get('text'), str):
            raise ValueError('invalid segment')
        role = segment.get('role')
        text = segment['text']
        if role not in ('body', 'quote', 'code'):
            raise ValueError('unknown role')
        if role != 'body':
            if not str(segment.get('reason', '')).strip():
                blockers.append(f'segment {i}: exemption needs reason')
            exemptions.append({'segment': i, 'role': role, 'reason': segment.get('reason')})
            continue
        if any('HANGUL' in unicodedata.name(c, '') for c in text):
            body_has_hangul = True
        # Kana catches the observed incident; Latin/Chinese/other-language prose
        # is not guaranteed to be detected. Explicit exemptions remain auditable.
        if any(('HIRAGANA' in unicodedata.name(c, '') or
                'KATAKANA' in unicodedata.name(c, '')) for c in text):
            blockers.append(f'segment {i}: unexpected Japanese kana in Korean body')
        if text.strip() and not any('HANGUL' in unicodedata.name(c, '') for c in text):
            reviews.append(f'segment {i}: body has no Hangul; review language/context')
    if not body_has_hangul:
        reviews.append('no Korean body found')
    manual = draft.get('manual_review', {})
    for item in REVIEW_ITEMS:
        entry = manual.get(item, {}) if isinstance(manual, dict) else {}
        if (not isinstance(entry, dict) or entry.get('status') != 'reviewed' or
                not isinstance(entry.get('note'), str) or not entry['note'].strip()):
            reviews.append(f'{item}: human/assistant evidence review missing')
    return {'schema': 1, 'draft_sha256': text_hash(render(draft)),
            'status': 'blocked' if blockers else 'needs_review' if reviews else 'draft_checks_passed',
            'blockers': blockers, 'review_notes': reviews, 'exemptions': exemptions,
            'delivery_status': 'not_observed', 'semantic_truth_verified': False,
            'automatic_chat_gate': False}


def reconcile(draft, delivered_text, source_note):
    """Caller must supply actually observed text, never a predicted final reply.

    Source notes are declarations, not authenticated delivery receipts.
    """
    if not isinstance(delivered_text, str) or not source_note.strip():
        raise ValueError('observed text and source note required')
    draft_result = check(draft)
    delivered = dict(draft)
    # Scan observed output as body; exemptions cannot silently hide delivered drift.
    delivered['segments'] = [{'role': 'body', 'text': delivered_text}]
    observed_check = check(delivered)
    matches = render(draft) == delivered_text
    return {'schema': 1, 'draft_sha256': draft_result['draft_sha256'],
            'observed_sha256': text_hash(delivered_text), 'exact_match': matches,
            'source_note': source_note, 'source_authenticated': False,
            'state': 'matches_supplied_observation' if matches else 'delivery_mismatch',
            'observed_language_check': observed_check,
            'automatic_chat_capture': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('draft', type=Path)
    args = parser.parse_args()
    result = check(json.loads(args.draft.read_text(encoding='utf-8')))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['status'] == 'draft_checks_passed' else 2)
