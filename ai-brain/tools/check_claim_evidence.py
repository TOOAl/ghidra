#!/usr/bin/env python3
"""Check draft claim anchors, source bytes and review records, NOT entailment."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(manifest, root):
    root = Path(root).resolve()
    draft = manifest.get('draft_text')
    claims = manifest.get('claims')
    if manifest.get('schema') != 1 or not isinstance(draft, str):
        raise ValueError('schema 1 with draft_text required')
    if not isinstance(claims, list) or not claims:
        raise ValueError('nonempty claims required')
    issues = []
    checked = []
    for index, claim in enumerate(claims):
        try:
            anchor = claim['claim_text']
            if not isinstance(anchor, str) or not anchor.strip() or anchor not in draft:
                raise ValueError('claim not found in draft')
            rel = Path(claim['source_path'])
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('source must stay inside evidence root')
            source = root / rel
            if any(p.is_symlink() for p in [source, *source.parents] if p != root):
                raise ValueError('symlink evidence rejected')
            if not source.resolve().is_relative_to(root):
                raise ValueError('source escaped root')
            with source.open('rb') as stream:
                data = stream.read(1048577)
            if len(data) > 1048576:
                raise ValueError('source exceeds 1MiB evidence limit')
            if sha(data) != claim['source_sha256']:
                raise ValueError('source hash mismatch')
            quote = claim['source_quote']
            if not isinstance(quote, str) or not quote.strip() or quote not in data.decode('utf-8'):
                raise ValueError('exact source quote missing')
            review = claim.get('review', {})
            if not isinstance(review, dict):
                raise ValueError('review must be an object')
            for key in ('support', 'conditions', 'limits'):
                note = review.get(key)
                if not isinstance(note, str) or not note.strip():
                    raise ValueError('review missing: ' + key)
            if review.get('status') != 'reviewed':
                raise ValueError('review remains pending')
            checked.append({'index': index, 'source_path': rel.as_posix(),
                            'source_sha256': sha(data)})
        except (KeyError, TypeError, ValueError, OSError) as exc:
            issues.append({'index': index, 'issue': str(exc)})
    return {'schema': 1, 'draft_sha256': sha(draft.encode('utf-8')),
            'status': 'needs_review' if issues else 'evidence_links_checked',
            'checked': checked, 'issues': issues,
            'semantic_entailment_verified': False,
            'all_claims_covered_automatically': False,
            'delivery_status': 'not_observed'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = check(json.loads(args.manifest.read_text(encoding='utf-8')), args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['status'] == 'evidence_links_checked' else 2)
