"""Pre-training exact-text leakage check. Not a semantic/near-duplicate detector."""
import hashlib
import unicodedata


def _fingerprint(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('nonempty text required')
    normalized = ' '.join(unicodedata.normalize('NFC', text).split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def audit_split(train, evaluation):
    """Reject exact normalized sentence overlap before claiming held-out evaluation.

    Inputs are lists of {id, text}; report hashes, not potentially restricted text.
    """
    seen = {}
    for label, records in (('train', train), ('evaluation', evaluation)):
        if not isinstance(records, list):
            raise ValueError('splits must be lists')
        ids = set()
        for record in records:
            if not isinstance(record, dict) or set(record) != {'id', 'text'} or not isinstance(record['id'], str) or not record['id'].strip() or record['id'] in ids:
                raise ValueError('unique id and text required per record')
            ids.add(record['id'])
            digest = _fingerprint(record['text'])
            seen.setdefault((label, digest), []).append(record['id'])
    overlaps = [{'sha256': digest, 'train_ids': seen['train', digest],
                 'evaluation_ids': seen['evaluation', digest]}
                for label, digest in seen if label == 'train' and ('evaluation', digest) in seen]
    return {'train_count': len(train), 'evaluation_count': len(evaluation),
            'exact_overlaps': overlaps, 'exact_split_clean': not overlaps,
            'independent_evaluation_proven': False}
