#!/usr/bin/env python3
"""H1 view isolation and span-format validation, not semantic or rights certification."""
import copy
import json
from pathlib import Path

CONTRACT_PATH = Path(__file__).resolve().parents[1] / 'evaluation/h1_io_contract.json'


def contract():
    return json.loads(CONTRACT_PATH.read_text())


def exact_fields(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('unexpected_or_missing_fields:' + name)


def nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('nonempty_string_required:' + name)


def string_list(value, name):
    if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError('string_list_required:' + name)


def validate_input(value):
    c = contract()
    exact_fields(value, c['input_fields'], 'input')
    nonempty(value['text'], 'text')
    nonempty(value['question'], 'question')
    if not isinstance(value['allowed_context'], list):
        raise ValueError('context_list_required')
    sources = {'text': value['text']}
    for entry in value['allowed_context']:
        exact_fields(entry, c['context_fields'], 'context')
        nonempty(entry['context_id'], 'context_id')
        nonempty(entry['text'], 'context.text')
        if entry['context_id'] in sources:
            raise ValueError('duplicate_or_reserved_context_id')
        sources[entry['context_id']] = entry['text']
    return sources


def validate_output(value, raw_input):
    sources = validate_input(raw_input)
    c = contract()
    exact_fields(value, c['output_fields'], 'output')
    if value['coverage'] != 'not_established':
        raise ValueError('candidate_exhaustiveness_not_certified')
    string_list(value['unresolved_questions'], 'unresolved_questions')
    if not isinstance(value['candidates'], list):
        raise ValueError('candidate_list_required')
    if not value['candidates']:
        nonempty(value['abstention_reason'], 'empty_candidates_need_reason')
    elif value['abstention_reason'] is not None:
        raise ValueError('nonempty_candidates_use_unresolved_questions_not_global_abstention')
    ids = set()
    for candidate in value['candidates']:
        exact_fields(candidate, c['candidate_fields'], 'candidate')
        nonempty(candidate['candidate_id'], 'candidate_id')
        nonempty(candidate['interpretation'], 'interpretation')
        if candidate['candidate_id'] in ids:
            raise ValueError('duplicate_candidate_id')
        ids.add(candidate['candidate_id'])
        string_list(candidate['assumptions'], 'assumptions')
        if not isinstance(candidate['evidence_spans'], list) or not candidate['evidence_spans']:
            raise ValueError('candidate_requires_source_spans')
        for span in candidate['evidence_spans']:
            exact_fields(span, c['span_fields'], 'span')
            sid, start, end = span['source_id'], span['start'], span['end']
            if (not isinstance(sid, str) or sid not in sources or type(start) is not int
                    or type(end) is not int or not 0 <= start < end <= len(sources[sid])
                    or not isinstance(span['quote'], str) or sources[sid][start:end] != span['quote']):
                raise ValueError('invalid_source_span')
    return {'structural_pass': True, 'semantic_certified': False, 'evaluation_ready': False}


def build_view(raw_input, supervision=None, mode='raw_text'):
    """Return isolated payloads. Caller must not pass the whole record to the model."""
    validate_input(raw_input)
    if mode not in contract()['modes']:
        raise ValueError('unsupported_mode')
    model_input = copy.deepcopy(raw_input)
    if mode == 'oracle_candidates_diagnostic':
        if supervision is None:
            raise ValueError('oracle_requires_explicit_supervision')
        validate_output(supervision, raw_input)
        model_input['oracle_candidates'] = copy.deepcopy(supervision['candidates'])
    return dict(mode=mode, model_input=model_input,
                measures_candidate_generation=(mode == 'raw_text'),
                supervision_supplied=(mode == 'oracle_candidates_diagnostic'),
                evaluation_ready=False, training_authorized=False,
                warning='Raw payload isolation does not detect answer leakage embedded in text or context.')


def supervision_accounting(supervision, raw_input):
    """Evaluator/trainer metadata only; never part of a raw model request."""
    validate_output(supervision, raw_input)
    return dict(candidate_count=len(supervision['candidates']),
                source_span_count=sum(len(c['evidence_spans']) for c in supervision['candidates']),
                assumption_count=sum(len(c['assumptions']) for c in supervision['candidates']),
                interpretation_characters=sum(len(c['interpretation']) for c in supervision['candidates']),
                unresolved_question_count=len(supervision['unresolved_questions']))
