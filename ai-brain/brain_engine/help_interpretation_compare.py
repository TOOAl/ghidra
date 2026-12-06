"""Compare explicit-argument and inferred-goal interpretations from clause evidence.

No semantic parser: the caller supplies a candidate phrase. This component
uses a limited scope recognizer, evidence position and case endings to make
competing hypotheses visible rather than collapsing them into a single answer.
"""
from .automatic_help_scope import analyze_help_scope


def compare_help_interpretations(text, candidate):
    if not isinstance(candidate, str) or not candidate or text.count(candidate) != 1:
        raise ValueError('unique candidate phrase required')
    parsed = analyze_help_scope(text)
    if parsed['status'] != 'partial':
        return {'status': 'need_more_evidence', 'reason': parsed['reason'], 'hypotheses': []}
    a = text.index(candidate)
    b = a+len(candidate)
    clause_ids = [i for i, (left, right) in enumerate(parsed['clauses'])
                  if left <= a < b <= right]
    if len(clause_ids) != 1:
        return {'status': 'need_more_evidence', 'reason': 'phrase crosses a clause boundary', 'hypotheses': []}
    help_clause = next(i for i, (left, right) in enumerate(parsed['clauses'])
                       if left <= parsed['predicate_span'][0] < parsed['predicate_span'][1] <= right)
    same = clause_ids[0] == help_clause
    # The case endings are cues, not proof of an argument: other predicates
    # and nested quotations may attach them differently.
    object_marked = candidate.endswith(('을', '를', '에'))
    direct = ('possible_needs_role_check' if same and object_marked else
              'not_established_in_help_clause' if same else 'contradicted_by_clause_boundary')
    goal = ('possible_needs_bridge_evidence' if not same else 'not_established_as_cross_clause_goal')
    missing = (['predicate_argument_attachment'] if same else
               ['cross_clause_causal_link', 'target_vs_result_distinction'])
    return {'status': 'comparison_only', 'candidate': candidate, 'sentence_scope': parsed['scope'],
            'hypotheses': [{'kind': 'direct_argument', 'status': direct},
                           {'kind': 'inferred_goal', 'status': goal}],
            'evidence': {'candidate_clause': clause_ids[0], 'help_clause': help_clause,
                         'case_ending_cue': object_marked},
            'missing_evidence': missing,
            'semantic_truth_verified': False}
