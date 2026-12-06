"""Side-effect-free planning from current observations, not execution certification."""
from __future__ import annotations


def build_environment_plan(environment: dict, candidates: list, policy: dict | None = None) -> dict:
    """Propose next checks without treating listing order as compatibility.

    Policy is intentionally limited to exclusions. It cannot authorize arbitrary
    URLs, process execution, downloads or model requests.
    """
    policy = {} if policy is None else policy
    if (not isinstance(policy, dict) or set(policy) - {'excluded_engines', 'excluded_models'} or
            any(not isinstance(v, list) or any(not isinstance(x, str) for x in v)
                for v in policy.values())):
        return {'status': 'blocked', 'reason': 'invalid_policy', 'candidates': [],
                'model_request_authorized': False}
    memory = environment.get('memory', {})
    plans = []
    seen = set()
    for candidate in candidates:
        engine, model = candidate['engine_id'], candidate['model']
        if (engine, model) in seen:
            continue
        seen.add((engine, model))
        excluded = engine in policy.get('excluded_engines', []) or model in policy.get('excluded_models', [])
        checks = ['runtime_protocol', 'model_resource_requirements', 'bounded_load_and_response_test']
        if memory.get('status') != 'measured':
            checks.insert(0, 'memory_observation')
        plans.append({**candidate, 'status': 'excluded' if excluded else 'needs_validation',
                      'reason': 'policy_exclusion' if excluded else 'listing_is_not_execution_proof',
                      'required_checks': [] if excluded else checks,
                      'runtime_verified': False, 'model_request_authorized': False})
    # Canonical display order only, never a quality or performance ranking.
    plans.sort(key=lambda p: (p['engine_id'], p['model']))
    return {'schema': 1, 'status': 'validation_required' if any(p['status'] != 'excluded' for p in plans) else 'no_candidate',
            'environment': environment, 'candidates': plans,
            'ordering_basis': 'stable_identity_not_performance',
            'selected_model': None, 'model_request_authorized': False,
            'fallback': 'memory_retrieval', 'execution_verified': False}
