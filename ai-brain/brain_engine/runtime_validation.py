"""Opt-in, bounded client-side probe of an already loaded Ollama model.

Not a sandbox or a server cancellation guarantee. No process start.
Loaded-only checks are best effort, not an atomic guarantee against model reload.
"""
import json
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('redirect_refused')


def local_json(path, payload=None):
    # Fixed loopback target, ignore proxy environment and refuse redirects.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    body = None if payload is None else json.dumps(payload).encode('utf-8')
    request = urllib.request.Request('http://127.0.0.1:11434' + path, data=body,
                                     headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=3) as response:
        raw = response.read(65537)
    if len(raw) > 65536:
        raise ValueError('response_too_large')
    return json.loads(raw.decode('utf-8'))


def validate_loaded_candidate(plan, policy, transport=None):
    """At most one POST. Policy authorization is never inferred from discovery."""
    report = {'status': 'blocked', 'reason': 'probe_not_authorized', 'attempts': [],
              'model_request_sent': False, 'execution_verified': False,
              'production_selection_authorized': False,
              'limits': '3s socket timeout, 64KiB response cap, 8 requested output tokens; server work may outlive client'}
    fields = {'schema', 'allow_loaded_model_probe', 'excluded_models'}
    if (not isinstance(policy, dict) or set(policy) != fields or type(policy.get('schema')) is not int or
            policy['schema'] != 1 or type(policy.get('allow_loaded_model_probe')) is not bool or
            not isinstance(policy.get('excluded_models'), list) or
            any(not isinstance(x, str) for x in policy['excluded_models'])):
        return {**report, 'reason': 'probe_policy_invalid'}
    if not policy['allow_loaded_model_probe']:
        return report
    if plan.get('status') != 'validation_required':
        return {**report, 'reason': 'no_validation_candidate'}
    candidates = [c for c in plan.get('candidates', []) if c.get('engine_id') == 'ollama' and
                  c.get('status') == 'needs_validation' and c.get('model') not in policy['excluded_models']]
    if not candidates:
        return {**report, 'reason': 'no_supported_candidate'}
    transport = local_json if transport is None else transport
    try:
        loaded = transport('/api/ps')
        if not isinstance(loaded, dict) or not isinstance(loaded.get('models'), list):
            raise ValueError('invalid_loaded_model_schema')
        names = {m['name'] for m in loaded['models'] if isinstance(m, dict) and isinstance(m.get('name'), str)}
        candidates = sorted((c for c in candidates if c['model'] in names), key=lambda c: c['model'])
        if not candidates:
            return {**report, 'reason': 'no_already_loaded_candidate'}
        model = candidates[0]['model']
        # Recheck immediately before POST; still not an atomic server-side lease.
        current = transport('/api/ps')
        if not isinstance(current, dict) or not isinstance(current.get('models'), list) or not any(
                isinstance(m, dict) and m.get('name') == model for m in current['models']):
            return {**report, 'reason': 'loaded_candidate_changed'}
        report['model_request_sent'] = True  # attempted, not proof of server receipt
        report['attempts'] = [{'engine_id': 'ollama', 'model': model, 'status': 'request_attempted'}]
        response = transport('/api/chat', {'model': model, 'stream': False,
            'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
            'options': {'num_predict': 8, 'num_ctx': 512}})
        if (not isinstance(response, dict) or response.get('model') != model or response.get('done') is not True or
                not isinstance(response.get('message'), dict) or
                not isinstance(response['message'].get('content'), str) or not response['message']['content'].strip()):
            raise ValueError('invalid_probe_response')
        report['attempts'][0]['status'] = 'nonempty_response_received'
        return {**report, 'status': 'response_observed', 'reason': None,
                'semantic_correctness_verified': False, 'scope': 'this_request_only'}
    except Exception as exc:
        if report['attempts']:
            report['attempts'][0]['status'] = 'failed_or_unconfirmed'
        return {**report, 'status': 'failed', 'reason': type(exc).__name__}
