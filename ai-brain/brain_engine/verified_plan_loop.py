"""Research-only plan/delegation/verification ledger, not a language interpreter.

Claims from a delegate never become verified by their own assertion. An external
checker must supply a matching digest of an artifact and an explicit verdict.
This proves binding of a local record, NOT the correctness of the checker or truth.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import json


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


@dataclass
class Step:
    goal: str
    context_digest: str
    question_target: str
    assumptions: tuple[str, ...]
    required_evidence: tuple[str, ...]
    verifier: str
    proposal: object = None
    proposal_digest: str = ''
    status: str = 'planned'
    failure: str = ''
    history: list = field(default_factory=list)

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip() for v in
               (self.goal, self.context_digest, self.question_target, self.verifier)):
            raise ValueError('goal, context, target, verifier required')
        if not isinstance(self.assumptions, tuple) or not isinstance(self.required_evidence, tuple):
            raise ValueError('explicit assumptions and evidence tuples required')
        if any(not isinstance(v, str) or not v.strip() for v in
               self.assumptions + self.required_evidence):
            raise ValueError('blank assumption or evidence')

    def delegate_result(self, proposal, *, context_digest, question_target):
        if self.status != 'planned':
            raise ValueError('step already used; create a new step for retry')
        if context_digest != self.context_digest or question_target != self.question_target:
            self.status = 'blocked'
            self.failure = 'context_or_target_mismatch'
            self.history.append(self.failure)
            return
        self.proposal = proposal
        self.proposal_digest = digest(proposal)
        self.status = 'proposed'
        self.history.append('proposed_unverified')

    def verify(self, *, artifact_digest, verifier, passed, evidence):
        if self.status != 'proposed':
            raise ValueError('only proposed steps can be checked')
        if verifier != self.verifier or artifact_digest != self.proposal_digest:
            self.status = 'blocked'
            self.failure = 'verifier_or_artifact_mismatch'
        elif type(passed) is not bool or not passed:
            self.status = 'blocked'
            self.failure = 'checker_failed'
        elif not isinstance(evidence, dict) or any(
                not isinstance(evidence.get(k), str) or not evidence[k].strip()
                for k in self.required_evidence):
            self.status = 'blocked'
            self.failure = 'evidence_missing'
        else:
            self.status = 'checked'
            self.history.append('checker_passed_not_world_truth')
            return
        self.history.append(self.failure)

    def report(self):
        return {'status': self.status, 'failure': self.failure,
                'proposal_digest': self.proposal_digest,
                'checker_recorded': self.status == 'checked',
                'semantic_truth_verified': False, 'history': list(self.history)}
