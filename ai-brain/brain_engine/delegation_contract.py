"""Pre-delegation question/answer contract guard.

This only checks that a planned task has explicit, nonconflicting fields and that
review happens under the same frozen contract. It cannot understand Korean,
certify an annotator, license data, or validate a semantic answer.
"""
from dataclasses import dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class DelegationContract:
    goal: str
    input_unit: str
    output_fields: tuple[str, ...]
    field_definitions: tuple[str, ...]
    missing_value: str
    ambiguity_value: str
    acceptance_rule: str
    source_rights_status: str

    def __post_init__(self):
        values = (self.goal, self.input_unit, self.missing_value,
                  self.ambiguity_value, self.acceptance_rule, self.source_rights_status)
        if any(not isinstance(x, str) or not x.strip() for x in values):
            raise ValueError('explicit nonempty contract fields required')
        if (not isinstance(self.output_fields, tuple) or not self.output_fields or
                not isinstance(self.field_definitions, tuple) or
                len(self.output_fields) != len(self.field_definitions)):
            raise ValueError('each output field needs its own definition')
        if any(not isinstance(x, str) or not x.strip() for x in self.output_fields + self.field_definitions):
            raise ValueError('empty output field or definition')
        if len(set(self.output_fields)) != len(self.output_fields):
            raise ValueError('duplicate output field')
        if self.missing_value == self.ambiguity_value:
            raise ValueError('missing and ambiguous answers must differ')

    @property
    def fingerprint(self):
        payload = {key: getattr(self, key) for key in self.__dataclass_fields__}
        return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def check_review_contract(contract: DelegationContract, dispatched_fingerprint: str, answers: dict):
    """Structural check; never return a semantic correctness score."""
    if contract.fingerprint != dispatched_fingerprint:
        raise ValueError('contract changed since delegation; do not score retroactively')
    if not isinstance(answers, dict) or set(answers) != set(contract.output_fields):
        raise ValueError('answer fields do not match frozen contract')
    if any(not isinstance(x, str) or not x.strip() for x in answers.values()):
        raise ValueError('blank answer; use explicit missing or ambiguity marker')
    return {'structure_verified': True, 'semantics_verified': False, 'rights_verified': False}
