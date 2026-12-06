"""Restricted structured reasoning pilot with versioned evidence.

No natural-language extraction. Same person AND concrete date must be established
by the caller. A busy interval within the claimed interval is a counterexample;
absence of such evidence is not proof of availability.
"""
from copy import deepcopy


class ConditionalJudgment:
    def __init__(self, person, date, start=720, end=1440):
        from datetime import date as Date
        if not isinstance(person, str) or not person.strip():
            raise ValueError('person required')
        try:
            if Date.fromisoformat(date).isoformat() != date:
                raise ValueError('noncanonical date')
        except (TypeError, ValueError):
            raise ValueError('concrete ISO date required') from None
        self._interval(start, end)
        self._claim = {'person': person, 'date': date, 'start': start, 'end': end,
                       'meaning': 'available_at_every_time_in_half_open_interval'}
        self._evidence = {}
        self._history = []
        self._record('initial')

    @staticmethod
    def _interval(start, end):
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= 1440:
            raise ValueError('minute interval [start,end) required')

    def _record(self, reason):
        conflicts, unresolved, irrelevant, supports = [], [], [], []
        existential, ambiguous = [], []
        positive, negative = [], []
        start, end = self._claim['start'], self._claim['end']
        for key, item in self._evidence.items():
            if not item['active']:
                continue
            # A known mismatch suffices for irrelevance, even if another scope field is unknown.
            if ((item['person'] is not None and item['person'] != self._claim['person']) or
                    (item['date'] is not None and item['date'] != self._claim['date'])):
                irrelevant.append(key)
            elif item['person'] is None or item['date'] is None:
                unresolved.append(key)
            elif max(item['start'], start) < min(item['end'], end):
                interval = (max(item['start'], start), min(item['end'], end), key)
                if item['kind'] == 'available':
                    positive.append(interval)
                    supports.append(key)
                elif item['kind'] == 'available_some':
                    existential.append(key)
                elif item['kind'] == 'available_unknown':
                    ambiguous.append(key)
                else:
                    negative.append(interval)
                    conflicts.append(key)
            else:
                irrelevant.append(key)
        # Positive facts must cover the whole claim, not just a matching keyword or one slot.
        cursor, gaps = start, []
        for left, right, _ in sorted(positive):
            if left > cursor:
                gaps.append([cursor, left])
            cursor = max(cursor, right)
        if cursor < end:
            gaps.append([cursor, end])
        contradictions = [{'available': pos[2], 'unavailable': neg[2],
                           'overlap': [max(pos[0], neg[0]), min(pos[1], neg[1])]}
                          for pos in positive for neg in negative
                          if max(pos[0], neg[0]) < min(pos[1], neg[1])]
        if contradictions:
            verdict = 'inconsistent_evidence_under_recorded_assumptions'
        elif conflicts:
            verdict = 'contradicted_under_recorded_assumptions'
        elif not gaps:
            verdict = 'supported_under_recorded_assumptions'
        else:
            verdict = 'unsupported_not_established_false'
        self._history.append({'revision': len(self._history), 'reason': reason,
            'claim': deepcopy(self._claim), 'evidence_snapshot': deepcopy(self._evidence),
            'verdict': verdict,
            'existential_evidence': sorted(existential), 'ambiguous_quantifier': sorted(ambiguous),
            'support_evidence': sorted(supports), 'uncovered_intervals': gaps,
            'evidence_conflicts': contradictions,
            'conflict_evidence': sorted(conflicts), 'unresolved_scope': sorted(unresolved),
            'irrelevant_to_claim': sorted(irrelevant),
            'assumptions': ['busy interval means unavailable', 'available interval means available throughout that interval', 'caller resolved person/date and same local clock',
                            'source correctness is not independently verified'],
            'world_truth_verified': False})

    def add_busy(self, evidence_id, person, date, start, end, source):
        self._add_interval('unavailable', evidence_id, person, date, start, end, source)

    def add_available(self, evidence_id, person, date, start, end, source):
        self._add_interval('available', evidence_id, person, date, start, end, source)

    def add_availability(self, evidence_id, person, date, start, end, source, *, quantifier):
        kinds = {'throughout': 'available', 'some': 'available_some', 'unknown': 'available_unknown'}
        if not isinstance(quantifier, str) or quantifier not in kinds:
            raise ValueError('explicit quantifier required')
        self._add_interval(kinds[quantifier], evidence_id, person, date, start, end, source)

    def _add_interval(self, kind, evidence_id, person, date, start, end, source):
        from datetime import date as Date
        self._interval(start, end)
        if not isinstance(evidence_id, str) or not evidence_id.strip() or evidence_id in self._evidence:
            raise ValueError('unique evidence ID required')
        if person is not None and (not isinstance(person, str) or not person.strip()):
            raise ValueError('person must be resolved or None')
        if date is not None:
            try:
                if Date.fromisoformat(date).isoformat() != date:
                    raise ValueError('date')
            except (TypeError, ValueError):
                raise ValueError('date must be concrete or None') from None
        if not isinstance(source, str) or not source.strip():
            raise ValueError('source reference required')
        self._evidence[evidence_id] = {'person': person, 'date': date, 'start': start, 'end': end,
                                       'source': source, 'kind': kind, 'active': True}
        self._record('evidence_added:' + evidence_id)

    def withdraw(self, evidence_id, reason):
        if evidence_id not in self._evidence or not self._evidence[evidence_id]['active']:
            raise ValueError('active evidence required')
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('withdrawal reason required')
        self._evidence[evidence_id]['active'] = False
        self._record('evidence_withdrawn:' + evidence_id + ':' + reason)

    def snapshot(self):
        return deepcopy({'claim': self._claim, 'history': self._history, 'current': self._history[-1]})
