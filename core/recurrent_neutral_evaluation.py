"""Offline signed learning-measurement contract, not a strategy or fitness rule."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from json import dumps
from math import isfinite
from typing import Any

SCENARIOS = ('base', 'stress')
LOCAL = ('CONTINUE', 'ENTRY_TOGGLE')
FULL = ('PORTFOLIO_P0', 'FROZEN_METHOD')
METRICS = ('total_return', 'max_drawdown', 'closed_trade_count', 'buy_fills', 'cagr')
COUNTS = ('closed_trade_count', 'buy_fills')
SCOPE_KEYS = ('start', 'end', 'as_of', 'data_sha256', 'opening_account_sha256',
              'pending_orders_sha256', 'cost_sha256', 'revision_sha256',
              'action_space_sha256', 'budget_sha256')
ROLES = ('candidate', 'reference')


def digest(value: Any) -> str:
    return sha256(dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _day(value: Any) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError('noncanonical_date')
    return parsed


def _num(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _scope_valid(scope: dict) -> bool:
    return (set(scope) == set(SCOPE_KEYS) and all(_hex(scope[k]) for k in SCOPE_KEYS[3:])
            and _day(scope['as_of']) < _day(scope['start']) <= _day(scope['end']))


def _binding(value: Any, comparator: str) -> bool:
    if not isinstance(value, dict):
        return False
    if comparator in FULL:
        return set(value) == {'path_sha256'} and _hex(value['path_sha256'])
    return (set(value) == {'policy_sha256', 'entries_enabled'} and _hex(value['policy_sha256'])
            and type(value['entries_enabled']) is bool)


def _validate(row: dict, expected: str, scope: dict, scenario: str, comparator: str) -> None:
    if not _hex(expected) or digest(row) != expected:
        raise ValueError('receipt_digest_mismatch')
    if row.get('scope') != scope or row.get('scenario') != scenario or row.get('comparator') != comparator:
        raise ValueError('scope_scenario_or_comparator_mismatch')
    if row.get('status') != 'complete':
        raise ValueError('incomplete_receipt')
    if not isinstance(row.get('receipt_id'), str) or not row['receipt_id']:
        raise ValueError('missing_receipt_id')
    if not _binding(row.get('binding'), comparator) or not _hex(row.get('method_sha256')):
        raise ValueError('invalid_action_path_or_method')
    dispositions = ('MODEL_COMMITMENT', 'CONTROL', 'NO_VALID_COMMITMENT') if comparator in LOCAL else ('FULL_PATH',)
    if row.get('disposition') not in dispositions:
        raise ValueError('invalid_disposition')
    if comparator in LOCAL:
        evidence = row.get('decision_evidence')
        if not isinstance(evidence, dict) or any(
            not isinstance(k, str) or not k or _day(v) > _day(scope['as_of']) for k, v in evidence.items()
        ):
            raise ValueError('future_or_invalid_evidence')
        if row['disposition'] == 'MODEL_COMMITMENT' and not _hex(row.get('decision_sha256')):
            raise ValueError('missing_decision_digest')
    m = row.get('metrics')
    if not isinstance(m, dict) or set(m) != set(METRICS):
        raise ValueError('missing_metrics')
    if not (_num(m['total_return']) and m['total_return'] >= -1
            and _num(m['max_drawdown']) and 0 <= m['max_drawdown'] <= 1
            and all(type(m[k]) is int and m[k] >= 0 for k in COUNTS)
            and (m['cagr'] is None or (_num(m['cagr']) and m['cagr'] >= -1))):
        raise ValueError('invalid_metrics')


def compare(*, scope: dict, comparator: str, candidate: dict, reference: dict,
            expected_digests: dict, expected_bindings: dict, expected_methods: dict) -> dict:
    """Compare independently admitted, sealed normalized receipts with signed outcomes.

    The assessor must independently establish the exact scope, comparator, bindings,
    receipt seals, action/replay provenance, and full-path chronology. Digest checking
    checks consistency with that custody, not authenticity of a caller-created seal.
    For full paths, opening identity is the initial replay state, not a later boundary.
    """
    result = {'comparator': comparator, 'comparable': False, 'reason': None,
              'scenario_effects': None, 'worst_cost_return_lift': None, 'max_drawdown_delta': None,
              'unchanged_action': None, 'valid_model_commitment': None, 'new_entry_counts': None,
              'scope_sha256': None, 'candidate_binding': None, 'decision_sha256': None, 'as_of': None,
              'reference_binding': None, 'candidate_method_sha256': None, 'reference_method_sha256': None}
    try:
        if comparator not in LOCAL + FULL or not _scope_valid(scope):
            raise ValueError('invalid_comparator_or_scope')
        if any(set(v) != set(ROLES) for v in (expected_digests, expected_bindings, expected_methods)):
            raise ValueError('missing_custody')
        if set(candidate) != set(SCENARIOS) or set(reference) != set(SCENARIOS) or any(
            set(expected_digests[k]) != set(SCENARIOS) for k in ROLES
        ):
            raise ValueError('missing_or_extra_scenario')
        ids = set()
        if comparator in FULL and any(set(expected_bindings[r]) != set(SCENARIOS) for r in ROLES):
            raise ValueError('missing_scenario_path_binding')
        for role, values in zip(ROLES, (candidate, reference), strict=True):
            for label in SCENARIOS:
                row = values[label]
                _validate(row, expected_digests[role][label], scope, label, comparator)
                if row['receipt_id'] in ids:
                    raise ValueError('duplicate_receipt')
                ids.add(row['receipt_id'])
                expected_binding = expected_bindings[role] if comparator in LOCAL else expected_bindings[role][label]
                if row['binding'] != expected_binding or row['method_sha256'] != expected_methods[role]:
                    raise ValueError('binding_or_method_mismatch')
            if len({values[s]['disposition'] for s in SCENARIOS}) != 1:
                raise ValueError('disposition_mismatch')
        a, b = (expected_bindings[role] for role in ROLES)
        same = a == b
        same_method = expected_methods['candidate'] == expected_methods['reference']
        commitment = candidate['base']['disposition'] == 'MODEL_COMMITMENT'
        decision = candidate['base'].get('decision_sha256')
        if comparator in LOCAL:
            if not commitment or not same_method or reference['base']['disposition'] != 'CONTROL':
                raise ValueError('not_valid_local_commitment_and_control')
            if decision != candidate['stress'].get('decision_sha256') or (
                candidate['base']['decision_evidence'] != candidate['stress']['decision_evidence']
            ):
                raise ValueError('decision_mismatch')
        if comparator == 'ENTRY_TOGGLE' and (a['policy_sha256'] != b['policy_sha256'] or same):
            raise ValueError('not_same_policy_entry_toggle')
        if comparator == 'FROZEN_METHOD' and same_method:
            raise ValueError('not_distinct_researcher_methods')
        effects, entries = {}, {}
        for label in SCENARIOS:
            x, y = candidate[label]['metrics'], reference[label]['metrics']
            effects[label] = {k: None if x[k] is None or y[k] is None else x[k] - y[k] for k in METRICS}
            if not all(v is None or _num(v) for v in effects[label].values()):
                raise ValueError('nonfinite_effect')
            entries[label] = {'candidate': x['buy_fills'], 'reference': y['buy_fills']}
        if same and comparator == 'CONTINUE' and any(
            any(v not in (None, 0) for v in row.values()) for row in effects.values()
        ):
            raise ValueError('unchanged_action_different_outcome')
        return {**result, 'comparable': True, 'scenario_effects': effects,
                'worst_cost_return_lift': min(r['total_return'] for r in effects.values()),
                'max_drawdown_delta': max(r['max_drawdown'] for r in effects.values()),
                'unchanged_action': same if comparator in LOCAL else None,
                'valid_model_commitment': commitment if comparator in LOCAL else None,
                'new_entry_counts': entries, 'scope_sha256': digest(scope),
                'candidate_binding': dict(a), 'decision_sha256': decision if comparator in LOCAL else None,
                'as_of': scope['as_of'], 'reference_binding': dict(b),
                'candidate_method_sha256': expected_methods['candidate'],
                'reference_method_sha256': expected_methods['reference']}
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        return {**result, 'reason': str(exc)}


def grade_claim(comparison: dict, claim: dict | None, *, admitted_claim_sha256: str | None) -> dict:
    """Grade only assessor-admitted precommitments (not copied verdicts or rationale)."""
    output = {'verdict': 'inconclusive', 'signed_effects': None}
    if not comparison.get('comparable') or comparison.get('unchanged_action') or claim is None:
        return output
    try:
        if not _hex(admitted_claim_sha256) or digest(claim) != admitted_claim_sha256:
            raise ValueError('missing_or_changed_precommitment')
        for key in ('comparator', 'scope_sha256', 'candidate_binding', 'reference_binding',
                    'candidate_method_sha256', 'reference_method_sha256', 'decision_sha256', 'as_of'):
            if claim[key] != comparison[key]:
                raise ValueError('claim_binding_mismatch')
        metric = 'closed_trade_count' if claim['metric'] == 'closed_trades' else claim['metric']
        unit, direction, minimum = (claim[k] for k in ('unit', 'direction', 'minimum_effect'))
        if (comparison['comparator'] not in LOCAL or metric not in METRICS
                or unit != ('count' if metric in COUNTS else 'fraction')
                or direction not in ('increase', 'decrease') or not _num(minimum) or minimum <= 0
                or (unit == 'fraction' and minimum > 1) or (unit == 'count' and int(minimum) != minimum)):
            raise ValueError('invalid_forecast_contract')
        effects = {s: comparison['scenario_effects'][s][metric] for s in SCENARIOS}
        if any(v is None for v in effects.values()):
            return {**output, 'reason': 'missing_metric'}
        sign = 1 if direction == 'increase' else -1
        signed = {s: sign * effects[s] for s in SCENARIOS}
        return {'verdict': 'supported' if all(v > 0 and v >= minimum for v in signed.values()) else 'rejected',
                'signed_effects': signed}
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        return {**output, 'reason': str(exc)}
