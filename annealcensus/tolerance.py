"""Stable fingerprints and tolerance-checked completed temperatures."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json

from .exact import exact
from .weights import linear


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('ascii')


def fingerprint(value):
    return sha256(_canonical(value)).hexdigest()


def model_fingerprint(target):
    return fingerprint(asdict(target))


def roles_fingerprint(roles):
    return fingerprint({'width': roles.width, 'held': roles.held})


@dataclass(frozen=True)
class Tolerances:
    evidence: float
    weight: float
    probability: float

    def __post_init__(self):
        for name, value in (('evidence', self.evidence), ('weight', self.weight),
                            ('probability', self.probability)):
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f'{name} tolerance must be a positive number')
        object.__setattr__(self, 'evidence', float(self.evidence))
        object.__setattr__(self, 'weight', float(self.weight))
        object.__setattr__(self, 'probability', float(self.probability))


def _check_probability_maps(expected, measured, tolerance, label, failures):
    if set(expected) != set(measured):
        failures.append(f'{label}: key set mismatch')
        return
    for key in expected:
        gap = abs(expected[key] - measured[key])
        if gap > tolerance:
            failures.append(f'{label}[{key}]: gap {gap:.3g} exceeds {tolerance:.3g}')


def check_temperature(target, report, population, tolerances):
    """Verify one delivered temperature against the exact full model."""
    exact_log_evidence, exact_summary = exact(target, report.temperature)
    failures = []
    evidence_gap = abs(report.log_evidence - exact_log_evidence)
    if evidence_gap > tolerances.evidence:
        failures.append(f'evidence: gap {evidence_gap:.3g} exceeds {tolerances.evidence:.3g}')

    weights = linear(population.log_weights)
    weight_total = sum(weights)
    if abs(weight_total - 1.0) > tolerances.weight:
        failures.append(f'weight total {weight_total:.12g} not normalized within {tolerances.weight:.3g}')
    if any(not 0.0 <= weight <= 1.0 + tolerances.weight for weight in weights):
        failures.append('particle weight outside the valid probability range')

    batch = report.batch
    for index, (expected, measured) in enumerate(zip(exact_summary['bits'], batch['bits'])):
        if abs(expected - measured) > tolerances.probability:
            failures.append(f'bit[{index}]: gap {abs(expected-measured):.3g} exceeds tolerance')
    _check_probability_maps(exact_summary['pairs'], batch['pairs'],
                            tolerances.probability, 'pair', failures)
    for index, (expected, measured) in enumerate(zip(exact_summary['count'], batch['count'])):
        if abs(expected - measured) > tolerances.probability:
            failures.append(f'count[{index}]: gap {abs(expected-measured):.3g} exceeds tolerance')

    # Every per-particle report must be an exact conditional distribution:
    # held configurations sum to one and marginals stay in [0, 1].
    for particle_id, particle in enumerate(report.particles):
        total = sum(particle['held_joint'])
        if abs(total - 1.0) > tolerances.probability:
            failures.append(f'particle {particle_id}: conditional joint sums to {total:.6g}')
        if any(not 0.0 <= p <= 1.0 + tolerances.probability for p in particle['held_joint']):
            failures.append(f'particle {particle_id}: conditional probability out of range')
    return {'temperature': report.temperature, 'passed': not failures,
            'evidence_gap': evidence_gap, 'failures': tuple(failures)}


def check_stop(result, expected_stop):
    """The stop state is checked exactly rather than within a tolerance."""
    allowed = ('target', 'stagnant', 'leg_limit', 'paused')
    if expected_stop not in allowed:
        raise ValueError('unknown expected stop state')
    return {'passed': result.reason == expected_stop, 'reason': result.reason,
            'expected': expected_stop}


def check_run(target, result, tolerances, expected_stop):
    temperature_checks = tuple(
        check_temperature(target, report, result.population, tolerances)
        for report in result.reports)
    stop = check_stop(result, expected_stop)
    passed = stop['passed'] and all(item['passed'] for item in temperature_checks)
    return {'passed': passed, 'stop': stop, 'temperatures': temperature_checks}
