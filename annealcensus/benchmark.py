"""Compare a complete or incomplete particle result to its actual target temperature."""
from .exact import exact, local_normalizer
from .marginal import summary


def _signed_evidence_error(target, result, temperature):
    """Signed estimate-minus-reference deviation at a reported temperature.

    The large common constant is canceled before subtraction. A ledger without
    local increments cannot resolve this deviation; ``None`` says the precision
    basis is missing instead of claiming a zero deviation.
    """
    local = result.local_log_evidence
    if local is None:
        return None, None
    return 'local', local - local_normalizer(target, temperature)


def compare(target, result):
    log_normalizer, expected = exact(target, result.temperature)
    measured = summary(result.population.states, result.population.log_weights, target.width)
    precision, error = _signed_evidence_error(target, result, result.temperature)
    return {'temperature': result.temperature,
            'log_evidence': result.log_evidence,
            'exact_log_evidence': log_normalizer,
            'log_evidence_error': error,
            'precision': precision,
            'max_bit_error': max(abs(l - r) for l, r in zip(expected['bits'], measured['bits'])),
            'cardinality_total_variation': sum(abs(l-r) for l, r in zip(expected['count'], measured['count'])) / 2}


def evidence_error(target, result, *, tolerance=None):
    """Signed particle log-evidence minus the exact reference.

    The reference is enumerated at the actual reported temperature of the run,
    so a partial or resumed result is checked where it really stopped. When the
    caller supplies an absolute ``tolerance``, the report also states whether
    the deviation is within it. A legacy result whose rounded history cannot
    support the deviation reports ``precision`` as ``None`` and withholds the
    value rather than publishing zero.
    """
    precision, error = _signed_evidence_error(target, result, result.temperature)
    report = {'temperature': result.temperature, 'precision': precision}
    if precision is None:
        report['reason'] = 'rounded_history_cannot_resolve_deviation'
        report['log_evidence_error'] = None
        if tolerance is not None:
            report['within_tolerance'] = None
    else:
        report['log_evidence_error'] = error
        if tolerance is not None:
            report['within_tolerance'] = abs(error) <= tolerance
    return report
