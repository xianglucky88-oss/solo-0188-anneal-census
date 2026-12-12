"""Exact full-model conditional statistics given the mobile-bit assignment.

The held (report-only) variables are deliberately small, so their conditional
joint distribution can be enumerated exactly.  For one particle at temperature
``T`` with mobile value ``m`` we enumerate every completion over the held bits
under the *full* declared model and normalize

    p(h | m, T) proportional to Target.log_density(combine(m, h), T).

The resulting marginals, pairwise co-activation probabilities and
total-activation-count distribution are exact conditional full-model
quantities rather than particle approximations.
"""
from .bits import active, check_state
from .logs import logsumexp
from .weights import linear
from .role import BitRoles


def held_configurations(roles):
    """All compact held-bit configurations, in increasing integer order."""
    return range(1 << len(roles.held))


def conditional_log_table(target, roles, mobile_packed, temperature):
    """Log-conditional mass for every compact held configuration."""
    if not isinstance(roles, BitRoles):
        raise ValueError('roles must be a BitRoles declaration')
    if not 0.0 <= temperature <= 1.0:
        raise ValueError('temperature must be in [0, 1]')
    values = []
    for held_packed in held_configurations(roles):
        state = roles.combine(mobile_packed, held_packed)
        values.append(target.log_density(state, temperature))
    normalizer = logsumexp(values)
    return tuple(value - normalizer for value in values)


def conditional_report(target, roles, mobile_packed, temperature):
    """Exact conditional full-model statistics for one particle."""
    probabilities = linear(conditional_log_table(target, roles, mobile_packed, temperature))
    width = target.width
    bits = [0.0] * width
    pairs = {(i, j): 0.0 for i in range(width) for j in range(i + 1, width)}
    count = [0.0] * (width + 1)
    for held_packed, probability in enumerate(probabilities):
        state = roles.combine(mobile_packed, held_packed)
        check_state(state, width)
        selected = tuple(active(state))
        count[len(selected)] += probability
        for order, bit in enumerate(selected):
            bits[bit] += probability
            for other in selected[order + 1:]:
                pairs[bit, other] += probability
    return {
        'temperature': float(temperature),
        'mobile': int(mobile_packed),
        'held_joint': probabilities,
        'bits': tuple(bits),
        'pairs': pairs,
        'count': tuple(count),
    }
