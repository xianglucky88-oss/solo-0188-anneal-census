"""Audit that moves preserve the held-bit marginal of the original model.

Two properties are checked.

* **No held bit ever changes along a lineage.**  Because resampling reorders
  particles, states are compared through the stable ancestor identity rather
  than by array position: every particle's held bits must equal the held bits
  of the initial particle sharing that ancestor; only mobile bits may differ.
* **Marginal tracking.**  At each delivered temperature the weighted empirical
  held-bit marginal must match the exact full-model marginal at that
  temperature within tolerance.  The mobile-only Metropolis kernel leaves the
  full tempered target invariant, so it introduces no held-bit bias.
"""
from .bits import active
from .exact import exact
from .weights import linear


def held_bits_unchanged(roles, initial_states, final_states, final_ancestors):
    """Verify held bits are constant along every lineage.

    ``final_ancestors[i]`` names the initial particle that position ``i``
    descends from, so the comparison is made against
    ``initial_states[final_ancestors[i]]``.
    """
    if len(final_states) != len(final_ancestors):
        raise ValueError('final states and ancestors must have the same length')
    mask = roles.held_mask
    violations = tuple(
        position for position, (state, ancestor) in
        enumerate(zip(final_states, final_ancestors))
        if (state & mask) != (initial_states[ancestor] & mask))
    return {'preserved': not violations, 'violations': violations}


def held_marginals(roles, states, log_weights):
    weights = linear(log_weights)
    marginals = {bit: 0.0 for bit in roles.held}
    for state, weight in zip(states, weights):
        for bit in active(state):
            if bit in marginals:
                marginals[bit] += weight
    return marginals


def marginal_tracking(target, roles, result, tolerance):
    """Compare each delivered temperature's own snapshot against the exact model.

    The batch summary stored on every :class:`TemperatureReport` captures the
    weighted bit marginals at that temperature, so the audit uses the snapshot
    rather than the final population (which later resampling and mutation have
    moved away from earlier temperatures).
    """
    checks = []
    for report in result.reports:
        _, exact_summary = exact(target, report.temperature)
        gaps = {bit: abs(report.batch['bits'][bit] - exact_summary['bits'][bit])
                for bit in roles.held}
        checks.append({'temperature': report.temperature,
                       'max_gap': max(gaps.values(), default=0.0),
                       'passed': all(gap <= tolerance for gap in gaps.values())})
    return tuple(checks)
