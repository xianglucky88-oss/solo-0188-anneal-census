"""Validate published stage transitions, weight normalization and lineage bookkeeping."""
from math import isclose
from .logs import logsumexp


def verify(result, config):
    lower, parent_count, total = 0, config.particles, 0
    if len(result.stages) > config.budget.stages:
        return False
    for record in result.stages:
        if not (record.lower == lower < record.upper <= 1 and
                record.conditional_fraction + 1e-10 >= config.schedule.fraction and
                1-1e-9 <= record.effective_after_weighting <= config.particles and
                record.proposed == config.particles * config.sweeps and
                0 <= record.accepted <= record.proposed and 1 <= record.distinct_ancestors <= parent_count):
            return False
        lower, parent_count = record.upper, record.distinct_ancestors
        total += record.proposed
    return (total <= config.budget.proposals and lower == result.temperature and
            (lower == 1) == result.complete and len(result.population.states) == config.particles and
            len(set(result.population.ancestors)) == parent_count and
            isclose(logsumexp(result.population.log_weights), 0.0, abs_tol=1e-9))
