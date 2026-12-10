"""Report where the annealing work was spent and whether resampling dominated."""
from math import inf


def accounting(result):
    proposals = sum(stage.proposed for stage in result.stages)
    accepted = sum(stage.accepted for stage in result.stages)
    lowest = min((stage.effective_after_weighting for stage in result.stages), default=inf)
    return {'proposals': proposals, 'accepted': accepted, 'acceptance_rate': accepted / proposals if proposals else None,
            'resamplings': sum(stage.resampled for stage in result.stages),
            'lowest_ess': lowest if result.stages else None}
