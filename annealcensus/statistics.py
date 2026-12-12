"""Report where the annealing work was spent and whether resampling dominated."""
from math import inf


def accounting(result, session=None):
    proposals = sum(stage.proposed for stage in result.stages)
    accepted = sum(stage.accepted for stage in result.stages)
    lowest = min((stage.effective_after_weighting for stage in result.stages), default=inf)
    stats = {'proposals': proposals, 'accepted': accepted,
             'acceptance_rate': accepted / proposals if proposals else None,
             'resamplings': sum(stage.resampled for stage in result.stages),
             'lowest_ess': lowest if result.stages else None}
    if session is not None:
        # Money already drawn on the unfinished next temperature is tracked
        # separately: it never leaks into the published stage receipts.
        pending = session.pending
        stats['pending_proposals'] = 0 if pending is None else pending.attempted
        stats['pending_accepted'] = 0 if pending is None else pending.accepted
        stats['proposals_used'] = session.proposals_used
    return stats
