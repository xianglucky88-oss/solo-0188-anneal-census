"""Report where the annealing work was spent and whether resampling dominated."""
from math import inf


def accounting(result):
    proposals = sum(stage.proposed for stage in result.stages)
    accepted = sum(stage.accepted for stage in result.stages)
    lowest = min((stage.effective_after_weighting for stage in result.stages), default=inf)
    return {'proposals': proposals, 'accepted': accepted, 'acceptance_rate': accepted / proposals if proposals else None,
            'resamplings': sum(stage.resampled for stage in result.stages),
            'lowest_ess': lowest if result.stages else None,
            'stayed': sum(stage.stayed for stage in result.stages),
            'unoffered': sum(stage.unoffered for stage in result.stages),
            'self_targeted': sum(stage.self_targeted for stage in result.stages),
            'directions': len(result.directions)}


def attempts(result):
    """Per directed move: how often it was attempted and how often it completed."""
    return {key: {'source': move.source, 'destination': move.destination,
                  'attempted': move.attempted, 'accepted': move.accepted}
            for key, move in result.directions.items()}


def directions(result):
    """Per directed move receipts, sorted by source and destination."""
    return tuple(result.directions[key] for key in sorted(result.directions))


def coverage(result):
    """How many directed moves were offered, attempted, completed and stayed."""
    rows = directions(result)
    return {'directions': len(rows),
            'attempts': sum(row.attempted for row in rows),
            'completions': sum(row.accepted for row in rows),
            'stays': sum(stage.stayed for stage in result.stages),
            'unoffered': sum(stage.unoffered for stage in result.stages)}
