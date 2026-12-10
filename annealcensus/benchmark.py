"""Compare a complete or incomplete particle result to its actual target temperature."""
from .exact import exact
from .marginal import summary


def compare(target, result):
    log_normalizer, expected = exact(target, result.temperature)
    measured = summary(result.population.states, result.population.log_weights, target.width)
    return {'temperature': result.temperature, 'log_evidence_error': result.log_evidence - log_normalizer,
            'max_bit_error': max(abs(l - r) for l, r in zip(expected['bits'], measured['bits'])),
            'cardinality_total_variation': sum(abs(l-r) for l, r in zip(expected['count'], measured['count'])) / 2}
