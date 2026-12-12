"""Check directed proposal flows on a selected exact state pair.

The check uses the proposal chances the run actually applied in each direction.
A pair is reversible only when both endpoints carry positive target mass and
both directions can be offered; such a pair keeps its real opportunities and
must balance.  One-way or zero-mass pairs are reported as such instead of
being silently forced into a symmetric flow.
"""
from dataclasses import dataclass
from math import exp, isclose, isinf, log
from .kernel import acceptance
from .proposal import describe, opportunity


@dataclass(frozen=True)
class Flow:
    """A directed-flow receipt that names the run configuration it covers.

    ``forward_flow`` and ``reverse_flow`` are the two directed flows expressed
    relative to the larger of the pair (so one of them is ``1.0`` when both are
    positive); ``balanced`` is ``True`` when they agree to ``tolerance``.
    """

    left: int
    right: int
    temperature: float
    covers: dict
    forward_opportunity: float
    reverse_opportunity: float
    forward_flow: float
    reverse_flow: float
    reversible: bool
    balanced: bool
    one_way: tuple = ()
    zero_mass: tuple = ()

    def __bool__(self):
        return self.balanced and self.reversible

    def as_dict(self):
        return {'left': self.left, 'right': self.right, 'temperature': self.temperature,
                'covers': dict(self.covers), 'forward_opportunity': self.forward_opportunity,
                'reverse_opportunity': self.reverse_opportunity,
                'forward_flow': self.forward_flow, 'reverse_flow': self.reverse_flow,
                'reversible': self.reversible, 'balanced': self.balanced,
                'one_way': self.one_way, 'zero_mass': self.zero_mass}


def _log_flow(target, source, destination, temperature, proposal):
    mass = target.log_density(source, temperature)
    chance = opportunity(proposal, source, destination, target.width, temperature)
    if isinf(mass) or chance <= 0:
        return float('-inf')
    accepted = acceptance(target, source, destination, temperature, proposal)
    if accepted <= 0:
        return float('-inf')
    return mass + log(chance) + log(accepted)


def verify_flow(target, left, right, temperature, proposal=None, *, config=None, tolerance=1e-10):
    """Check the directed flows between ``left`` and ``right`` at ``temperature``.

    ``proposal`` defaults to the symmetric neighborhood proposal.  ``config``
    optionally names the annealing controls the receipt should cover.  The
    returned :class:`Flow` is truthy exactly for a reversible pair whose two
    directed flows balance.
    """
    width = target.width
    for state in (left, right):
        if type(state) is not int or not 0 <= state < 1 << width:
            raise ValueError('flow endpoint outside the finite support')
    if left == right:
        raise ValueError('flow endpoints must be distinct states')
    if not 0 <= temperature <= 1:
        raise ValueError('temperature must be in [0, 1]')
    forward_chance = opportunity(proposal, left, right, width, temperature)
    reverse_chance = opportunity(proposal, right, left, width, temperature)
    positive = not isinf(target.log_density(left, temperature)) and not isinf(
        target.log_density(right, temperature))
    zero_mass = tuple(state for state in (left, right)
                      if isinf(target.log_density(state, temperature)))
    one_way = ()
    if forward_chance > 0 and reverse_chance <= 0:
        one_way = (left, right)
    elif reverse_chance > 0 and forward_chance <= 0:
        one_way = (right, left)
    reversible = positive and forward_chance > 0 and reverse_chance > 0
    forward = _log_flow(target, left, right, temperature, proposal)
    reverse = _log_flow(target, right, left, temperature, proposal)
    if isinf(forward) and isinf(reverse):
        forward_flow = reverse_flow = 0.0
        balanced = True
    else:
        peak = max(forward, reverse)
        forward_flow = exp(forward - peak) if not isinf(forward) else 0.0
        reverse_flow = exp(reverse - peak) if not isinf(reverse) else 0.0
        balanced = isclose(forward_flow, reverse_flow, rel_tol=tolerance, abs_tol=1e-15)
    covers = {'proposal': describe(proposal), 'temperature': temperature, 'state_width': width}
    if config is not None:
        for field in ('particles', 'sweeps', 'resample_below', 'resampling'):
            value = getattr(config, field, None)
            if value is not None:
                covers[field] = value
    return Flow(left, right, temperature, covers, forward_chance, reverse_chance,
                forward_flow, reverse_flow, reversible, balanced, one_way, zero_mass)
