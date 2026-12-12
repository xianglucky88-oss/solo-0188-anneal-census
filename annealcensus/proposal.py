"""Symmetric neighborhood flips and caller-declared directional proposals.

A proposal may declare, for each source state and tempering temperature, which
destination states it is willing to offer and with what nonnegative
opportunity weight.  Declared chances may differ between the two directions of
a move; the annealing kernel then applies a Metropolis-Hastings correction
with the declared chances instead of assuming symmetry.

Accepted declaration styles
----------------------------

``opportunities(source, width, temperature)``
    (also named ``offers`` or ``declared_opportunities``) returns a mapping
    from destination state to a nonnegative opportunity weight, or an iterable
    of ``(destination, weight)`` pairs.  The callable may also accept
    ``(source, temperature)`` or ``(source)``.  Only the declared destinations
    are ever proposed, so a one-way direction stays one-way.

``draw(source, width, random)`` together with
``probability(source, destination, width, temperature)``
    (also named ``q``) proposes through ``draw`` and corrects with ``q``.

``destinations(source, width, temperature)`` together with ``probability``
    declares the offered destinations explicitly.

A proposal that exposes neither declaration is treated as symmetric.  This
keeps the behaviour of earlier releases for draw-only custom proposals and for
the default :class:`Proposal`.
"""
from dataclasses import dataclass
from inspect import Parameter, signature
from math import fsum, isfinite, log
from .bits import check_state

_OPPORTUNITY_NAMES = ('opportunities', 'offers', 'declared_opportunities')
_PROBABILITY_NAMES = ('probability', 'q', 'proposal_probability')
_DESTINATION_NAMES = ('destinations', 'neighbors', 'targets')

# A pairwise declaration without explicit destinations is enumerated over the
# whole finite support only for small models.
_ENUMERATION_WIDTH = 12


def _positional(callback):
    try:
        return tuple(p for p in signature(callback).parameters.values()
                     if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD))
    except (TypeError, ValueError):
        return ()


def _invoke(callback, source, width, temperature):
    """Call a per-state declaration with the richest signature it accepts."""
    positional = _positional(callback)
    if len(positional) >= 3:
        return callback(source, width, temperature)
    if len(positional) == 2:
        return callback(source, temperature)
    if len(positional) == 1:
        return callback(source)
    return callback()


def _invoke_pair(callback, source, destination, width, temperature):
    """Call a per-move declaration with the richest signature it accepts."""
    positional = _positional(callback)
    if len(positional) >= 4:
        return callback(source, destination, width, temperature)
    if len(positional) == 3:
        return callback(source, destination, width)
    return callback(source, destination)


def _normalize(raw, width):
    """Turn a declaration result into sorted ``(destination, weight)`` pairs."""
    if raw is None:
        return ()
    if type(raw) is int:
        raw = (raw,)
    if hasattr(raw, 'items'):
        entries = raw.items()
    else:
        entries = ((entry, 1.0) if type(entry) is int else entry for entry in raw)
    offers = {}
    for entry in entries:
        try:
            destination, weight = entry
        except (TypeError, ValueError) as error:
            raise ValueError('declared opportunity must be a destination and a weight') from error
        if type(destination) is not int:
            raise ValueError('declared destination must be an integer state')
        check_state(destination, width)
        if type(weight) not in (int, float):
            raise ValueError('declared opportunity must be a finite number')
        weight = float(weight)
        if not isfinite(weight) or weight < 0:
            raise ValueError('declared opportunity must be finite and nonnegative')
        if weight > 0:
            offers[destination] = offers.get(destination, 0.0) + weight
    return tuple(sorted(offers.items()))


def _named(proposal, names):
    for name in names:
        attribute = getattr(proposal, name, None)
        if callable(attribute):
            return attribute
    return None


def _overridden(proposal, name):
    """Whether a :class:`Proposal` subclass replaced one of its methods."""
    if not isinstance(proposal, Proposal):
        return False
    base = getattr(Proposal, name, None)
    current = getattr(type(proposal), name, None)
    return current is not None and current is not base


def _custom_probability(proposal):
    """A ``Proposal`` subclass's own chance method, ignoring inherited ones."""
    for name in _PROBABILITY_NAMES:
        if _overridden(proposal, name):
            return getattr(type(proposal), name).__get__(proposal)
    return None


def _opportunity_provider(proposal):
    """A callable returning declared opportunities, or ``None``."""
    if proposal is None:
        return None
    if isinstance(proposal, Directions):
        return proposal.opportunities
    if isinstance(proposal, Proposal):
        return proposal.opportunities
    provider = _named(proposal, _OPPORTUNITY_NAMES)
    if provider is not None:
        return provider
    if callable(proposal) and not callable(getattr(proposal, 'draw', None)):
        return proposal
    return None


def _probability_provider(proposal):
    if isinstance(proposal, (Proposal, Directions)):
        return None
    candidate = _named(proposal, _PROBABILITY_NAMES)
    if candidate is None:
        return None
    # A plain callable object is treated as an opportunity declaration instead.
    if candidate is proposal:
        return None
    return candidate


def _destination_provider(proposal):
    if isinstance(proposal, (Proposal, Directions)):
        return None
    return _named(proposal, _DESTINATION_NAMES)


def declared(proposal):
    """Whether ``proposal`` declares directional chances for the MH correction."""
    if isinstance(proposal, Directions):
        return True
    if isinstance(proposal, Proposal):
        if proposal.opportunities is not None:
            return True
        return any(_overridden(proposal, name) for name in _PROBABILITY_NAMES)
    return _opportunity_provider(proposal) is not None or _probability_provider(proposal) is not None


def offers(proposal, source, width, temperature=0.0, memo=None):
    """Declared ``(destination, weight)`` opportunities from ``source``."""
    check_state(source, width)
    key = (source, temperature)
    if memo is not None and key in memo:
        return memo[key]
    provider = _opportunity_provider(proposal)
    if provider is not None:
        raw = _invoke(provider, source, width, temperature)
        result = _normalize(raw, width)
    else:
        destinations = _destination_provider(proposal)
        probability = _probability_provider(proposal)
        if destinations is not None and probability is not None:
            result = _normalize(
                ((destination, _invoke_pair(probability, source, destination, width, temperature))
                 for destination in _invoke(destinations, source, width, temperature)), width)
        elif probability is not None and width <= _ENUMERATION_WIDTH:
            result = _normalize(
                ((destination, _invoke_pair(probability, source, destination, width, temperature))
                 for destination in range(1 << width) if destination != source), width)
        else:
            result = ()
    if memo is not None:
        memo[key] = result
    return result


def destinations(proposal, source, width, temperature=0.0, memo=None):
    """Every destination ``proposal`` can offer from ``source``."""
    check_state(source, width)
    if proposal is None:
        return Proposal().destinations(source, width, temperature)
    if isinstance(proposal, (Proposal, Directions)):
        return proposal.destinations(source, width, temperature)
    if _opportunity_provider(proposal) is not None:
        return tuple(destination for destination, _ in offers(proposal, source, width, temperature, memo))
    provider = _destination_provider(proposal)
    if provider is not None:
        return tuple(_invoke(provider, source, width, temperature))
    if _probability_provider(proposal) is not None:
        return tuple(destination for destination, _ in offers(proposal, source, width, temperature, memo))
    # A draw-only proposal is treated as the default symmetric neighborhood.
    return Proposal().destinations(source, width, temperature)


def _weighted_chance(proposal, source, destination, width, temperature, memo):
    entries = offers(proposal, source, width, temperature, memo)
    total = fsum(weight for _, weight in entries)
    if total <= 0:
        return 0.0
    return sum(weight for candidate, weight in entries if candidate == destination) / total


def opportunity(proposal, source, destination, width, temperature=0.0, memo=None):
    """Declared or inferred chance of proposing ``destination`` from ``source``.

    Unlike :func:`chance`, this reports the actual proposal probability even
    for the legacy symmetric proposals, which is what flow receipts need.
    """
    check_state(source, width)
    check_state(destination, width)
    if source == destination:
        return 0.0
    if proposal is None:
        return Proposal().probability(source, destination, width, temperature)
    if isinstance(proposal, Proposal):
        if proposal.opportunities is not None:
            return _weighted_chance(proposal, source, destination, width, temperature, memo)
        custom = _custom_probability(proposal)
        if custom is not None:
            return float(_invoke_pair(custom, source, destination, width, temperature))
        return proposal.probability(source, destination, width, temperature)
    if isinstance(proposal, Directions):
        return _weighted_chance(proposal, source, destination, width, temperature, memo)
    if _opportunity_provider(proposal) is not None:
        return _weighted_chance(proposal, source, destination, width, temperature, memo)
    provider = _probability_provider(proposal)
    if provider is not None:
        return float(_invoke_pair(provider, source, destination, width, temperature))
    destinations = getattr(proposal, 'destinations', None)
    if callable(destinations):
        if destination in tuple(_invoke(destinations, source, width, temperature)):
            return 1.0
        return 0.0
    return 1.0


def chance(proposal, source, destination, width, temperature=0.0, memo=None):
    """Proposal chance used by the MH correction.

    A proposal that declares nothing is treated as symmetric, so ``q`` cancels
    and the plain Metropolis rule applies unchanged.
    """
    if not declared(proposal):
        return 1.0
    return opportunity(proposal, source, destination, width, temperature, memo)


def log_chance(proposal, source, destination, width, temperature=0.0, memo=None):
    """Log proposal chance, or ``-inf`` when the direction is not offered."""
    if source == destination:
        return 0.0
    value = chance(proposal, source, destination, width, temperature, memo)
    return log(value) if value > 0 else float('-inf')


def sample(proposal, source, width, temperature, random, memo=None):
    """Draw the next destination, or ``None`` when nothing is offered."""
    if isinstance(proposal, Directions):
        entries = offers(proposal, source, width, temperature, memo)
    elif isinstance(proposal, Proposal):
        entries = offers(proposal, source, width, temperature, memo) if proposal.opportunities else ()
        if not entries and proposal.opportunities is None:
            return proposal.draw(source, width, random)
    else:
        provider = _opportunity_provider(proposal)
        if provider is not None:
            entries = _normalize(_invoke(provider, source, width, temperature), width)
        else:
            destinations = _destination_provider(proposal)
            if destinations is not None and _probability_provider(proposal) is not None:
                entries = offers(proposal, source, width, temperature, memo)
            else:
                draw = getattr(proposal, 'draw', None)
                if callable(draw):
                    return draw(source, width, random)
                return None
    total = fsum(weight for _, weight in entries)
    if total <= 0:
        return None
    position = random.random() * total
    cumulative = 0.0
    for destination, weight in entries:
        cumulative += weight
        if position < cumulative:
            return destination
    return entries[-1][0]


def describe(proposal):
    """A serializable description of a proposal and its declared directions."""
    if proposal is None:
        return {'kind': 'symmetric-neighborhood', 'pair_probability': 0.0}
    if isinstance(proposal, (Proposal, Directions)):
        return proposal.describe()
    provider = (_opportunity_provider(proposal) or _probability_provider(proposal)
                or getattr(proposal, 'draw', None))
    name = getattr(provider, '__qualname__', None) or type(proposal).__name__
    module = getattr(provider, '__module__', None)
    return {'kind': 'declared-directions' if declared(proposal) else 'legacy-symmetric',
            'proposal': f'{module}:{name}' if module else name}


def described(proposal):
    """Alias for :func:`describe`."""
    return describe(proposal)


@dataclass(frozen=True)
class Proposal:
    """Symmetric single-bit flips with an optional two-bit component.

    ``draw`` is unchanged from earlier releases so that a symmetric
    configuration reproduces the same random stream under the same seed.  When
    ``opportunities`` is supplied the declarations replace ``pair_probability``
    and are evaluated at the current state and temperature.
    """

    pair_probability: float = 0.0
    opportunities: object = None

    def __post_init__(self):
        if not 0 <= self.pair_probability < 1:
            raise ValueError('single-bit moves must remain possible')
        if self.opportunities is not None:
            if self.pair_probability:
                raise ValueError('declare opportunities or a pair probability, not both')
            if not callable(self.opportunities):
                raise ValueError('declared opportunities must be callable')

    def draw(self, state, width, random):
        first = random.randrange(width)
        mask = 1 << first
        if width > 1 and self.pair_probability and random.random() < self.pair_probability:
            second = random.randrange(width - 1)
            mask |= 1 << (second + (second >= first))
        return state ^ mask

    def offers(self, state, width, temperature=0.0):
        if self.opportunities is None:
            return ()
        return _normalize(_invoke(self.opportunities, state, width, temperature), width)

    def destinations(self, state, width, temperature=0.0):
        """Every state this proposal can offer from ``state``."""
        check_state(state, width)
        if self.opportunities is not None:
            return tuple(destination for destination, _ in self.offers(state, width, temperature))
        found = {state ^ (1 << bit) for bit in range(width)}
        if width > 1 and self.pair_probability:
            for first in range(width):
                for second in range(first + 1, width):
                    found.add(state ^ (1 << first) ^ (1 << second))
        found.discard(state)
        return tuple(sorted(found))

    def probability(self, source, destination, width, temperature=0.0):
        """Chance of proposing ``destination`` when at ``source``."""
        check_state(source, width)
        check_state(destination, width)
        if source == destination:
            return 0.0
        if self.opportunities is not None:
            return _weighted_chance(self, source, destination, width, temperature, None)
        mask = source ^ destination
        bits = mask.bit_count()
        single = 1.0 / width
        if bits == 1:
            if width > 1 and self.pair_probability:
                return single * (1.0 - self.pair_probability)
            return single
        if bits == 2 and width > 1 and self.pair_probability:
            # Either bit may be drawn first, so both routes are counted.
            return 2.0 * single * self.pair_probability / (width - 1)
        return 0.0

    def describe(self):
        if self.opportunities is not None:
            provider = self.opportunities
            name = getattr(provider, '__qualname__', None) or type(provider).__name__
            module = getattr(provider, '__module__', None)
            return {'kind': 'declared-directions',
                    'opportunities': f'{module}:{name}' if module else name}
        return {'kind': 'symmetric-neighborhood', 'pair_probability': self.pair_probability}


@dataclass(frozen=True)
class Directions:
    """Caller-declared, possibly asymmetric, proposal opportunities.

    ``opportunities(source, width, temperature)`` (or ``(source, temperature)``)
    returns a mapping from destination state to a nonnegative opportunity
    weight.  The weights are normalized over the declared destinations, so only
    those destinations are ever attempted.  An empty mapping makes the source a
    sink: the attempt leaves the particle in place.
    """

    opportunities: object

    def __post_init__(self):
        if not callable(self.opportunities):
            raise ValueError('opportunities must be callable at a state and temperature')

    def offers(self, source, width, temperature=0.0):
        check_state(source, width)
        return _normalize(_invoke(self.opportunities, source, width, temperature), width)

    def destinations(self, source, width, temperature=0.0):
        return tuple(destination for destination, _ in self.offers(source, width, temperature))

    def probability(self, source, destination, width, temperature=0.0):
        check_state(source, width)
        check_state(destination, width)
        if source == destination:
            return 0.0
        return _weighted_chance(self, source, destination, width, temperature, None)

    def draw(self, source, width, temperature, random):
        return sample(self, source, width, temperature, random)

    def describe(self):
        provider = self.opportunities
        name = getattr(provider, '__qualname__', None) or type(provider).__name__
        module = getattr(provider, '__module__', None)
        return {'kind': 'declared-directions', 'opportunities': f'{module}:{name}' if module else name}


def declare(opportunities):
    """Shorthand for building a :class:`Directions` proposal."""
    return Directions(opportunities)


DirectionalProposal = Directions
DeclaredProposal = Directions
