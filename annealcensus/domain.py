"""Caller-defined legal state domains over the enumerable finite support.

A domain is the set of states that survive an external rule such as an
equality constraint.  It is enumerated once, so membership tests, relative
prior mass, quantile initialization and uniform draws are exact up to the
supported width of sixteen Bernoulli variables.
"""
from bisect import bisect_left
from dataclasses import dataclass
from math import exp, isfinite, log

from .logs import logsumexp

MAX_WIDTH = 16
TINY_MASS = 1e-12


class EmptyDomainError(ValueError):
    """The legal-state rule excluded every state of the finite support."""


def check_nonempty(domain):
    """Raise the dedicated empty-domain error before any device work starts."""
    if domain is not None and domain.empty:
        raise EmptyDomainError('the legal-state rule excluded every state')
    return domain


class DomainSampler:
    """Exact inverse-CDF sampler for the original prior restricted to a domain.

    Building the sampler costs one pass over the legal states.  Each call to
    :meth:`state_at_quantile` then uses exactly one caller-supplied quantile,
    so initializing ``n`` particles costs exactly ``n`` initialization draws
    even when the legal domain carries a vanishingly small prior mass.
    """

    def __init__(self, domain, prior):
        if prior.width != domain.width:
            raise ValueError('prior and legal domain have different dimensions')
        if domain.empty:
            raise EmptyDomainError('cannot sample an empty legal domain')
        self.domain = domain
        self.prior = prior
        logs = tuple(prior.log_mass(state) for state in domain.states)
        total = logsumexp(logs)
        self.log_mass = total
        masses = [exp(value - total) for value in logs]
        self.masses = tuple(masses)
        cumulative = []
        running = 0.0
        for mass in self.masses:
            running += mass
            cumulative.append(running)
        self.cumulative = tuple(cumulative)

    def state_at_quantile(self, quantile):
        """Map a quantile in ``[0, 1)`` to a legal state with prior-exact weights."""
        if type(quantile) not in (int, float) or not 0 <= quantile < 1:
            raise ValueError('initialization quantile must be in [0, 1)')
        index = bisect_left(self.cumulative, quantile)
        if index == len(self.cumulative):
            index -= 1
        return self.domain.states[index]


@dataclass(frozen=True)
class Domain:
    """A sorted, duplicate-free set of legal states for one binary width."""

    width: int
    states: tuple

    def __post_init__(self):
        if type(self.width) is not int or not 1 <= self.width <= MAX_WIDTH:
            raise ValueError('legal domains support one to sixteen Bernoulli variables')
        states = tuple(self.states)
        if any(type(state) is not int or not 0 <= state < 1 << self.width for state in states):
            raise ValueError('legal state is outside the finite support')
        if any(left >= right for left, right in zip(states, states[1:])):
            raise ValueError('legal states must be strictly increasing')
        object.__setattr__(self, 'states', states)

    @classmethod
    def build(cls, width, rule):
        """Enumerate the finite support and keep the states accepted by ``rule``."""
        if not callable(rule):
            raise ValueError('a callable legal-state rule is required')
        if type(width) is not int or not 1 <= width <= MAX_WIDTH:
            raise ValueError('legal domains support one to sixteen Bernoulli variables')
        return cls(width, tuple(state for state in range(1 << width) if rule(state)))

    @classmethod
    def full(cls, width):
        """The unrestricted domain used when the caller gives no rule."""
        return cls(width, tuple(range(1 << width)))

    def __len__(self):
        return len(self.states)

    @property
    def empty(self):
        return not self.states

    @property
    def complete(self):
        """True when the domain is the entire finite support."""
        return len(self.states) == 1 << self.width

    def contains(self, state):
        index = bisect_left(self.states, state)
        return index < len(self.states) and self.states[index] == state

    def index(self, state):
        """Position of ``state`` in the sorted domain, or ``None`` if illegal."""
        index = bisect_left(self.states, state)
        return index if index < len(self.states) and self.states[index] == state else None

    def draw(self, random):
        """Draw one legal state uniformly; the proposal is symmetric on the domain."""
        if self.empty:
            raise EmptyDomainError('cannot draw from an empty legal domain')
        return self.states[random.randrange(len(self.states))]

    def log_mass(self, prior):
        """Log of the unnormalized original-prior mass that lies in the domain."""
        if prior.width != self.width:
            raise ValueError('prior and legal domain have different dimensions')
        if self.empty:
            return float('-inf')
        return logsumexp(prior.log_mass(state) for state in self.states)

    def status(self, prior, tiny_mass=TINY_MASS):
        """Classify the domain as empty, of tiny prior mass, or ordinary."""
        if type(tiny_mass) not in (int, float) or not isfinite(tiny_mass) or not 0 < tiny_mass <= 1:
            raise ValueError('tiny_mass must be finite and in (0, 1]')
        if self.empty:
            return 'empty'
        if self.complete:
            return 'unrestricted'
        if self.log_mass(prior) <= log(tiny_mass):
            return 'tiny'
        return 'restricted'

    def report(self, prior, tiny_mass=TINY_MASS):
        """Separate an empty domain from a legal domain of negligible prior mass."""
        if type(tiny_mass) not in (int, float) or not isfinite(tiny_mass) or not 0 < tiny_mass <= 1:
            raise ValueError('tiny_mass must be finite and in (0, 1]')
        if self.empty:
            return {'states': 0, 'log_mass': float('-inf'), 'mass': 0.0, 'status': 'empty'}
        log_mass = self.log_mass(prior)
        status = self.status(prior, tiny_mass)
        return {'states': len(self.states), 'log_mass': log_mass, 'mass': exp(log_mass), 'status': status}

    def partition(self, count):
        """Split the legal states into ``count`` disjoint, nonempty domains."""
        if type(count) is not int or count < 1:
            raise ValueError('at least one station domain is required')
        if count > len(self.states):
            raise ValueError('more stations than legal states')
        size = len(self.states)
        bounds = [(index * size) // count for index in range(count + 1)]
        return tuple(Domain(self.width, self.states[left:right])
                     for left, right in zip(bounds[:-1], bounds[1:], strict=True))

    def pieces(self, pair=False):
        """Connected components of the domain under the proposal's local moves.

        Single-bit flips always join states; two-bit flips join them when
        ``pair`` is true.  Components are returned as domains in ascending
        state order, which is exactly what stationing needs: a local move can
        never leave the component it started in.
        """
        remaining = set(self.states)
        components = []
        shifts = [1 << bit for bit in range(self.width)]
        masks = list(shifts)
        if pair:
            masks.extend(left | right for i, left in enumerate(shifts) for right in shifts[i + 1:])
        while remaining:
            start = min(remaining)
            remaining.remove(start)
            members = [start]
            stack = [start]
            while stack:
                state = stack.pop()
                for mask in masks:
                    neighbor = state ^ mask
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        members.append(neighbor)
                        stack.append(neighbor)
            components.append(Domain(self.width, tuple(sorted(members))))
        return tuple(components)

    def components(self, pair=False):
        """Number of components reachable by the proposal's local moves.

        A single component means the local kernel is irreducible on the legal
        domain.  An empty domain has no components.
        """
        return len(self.pieces(pair))


def resolve(width, domain=None, legal=None):
    """Build the run domain from a caller predicate or an explicit state set."""
    if domain is not None and legal is not None:
        raise ValueError('pass either a legal-state rule or a domain, not both')
    if legal is not None:
        return Domain.build(width, legal)
    if domain is None:
        return None
    if isinstance(domain, Domain):
        resolved = domain
    else:
        try:
            resolved = Domain(width, tuple(sorted(set(domain))))
        except TypeError as error:
            raise ValueError('domain must be a Domain or an iterable of states') from error
    if resolved.width != width:
        raise ValueError('legal domain and target have different dimensions')
    return resolved
