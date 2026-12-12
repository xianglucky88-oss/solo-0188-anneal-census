"""Per-temperature batch receipts, stage ledger and evidence accounting.

Each completed temperature publishes a :class:`Delivery` holding the weighted
posterior batch, the cumulative log evidence measured against the *original*
prior, and -- listed on its own -- the prior mass that the initial legal domain
carried under that prior.  The chain itself starts from the prior conditioned on
the legal domain, so its internal evidence is the delivery evidence minus the
domain term; :attr:`Result.log_evidence_conditional` exposes that separately.
"""
from dataclasses import dataclass, field
from math import fsum

UNRESTRICTED = 'unrestricted'


@dataclass(frozen=True)
class Stage:
    lower: float
    upper: float
    log_increment: float
    conditional_fraction: float
    effective_after_weighting: float
    resampled: bool
    proposed: int
    accepted: int
    distinct_ancestors: int


@dataclass(frozen=True)
class Delivery:
    """The weighted batch published when one temperature completes.

    ``log_evidence`` is cumulative and uses the original prior as its base.
    ``log_domain_mass`` lists the initial legal-domain term on its own, so the
    chain evidence relative to the domain-conditioned starting reference is
    their difference (:attr:`log_evidence_conditional`).  ``population`` is
    excluded from equality so a checkpoint restored from stages compares equal
    to the continuous run that produced them.
    """

    temperature: float
    population: object = field(compare=False)
    log_increment: float = 0.0
    log_evidence: float = 0.0
    log_domain_mass: float = 0.0
    domain_status: str = UNRESTRICTED
    resampled: bool = False

    @property
    def log_evidence_conditional(self):
        """Chain evidence relative to the domain-conditioned starting prior."""
        return self.log_evidence - self.log_domain_mass


@dataclass(frozen=True)
class DomainReceipt:
    """The initial legal-domain prior mass, kept separate from the evidence."""

    status: str = UNRESTRICTED
    states: int = 0
    log_mass: float = 0.0


@dataclass(frozen=True)
class Result:
    temperature: float
    population: object
    stages: tuple
    reason: str
    domain: DomainReceipt = field(default_factory=DomainReceipt)
    deliveries: tuple = ()

    @property
    def log_evidence(self):
        """Log evidence with the original prior as its base."""
        return self.log_evidence_conditional + self.log_domain_mass

    @property
    def log_evidence_conditional(self):
        """Chain evidence relative to the domain-conditioned starting prior."""
        return fsum(record.log_increment for record in self.stages)

    @property
    def log_domain_mass(self):
        """Prior mass of the initial legal domain, listed on its own."""
        return self.domain.log_mass

    @property
    def log_evidence_original(self):
        """Alias for :attr:`log_evidence`, measured against the original prior."""
        return self.log_evidence

    @property
    def domain_status(self):
        return self.domain.status

    @property
    def complete(self):
        return self.reason == 'target'
