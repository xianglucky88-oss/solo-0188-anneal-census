"""Perform one atomic power update, optional resampling and kernel sweep.

A stage can be suspended after any proposal via :class:`PendingStage`, which
replays the reweight/resample work only when the stage is first opened and
then drives a resumable :class:`~annealcensus.kernel.MutationCursor`.
"""
from .ess import conditional_fraction, effective
from .kernel import MutationCursor
from .ledger import Stage
from .population import Population
from .resample import resample
from .weights import reweight


class PendingStage:
    """A partially executed stage, resumable across processes.

    The weighting, evidence increment and optional resampling are fixed when
    the stage opens; only the kernel proposals remain. Suspending after any
    number of proposals therefore never changes the eventual stage receipt.
    """

    def __init__(self, target, population, lower, upper, scores, config, random):
        self.target = target
        self.config = config
        self.lower = lower
        self.upper = upper
        fraction = conditional_fraction(population.log_weights, scores, upper - lower)
        weights, increment = reweight(population.log_weights, scores, upper - lower)
        corrected = Population(population.states, population.ancestors, weights)
        ess = effective(weights)
        resampled = ess < config.resample_below * len(weights)
        if resampled:
            corrected, _ = resample(corrected, random, config.resampling)
        self.fraction = fraction
        self.increment = increment
        self.ess = ess
        self.resampled = resampled
        self.start_population = corrected
        self.cursor = MutationCursor(target, corrected, upper, config.proposal, config.sweeps, random)

    @classmethod
    def resume(cls, target, config, lower, upper, fraction, increment, ess, resampled,
               start_population, cursor_payload, random):
        """Rebuild a suspended stage without redoing weighting or proposals."""
        stage = cls.__new__(cls)
        stage.target = target
        stage.config = config
        stage.lower = lower
        stage.upper = upper
        stage.fraction = fraction
        stage.increment = increment
        stage.ess = ess
        stage.resampled = resampled
        stage.start_population = start_population
        states, accepted, position = cursor_payload
        stage.cursor = MutationCursor.resume(
            target, start_population, upper, config.proposal, config.sweeps,
            random, states, accepted, position)
        return stage

    @property
    def planned(self):
        return self.cursor.planned

    @property
    def attempted(self):
        return self.cursor.position

    @property
    def accepted(self):
        return self.cursor.accepted

    @property
    def complete(self):
        return self.cursor.complete

    def drive(self, allowance=None):
        """Spend at most ``allowance`` proposals; return whether the stage ended."""
        return self.cursor.drive(allowance)

    def commit(self):
        moved, accepted = self.cursor.finish()
        record = Stage(self.lower, self.upper, self.increment, self.fraction, self.ess,
                       self.resampled, self.planned, accepted,
                       len(set(moved.ancestors)))
        return moved, record

    def snapshot(self):
        """Everything needed to continue the stage in another process."""
        states, accepted, position, _ = self.cursor.snapshot()
        return {'lower': self.lower, 'upper': self.upper,
                'log_increment': self.increment, 'conditional_fraction': self.fraction,
                'effective_after_weighting': self.ess, 'resampled': self.resampled,
                'start_population': self.start_population,
                'cursor': (states, accepted, position)}


def advance(target, population, lower, upper, scores, config, random):
    stage = PendingStage(target, population, lower, upper, scores, config, random)
    stage.drive(None)
    return stage.commit()
