"""Drive the annealing schedule without publishing partial stages."""
from .config import Config
from .initial import initialize
from .ledger import Result
from .randomness import stream
from .stage import advance


def anneal(target, config=Config(), *, seed=0):
    random = stream(seed, 'anneal')
    population = initialize(target, config.particles, random)
    temperature, proposed, records = 0.0, 0, []
    while temperature < 1:
        if len(records) == config.budget.stages:
            return Result(temperature, population, tuple(records), 'stage_limit')
        if proposed + config.particles * config.sweeps > config.budget.proposals:
            return Result(temperature, population, tuple(records), 'proposal_limit')
        scores = tuple(target.potential.score(state) for state in population.states)
        following = config.schedule.next(temperature, population.log_weights, scores)
        if following <= temperature:
            return Result(temperature, population, tuple(records), 'temperature_resolution')
        population, record = advance(target, population, temperature, following, scores, config, random)
        proposed += record.proposed
        records.append(record)
        temperature = following
    return Result(temperature, population, tuple(records), 'target')
