"""Reproducible offline particle workflows with exact finite-state references."""
from fractions import Fraction
from math import exp, fsum, isclose
import sys
from . import (Config, Potential, Prior, Target, anneal, AnnealSession, decode_checkpoint,
               encode_checkpoint)
from .benchmark import compare
from .budget import Budget
from .comparison import Ledger, verify_evaluation
from .detailed_balance import verify_flow
from .exact import exact
from .genealogy import lineage
from .handoff import decode_reports, encode_reports
from .mode_mass import mass
from .paired import Batch, Scenario, Side, execute_batch
from .partition import split
from .proposal import Proposal
from .replicas import repeat
from .sensitivity import moments
from .statistics import accounting
from .support_audit import audit
from .verify import verify
from .schedule import Schedule


def target():
    return Target(Prior((.35, .5, .55, .6)), Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def run(name):
    model = target()
    if name == 'anneal':
        config = Config(particles=1000, proposal=Proposal(.2))
        result = anneal(model, config, seed=17)
        errors = compare(model, result)
        assert result.complete and verify(result, config) and abs(errors['log_evidence_error']) < .25
        assert errors['max_bit_error'] < .10
        print(errors, accounting(result))
    elif name == 'constant':
        model = Target(model.prior, Potential((0,0,0,0), offset=47))
        result = anneal(model)
        assert result.complete and len(result.stages) == 1 and isclose(result.log_evidence, 47)
        print(result.stages)
    elif name == 'budgets':
        config = Config(budget=Budget(stages=8, proposals=0))
        result = anneal(model, config)
        assert result.reason == 'proposal_limit' and not result.stages and verify(result, config)
        config = Config(budget=Budget(stages=1))
        result = anneal(model, config)
        assert result.reason == 'stage_limit' and 0 < result.temperature < 1 and verify(result, config)
        print(result.reason, compare(model, result))
    elif name == 'lineages':
        config = Config(resample_below=.99, resampling='stratified')
        result = anneal(model, config, seed=2)
        stats = lineage(result.population)
        assert result.complete and stats['ancestors'] < config.particles and verify(result, config)
        print(stats, mass(result.population, lambda state: state & 2), audit(model, result.population, 1))
    elif name == 'replicas':
        result = repeat(model, Config(particles=300), 5, seed=14)
        expected, _ = exact(model)
        assert abs(result.combined[0]-expected) < .3 and result.combined[1] > 0
        print(result.combined)
    elif name == 'balance':
        actual, posterior = exact(model)
        pieces = split(model, 2)
        assert isclose(exp(pieces[1]-actual), posterior['bits'][2])
        assert verify_flow(model, 0, 2, .7)
        assert moments(model, 1)[1] >= 0
        print(pieces, moments(model, 1))
    elif name == 'checkpoint':
        model = Target(Prior((.2, .6)), Potential((9, -12)))
        controls = Config(particles=40, schedule=Schedule(.98))
        session = AnnealSession(model, controls, seed=13)
        assert session.advance(1).reason == 'paused'
        resumed = decode_checkpoint(model, controls, encode_checkpoint(session))
        assert resumed.advance() == anneal(model, controls, seed=13)
        print(resumed.result.reason, len(resumed.result.stages))
    elif name == 'paired':
        before_model = Target(Prior((.3, .55, .6)), Potential((1.1, -.7, 1.9), ((0, 1, .8),)))
        after_model = Target(Prior((.3, .55, .6)), Potential((1.6, -1.0, 2.3), ((0, 2, 1.2),)))
        controls = (.4, 1.0)
        config = Config(particles=400)
        batch = Batch(
            before=Side((Scenario('b1', before_model, Fraction(1, 4), config, 11),
                         Scenario('b2', before_model, Fraction(3, 4), config, 22)), controls),
            after=Side((Scenario('a1', after_model, Fraction(2, 5), config, 33),
                        Scenario('a2', after_model, Fraction(3, 5), config, 44)), controls))
        ledger = Ledger(batch)
        submission = execute_batch(batch, ledger)
        first = ledger.submit(submission)
        assert ledger.complete and first['new_proposals'] > 0 and not first['duplicates']
        again = ledger.submit(submission)
        assert again['new_proposals'] == 0 and not again['recorded']
        assert execute_batch(batch, ledger) == ()
        watched = frozenset({5, 6, 7})
        evaluation = ledger.evaluate(1.0, states=watched)
        assert evaluation.status == 'paired'
        assert verify_evaluation(batch, evaluation, watched, reports=ledger.reports)
        assert 0 <= evaluation.min_variance <= evaluation.independent_variance + 1e-9
        halfway = ledger.evaluate(.4, states=watched)
        assert halfway.status == 'paired'
        assert verify_evaluation(batch, halfway, watched, reports=ledger.reports)
        models = {'b1': before_model, 'b2': before_model, 'a1': after_model, 'a2': after_model}
        for entry in (*evaluation.entries_before, *evaluation.entries_after):
            reference, _ = exact(models[entry.scenario], 1.0)
            assert abs(entry.log_evidence - reference) < .5
            precise = fsum(exp(models[entry.scenario].log_density(state, 1.0) - reference)
                           for state in watched)
            assert abs(entry.posterior - precise) < .2
        assert ledger.record('after', 'a1', 1.0).log_evidence == evaluation.entries_after[0].log_evidence
        assert ledger.record('before', 'b2', .4) is not None
        # Cooperative suspension, cross-process handoff and deterministic continuation.
        partial = Ledger(batch)
        piece = execute_batch(batch, partial, max_stages=1)
        assert piece and all(report.reason == 'paused' for report in piece)
        spent = partial.submit(piece)['new_proposals']
        payload = encode_reports(batch, piece)
        assert decode_reports(batch, payload) == piece
        remote = Ledger(batch)
        remote.submit(decode_reports(batch, payload))
        forwarded = execute_batch(batch, remote)
        ack = remote.submit(forwarded)
        assert remote.complete and ack['new_proposals'] + spent == first['new_proposals']
        assert remote.evaluate(1.0, states=watched) == evaluation
        assert remote.accounting()['proposals'] == ledger.accounting()['proposals']
        assert execute_batch(batch, remote) == ()
        try:
            decode_reports(Batch(batch.after, batch.before), payload)
            assert False
        except ValueError:
            pass
        # A side that cannot run leaves its temperatures pending with one-sided results kept.
        stalled = Batch(
            before=Side((Scenario('s1', before_model, Fraction(1),
                                  Config(budget=Budget(stages=0)), 55),), controls),
            after=batch.after)
        cold = Ledger(stalled)
        cold.submit(execute_batch(stalled, cold))
        assert cold.complete
        outcome = cold.evaluate(1.0, states=watched)
        assert outcome.status == 'pending' and outcome.coupling is None
        assert outcome.proportion_before == 0 and outcome.proportion_after == 1
        assert outcome.entries_after and not outcome.entries_before
        assert outcome.unconfirmed == (('before', 's1', 'stage_limit'),)
        assert verify_evaluation(stalled, outcome, watched, reports=cold.reports)
        print(evaluation.mean_difference, evaluation.min_variance, evaluation.independent_variance)
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
