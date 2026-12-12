"""Census checkpoints carrying every bit and the full reporting history.

Unlike the compact external handoff records, these successor checkpoints keep
the complete state of every particle (held plus mobile bits), its weight and
ancestry, every completed leg's evidence receipt and the per-temperature
reports.  The payload is versioned, fingerprinted against the declared model
and role split, and checksummed against accidental corruption.
"""
from dataclasses import asdict
from hashlib import sha256
from hmac import compare_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .census import CensusConfig, CensusResult, LegRecord, TemperatureReport
from .population import Population
from .tolerance import model_fingerprint, roles_fingerprint

VERSION = 1


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('ascii')


def _encode_pairs(pairs):
    """JSON has no tuple keys; encode pair ``(i, j)`` as the string ``"i,j"``."""
    return {f'{left},{right}': value for (left, right), value in sorted(pairs.items())}


def _decode_pairs(pairs):
    return {tuple(map(int, key.split(','))): value for key, value in pairs.items()}


def _digest(body):
    return sha256(_canonical(body)).hexdigest()


def encode_census_checkpoint(target, config, result, identities, seed):
    if not isinstance(config, CensusConfig) or not isinstance(result, CensusResult):
        raise ValueError('checkpoint requires a census configuration and result')
    if len(identities) != config.particles:
        raise ValueError('identities must align with the particle count')
    body = {
        'version': VERSION,
        'model': model_fingerprint(target),
        'roles': roles_fingerprint(config.roles),
        'seed': seed,
        'config': _config_payload(config),
        'temperature': result.temperature,
        'reason': result.reason,
        'population': asdict(result.population),
        'identities': list(identities),
        'legs': [asdict(leg) for leg in result.legs],
        'reports': [_report_payload(report) for report in result.reports],
    }
    return _canonical({'body': body, 'checksum': _digest(body)})


def decode_census_checkpoint(encoded, target, config):
    try:
        envelope = json.loads(encoded)
        if set(envelope) != {'body', 'checksum'} or not compare_digest(
                envelope['checksum'], _digest(envelope['body'])):
            raise ValueError('checkpoint checksum mismatch')
        body = envelope['body']
        if body['version'] != VERSION:
            raise ValueError('unsupported checkpoint version')
        if body['model'] != model_fingerprint(target) or body['roles'] != roles_fingerprint(config.roles):
            raise ValueError('checkpoint model or role declaration mismatch')
        population = Population(**body['population'])
        identities = tuple(body['identities'])
        legs = tuple(LegRecord(**leg) for leg in body['legs'])
        reports = tuple(_report_from_payload(item) for item in body['reports'])
        result = CensusResult(body['temperature'], population, legs, reports, body['reason'])
    except (TypeError, KeyError, OverflowError, RecursionError) as error:
        raise ValueError('invalid census checkpoint') from error
    return result, body['seed'], identities


def save_census_checkpoint(target, config, result, identities, seed, destination):
    path = Path(destination)
    payload = encode_census_checkpoint(target, config, result, identities, seed)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', delete=False) as output:
            temporary = Path(output.name)
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_census_checkpoint(source, target, config):
    return decode_census_checkpoint(Path(source).read_bytes(), target, config)


def _config_payload(config):
    return {'particles': config.particles, 'sweeps': config.sweeps,
            'resample_below': config.resample_below, 'resampling': config.resampling,
            'max_legs': config.max_legs,
            'proposal_pair_probability': config.proposal.pair_probability,
            'grid_candidates': config.grid.candidates, 'grid_fraction': config.grid.fraction,
            'grid_allow_floor': config.grid.allow_floor,
            'held': config.roles.held, 'width': config.roles.width}


def _report_payload(report):
    batch = dict(report.batch)
    batch['pairs'] = _encode_pairs(report.batch['pairs'])
    particles = []
    for particle in report.particles:
        encoded = dict(particle)
        encoded['pairs'] = _encode_pairs(particle['pairs'])
        particles.append(encoded)
    return {'temperature': report.temperature, 'grid_index': report.grid_index,
            'log_evidence': report.log_evidence, 'batch': batch,
            'particles': tuple(particles)}


def _report_from_payload(payload):
    batch = {
        'bits': tuple(payload['batch']['bits']),
        'count': tuple(payload['batch']['count']),
        'pairs': _decode_pairs(payload['batch']['pairs']),
    }
    particles = []
    for particle in payload['particles']:
        decoded = {
            'temperature': particle['temperature'],
            'mobile': particle['mobile'],
            'held_joint': tuple(particle['held_joint']),
            'bits': tuple(particle['bits']),
            'pairs': _decode_pairs(particle['pairs']),
            'count': tuple(particle['count']),
        }
        particles.append(decoded)
    return TemperatureReport(payload['temperature'], payload['grid_index'],
                             payload['log_evidence'], batch,
                             tuple(particles))
