"""Versioned, checksummed checkpoints with atomic local publication.

Version 1 checkpoints capture whole-stage boundaries. Version 2 additionally
captures a suspended mid-stage and the full relay/usage ledger, so an
unfinished stage can be handed to another process after any proposal while
the published result still refers only to completed temperatures.
"""
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from hmac import compare_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .checkpoint_validation import restore_random, validate_result
from .ledger import Relay, Stage, Usage
from .population import Population
from .session import AnnealSession
from .stage import PendingStage


def _json_scalar(value):
    if isinstance(value, Fraction):
        return {'numerator': value.numerator, 'denominator': value.denominator}
    raise TypeError(f'unsupported checkpoint value: {type(value).__name__}')


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'), default=_json_scalar).encode('ascii')


def _digest(body):
    return sha256(_canonical(body)).hexdigest()


def _identity(target, config):
    return _digest((asdict(target), asdict(config)))


def _encode_pending(session):
    stage = session._pending
    if stage is None:
        return None
    payload = stage.snapshot()
    return {'lower': payload['lower'], 'upper': payload['upper'],
            'log_increment': payload['log_increment'],
            'conditional_fraction': payload['conditional_fraction'],
            'effective_after_weighting': payload['effective_after_weighting'],
            'resampled': payload['resampled'],
            'start_population': asdict(payload['start_population']),
            'cursor_states': payload['cursor'][0],
            'cursor_accepted': payload['cursor'][1],
            'cursor_position': payload['cursor'][2]}


def encode_checkpoint(session):
    """Encode the committed stages, exact RNG position and any pending stage."""
    result = session.result
    body = {'version': 2, 'identity': _identity(session._target, session._config),
            'reason': result.reason, 'population': asdict(result.population),
            'records': [asdict(stage) for stage in result.stages], 'rng': session._random.getstate(),
            'pending': _encode_pending(session),
            'relays': [asdict(relay) for relay in session.relays],
            'usage': [asdict(entry) for entry in session.usage()]}
    return _canonical({'body': body, 'checksum': _digest(body)})


def _decode_pending(target, config, body, random):
    payload = body['pending']
    if payload is None:
        return None
    start_population = Population(**payload['start_population'])
    return PendingStage.resume(
        target, config, payload['lower'], payload['upper'],
        payload['conditional_fraction'], payload['log_increment'],
        payload['effective_after_weighting'], payload['resampled'], start_population,
        (tuple(payload['cursor_states']), payload['cursor_accepted'], payload['cursor_position']),
        random)


def decode_checkpoint(target, config, encoded):
    """Restore a compatible run from its byte representation."""
    try:
        envelope = json.loads(encoded)
        if not isinstance(envelope, dict) or set(envelope) != {'body', 'checksum'}:
            raise ValueError('invalid checkpoint envelope')
        body = envelope['body']
        checksum = envelope['checksum']
        if not isinstance(checksum, str) or not checksum.isascii() or not compare_digest(checksum, _digest(body)):
            raise ValueError('checkpoint checksum mismatch')
        if not isinstance(body, dict):
            raise ValueError('invalid checkpoint body')
        version = body.get('version')
        if version == 1:
            keys = {'version', 'identity', 'reason', 'population', 'records', 'rng'}
        elif version == 2:
            keys = {'version', 'identity', 'reason', 'population', 'records', 'rng',
                    'pending', 'relays', 'usage'}
        else:
            raise ValueError('unsupported checkpoint format version')
        if set(body) != keys:
            raise ValueError('invalid checkpoint body')
        if body['identity'] != _identity(target, config):
            raise ValueError('checkpoint target or configuration mismatch')
        random = restore_random(body['rng'])
        population = Population(**body['population'])
        if not isinstance(body['records'], list) or len(body['records']) > config.budget.stages:
            raise ValueError('checkpoint exceeds the stage budget')
        records = tuple(Stage(**record) for record in body['records'])
        session = AnnealSession.__new__(AnnealSession)
        session._restore(target, config, population, records, body['reason'], random)
        if version == 2:
            session._pending = _decode_pending(target, config, body, random)
            session._relays = [Relay(**entry) for entry in body['relays']]
            session._usage = [Usage(**entry) for entry in body['usage']]
        validate_result(session)
        return session
    except (TypeError, OverflowError, RecursionError) as error:
        raise ValueError('invalid checkpoint contents') from error


def save_checkpoint(session, destination):
    """Replace a checkpoint only once the new file has been fully written."""
    path = Path(destination)
    payload = encode_checkpoint(session)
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


def load_checkpoint(target, config, source):
    return decode_checkpoint(target, config, Path(source).read_bytes())
