"""Versioned, checksummed checkpoints with atomic local publication."""
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from hmac import compare_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .checkpoint_validation import restore_random, validate_result
from .ledger import Stage
from .population import Population
from .proposal import describe as describe_proposal
from .session import AnnealSession


def _json_scalar(value):
    if isinstance(value, Fraction):
        return {'numerator': value.numerator, 'denominator': value.denominator}
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {str(key): _json_scalar(item) for key, item in value.items()}
    if callable(value) or hasattr(value, '__dataclass_fields__'):
        return _proposal_description(value)
    raise TypeError(f'unsupported checkpoint value: {type(value).__name__}')


def _proposal_description(value):
    try:
        return describe_proposal(value)
    except (TypeError, ValueError):
        return {'kind': type(value).__name__}


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'), default=_json_scalar).encode('ascii')


def _digest(body):
    return sha256(_canonical(body)).hexdigest()


def _identity(target, config):
    return _digest((asdict(target), asdict(config)))


def encode_checkpoint(session):
    """Encode the last committed stage, including the exact RNG position."""
    result = session.result
    body = {'version': 1, 'identity': _identity(session._target, session._config),
            'reason': result.reason, 'population': asdict(result.population),
            'records': [asdict(stage) for stage in result.stages], 'rng': session._random.getstate()}
    return _canonical({'body': body, 'checksum': _digest(body)})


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
        if not isinstance(body, dict) or set(body) != {'version', 'identity', 'reason', 'population', 'records', 'rng'}:
            raise ValueError('invalid checkpoint body')
        if type(body['version']) is not int or body['version'] != 1 or body['identity'] != _identity(target, config):
            raise ValueError('checkpoint format, target or configuration mismatch')
        random = restore_random(body['rng'])
        population = Population(**body['population'])
        if not isinstance(body['records'], list) or len(body['records']) > config.budget.stages:
            raise ValueError('checkpoint exceeds the stage budget')
        records = tuple(Stage(**record) for record in body['records'])
        session = AnnealSession.__new__(AnnealSession)
        session._restore(target, config, population, records, body['reason'], random)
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
