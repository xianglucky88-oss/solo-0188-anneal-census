"""External particle handoff records.

A handoff record carries exactly what a successor station needs to continue:
particle weights, stable identities and progress.  Per particle it packs only
the mobile-bit values; the held (report-only) bits never move, so they are
recovered from the local held bank keyed by particle identity.  Full
checkpoints keep every bit, these compact exchange records intentionally do
not.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from hmac import compare_digest
import json

from .role import BitRoles


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('ascii')


def _digest(body):
    return sha256(_canonical(body)).hexdigest()


@dataclass(frozen=True)
class Handoff:
    model_fingerprint: str
    roles_fingerprint: str
    temperature: float
    leg: int
    grid_index: int
    particle_ids: tuple
    mobile_states: tuple
    ancestors: tuple
    log_weights: tuple
    held_bank: dict

    def __post_init__(self):
        n = len(self.particle_ids)
        if not n or n != len(self.mobile_states) or n != len(self.ancestors) or n != len(self.log_weights):
            raise ValueError('handoff particle arrays must be nonempty and aligned')
        if len(set(self.particle_ids)) != n:
            raise ValueError('particle identities must be unique within a handoff')
        for key in self.particle_ids:
            if key not in self.held_bank:
                raise ValueError('held bank is missing a report-only value for a particle')
        object.__setattr__(self, 'particle_ids', tuple(self.particle_ids))
        object.__setattr__(self, 'mobile_states', tuple(int(x) for x in self.mobile_states))
        object.__setattr__(self, 'ancestors', tuple(self.ancestors))
        object.__setattr__(self, 'log_weights', tuple(self.log_weights))
        object.__setattr__(self, 'held_bank', dict(self.held_bank))


def make_handoff(fingerprints, roles, temperature, leg, grid_index, population, particle_ids):
    if not isinstance(roles, BitRoles):
        raise ValueError('roles must be a BitRoles declaration')
    held_bank = {particle_id: roles.held_of(population.states[particle_id])
                 for particle_id in particle_ids}
    return Handoff(
        fingerprints[0], fingerprints[1], float(temperature), int(leg), int(grid_index),
        tuple(int(i) for i in particle_ids),
        tuple(roles.mobile_of(population.states[i]) for i in particle_ids),
        tuple(population.ancestors[i] for i in particle_ids),
        tuple(population.log_weights[i] for i in particle_ids),
        held_bank)


def restore_states(roles, handoff):
    """Rebuild full in-memory states (held plus mobile) from a handoff."""
    if not isinstance(roles, BitRoles):
        raise ValueError('roles must be a BitRoles declaration')
    return tuple(roles.combine(mobile, handoff.held_bank[particle_id])
                 for particle_id, mobile in zip(handoff.particle_ids, handoff.mobile_states))


def encode_handoff(handoff):
    body = asdict(handoff)
    body['held_bank'] = {str(key): value for key, value in handoff.held_bank.items()}
    return _canonical({'body': body, 'checksum': _digest(body)})


def decode_handoff(encoded, roles, fingerprints):
    try:
        envelope = json.loads(encoded)
        if not isinstance(envelope, dict) or set(envelope) != {'body', 'checksum'}:
            raise ValueError('invalid handoff envelope')
        body, checksum = envelope['body'], envelope['checksum']
        if not compare_digest(checksum, _digest(body)):
            raise ValueError('handoff checksum mismatch')
        held_bank = {int(key): value for key, value in body['held_bank'].items()}
        handoff = Handoff(
            body['model_fingerprint'], body['roles_fingerprint'], body['temperature'],
            body['leg'], body['grid_index'], tuple(body['particle_ids']),
            tuple(body['mobile_states']), tuple(body['ancestors']),
            tuple(body['log_weights']), held_bank)
    except (TypeError, KeyError, OverflowError, RecursionError) as error:
        raise ValueError('invalid handoff contents') from error
    if handoff.model_fingerprint != fingerprints[0] or handoff.roles_fingerprint != fingerprints[1]:
        raise ValueError('handoff model or role declaration mismatch')
    # Fail fast if the packed mobile values exceed the declared mobile width.
    limit = 1 << len(roles.mobile)
    if any(not 0 <= value < limit for value in handoff.mobile_states):
        raise ValueError('handoff mobile value outside the declared mobile bits')
    return handoff
