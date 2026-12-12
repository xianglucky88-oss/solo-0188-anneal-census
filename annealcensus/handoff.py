"""Serialize batch-bound scenario reports for handoff to a separate executor process."""
from dataclasses import asdict
from hmac import compare_digest
import json
from math import isfinite

from .checkpoint import _canonical, _digest
from .ledger import Stage
from .paired import Report, Snapshot

_STAGE_FIELDS = ('lower', 'upper', 'log_increment', 'conditional_fraction',
                 'effective_after_weighting', 'resampled', 'proposed', 'accepted',
                 'distinct_ancestors')


def _report_body(report):
    return {'scenario': report.scenario, 'reason': report.reason,
            'stages': [asdict(stage) for stage in report.stages],
            'snapshots': [asdict(snapshot) for snapshot in report.snapshots],
            'checkpoint': None if report.checkpoint is None else report.checkpoint.decode('ascii')}


def encode_reports(batch, reports):
    """Encode reports with the declaring batch fingerprint and a checksum."""
    body = {'version': 1, 'batch': batch.fingerprint,
            'reports': [_report_body(report) for report in reports]}
    return _canonical({'body': body, 'checksum': _digest(body)})


def _finite(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError('report numbers must be finite')
    return float(value)


def _stage(item):
    if not isinstance(item, dict) or set(item) != set(_STAGE_FIELDS):
        raise ValueError('invalid stage record')
    if type(item['resampled']) is not bool:
        raise ValueError('invalid resampling flag')
    if any(type(item[key]) is not int for key in ('proposed', 'accepted', 'distinct_ancestors')):
        raise ValueError('invalid stage counts')
    return Stage(*(_finite(item[key]) for key in _STAGE_FIELDS[:5]), item['resampled'],
                 item['proposed'], item['accepted'], item['distinct_ancestors'])


def _snapshot(item):
    if not isinstance(item, dict) or set(item) != {'temperature', 'log_evidence', 'states',
                                                   'log_weights'}:
        raise ValueError('invalid snapshot record')
    states, log_weights = item['states'], item['log_weights']
    if not isinstance(states, list) or any(type(state) is not int for state in states):
        raise ValueError('invalid snapshot states')
    if not isinstance(log_weights, list):
        raise ValueError('invalid snapshot weights')
    return Snapshot(_finite(item['temperature']), _finite(item['log_evidence']),
                    tuple(states), tuple(_finite(weight) for weight in log_weights))


def _report(item):
    if not isinstance(item, dict) or set(item) != {'scenario', 'reason', 'stages', 'snapshots',
                                                   'checkpoint'}:
        raise ValueError('invalid report record')
    if type(item['scenario']) is not str or type(item['reason']) is not str:
        raise ValueError('invalid report identity')
    if not isinstance(item['stages'], list) or not isinstance(item['snapshots'], list):
        raise ValueError('invalid report collections')
    checkpoint = item['checkpoint']
    if checkpoint is not None:
        if type(checkpoint) is not str:
            raise ValueError('invalid report checkpoint')
        checkpoint = checkpoint.encode('ascii')
    return Report(item['scenario'], item['reason'],
                  tuple(_stage(stage) for stage in item['stages']),
                  tuple(_snapshot(snapshot) for snapshot in item['snapshots']), checkpoint)


def decode_reports(batch, encoded):
    """Decode reports and bind them to the declaring batch fingerprint."""
    try:
        envelope = json.loads(encoded)
        if not isinstance(envelope, dict) or set(envelope) != {'body', 'checksum'}:
            raise ValueError('invalid report envelope')
        body, checksum = envelope['body'], envelope['checksum']
        if (not isinstance(checksum, str) or not checksum.isascii()
                or not compare_digest(checksum, _digest(body))):
            raise ValueError('report checksum mismatch')
        if not isinstance(body, dict) or set(body) != {'version', 'batch', 'reports'}:
            raise ValueError('invalid report body')
        if type(body['version']) is not int or body['version'] != 1 or body['batch'] != batch.fingerprint:
            raise ValueError('report version or batch mismatch')
        if not isinstance(body['reports'], list):
            raise ValueError('invalid report list')
        return tuple(_report(item) for item in body['reports'])
    except (TypeError, KeyError, OverflowError, RecursionError, UnicodeEncodeError) as error:
        raise ValueError('invalid report contents') from error
