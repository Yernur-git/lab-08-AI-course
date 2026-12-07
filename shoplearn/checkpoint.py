"""Versioned JSON checkpoints, validated before they can reach the trainer."""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .training import GAMMA, TrainingState

VERSION = 1


class CheckpointError(ValueError):
    """A checkpoint cannot be used by this program."""


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _payload(state):
    mask = legal_mask(state.env.params)
    return {
        'fee': state.fee, 'seed': state.seed, 'gamma': GAMMA,
        'alpha': state.alpha, 'epsilon': state.epsilon,
        'half_life': 'inf' if math.isinf(state.half_life) else state.half_life,
        'days_trained': state.days_trained,
        # JSON null represents illegal orders; legal values stay ordinary floats.
        'q': [[float(state.q[s, a]) if mask[s, a] else None
               for a in range(mask.shape[1])] for s in range(mask.shape[0])],
        'visits': state.visits.astype(np.int64).tolist(),
        'environment': state.env.get_state(),
        'agent_rng': state.agent_rng.bit_generator.state,
    }


def save_checkpoint(state, filename):
    payload = _payload(state)
    document = {'version': VERSION, 'payload': payload,
                'sha256': hashlib.sha256(_canonical(payload)).hexdigest()}
    data = _canonical(document)
    target = Path(filename)
    temporary = None
    try:
        # Replace only after the complete new checkpoint is on disk.
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.shoplearn-',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'invalid {name}')
    return value


def _number(value, name, minimum, maximum=None, exclusive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'invalid {name}')
    if (value <= minimum if exclusive else value < minimum):
        raise ValueError(f'invalid {name}')
    if maximum is not None and value > maximum:
        raise ValueError(f'invalid {name}')
    return float(value)


def _restore(payload):
    fee = _integer(payload['fee'], 'fee')
    seed = _integer(payload['seed'], 'seed')
    days = _integer(payload['days_trained'], 'days_trained', 1)
    if payload['gamma'] != GAMMA:
        raise ValueError('unsupported discount factor')
    alpha = _number(payload['alpha'], 'alpha', 0, 1, exclusive=True)
    epsilon = _number(payload['epsilon'], 'epsilon', 0, 1)
    raw_half = payload['half_life']
    half_life = (float('inf') if raw_half == 'inf'
                 else _number(raw_half, 'half_life', 0, exclusive=True))
    params = ShopParams(order_fixed_cost=fee)
    mask = legal_mask(params)
    raw_q = payload['q']
    raw_visits = payload['visits']
    for table in (raw_q, raw_visits):
        if not isinstance(table, list) or len(table) != mask.shape[0]:
            raise ValueError('wrong table shape')
        if any(not isinstance(row, list) or len(row) != mask.shape[1] for row in table):
            raise ValueError('wrong table shape')
    q = np.full(mask.shape, -np.inf)
    for s, a in np.ndindex(mask.shape):
        if mask[s, a]:
            value = raw_q[s][a]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('invalid legal Q value')
            q[s, a] = value
        elif raw_q[s][a] is not None:
            raise ValueError('illegal Q entries must be null')
        visits = _integer(raw_visits[s][a], 'visit count')
        if not mask[s, a] and visits:
            raise ValueError('illegal action has visits')
    if sum(map(sum, raw_visits)) != days:
        raise ValueError('visit counts do not match trained days')
    visits = np.asarray(raw_visits, dtype=float)
    if not np.isfinite(visits).all():
        raise ValueError('invalid visit table')
    environment = payload['environment']
    stock = _integer(environment['stock'], 'stock')
    day = _integer(environment['day'], 'episode day')
    if stock > params.capacity or day != days % params.horizon:
        raise ValueError('inconsistent environment state')
    if day == 0 and stock != params.start_stock:
        raise ValueError('invalid reset stock')
    if environment['rng'] is None:
        raise ValueError('missing demand generator')
    env = InventoryEnv(params)
    env.set_state(environment)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = payload['agent_rng']
    return TrainingState(fee, seed, alpha, half_life, epsilon, days, q, visits, env, agent_rng)


def load_checkpoint(filename):
    try:
        document = json.loads(Path(filename).read_text(encoding='utf-8'))
        if not isinstance(document, dict):
            raise ValueError('expected a checkpoint object')
        if type(document['version']) is not int or document['version'] != VERSION:
            raise ValueError('unsupported checkpoint version')
        payload = document['payload']
        if document['sha256'] != hashlib.sha256(_canonical(payload)).hexdigest():
            raise ValueError('checksum mismatch')
        return _restore(payload)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        raise CheckpointError(f'invalid checkpoint: {exc}') from None
    except OSError as exc:
        raise CheckpointError(f'cannot read checkpoint: {exc.strerror}') from None
