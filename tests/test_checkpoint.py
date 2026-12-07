import hashlib
import json

import pytest

from shoplearn.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from shoplearn.training import new_state, train


@pytest.fixture
def checkpoint(tmp_path):
    state = new_state(200, 4)
    train(state, 17)
    path = tmp_path / 'checkpoint.json'
    save_checkpoint(state, path)
    return path


@pytest.mark.parametrize('content', ['', '{"version":', '[]', '{"version": 999}',
                                     '{"version": 1}', 'not JSON'])
def test_damaged_checkpoint(checkpoint, content):
    checkpoint.write_text(content, encoding='utf-8')
    with pytest.raises(CheckpointError):
        load_checkpoint(checkpoint)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(CheckpointError, match='cannot read'):
        load_checkpoint(tmp_path / 'missing.json')


def test_checksum(checkpoint):
    data = json.loads(checkpoint.read_text())
    data['payload']['q'][0][0] += 1
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(CheckpointError, match='checksum'):
        load_checkpoint(checkpoint)


@pytest.mark.parametrize('field,value', [
    ('q', []), ('visits', []), ('days_trained', 99), ('fee', -1),
    ('alpha', 0), ('half_life', 0), ('epsilon', 2), ('agent_rng', {}),
    ('environment', {'stock': 5, 'day': 0, 'rng': None}),
])
def test_invalid_payload_even_with_checksum(checkpoint, field, value):
    data = json.loads(checkpoint.read_text())
    data['payload'][field] = value
    encoded = json.dumps(data['payload'], sort_keys=True, separators=(',', ':'), allow_nan=False)
    data['sha256'] = hashlib.sha256(encoded.encode('utf-8')).hexdigest()
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(CheckpointError):
        load_checkpoint(checkpoint)


def test_failed_replace_preserves_existing_file(checkpoint, monkeypatch):
    import shoplearn.checkpoint as storage
    original = checkpoint.read_bytes()
    state = load_checkpoint(checkpoint)
    train(state, 1)

    def fail(*args):
        raise PermissionError('simulated replace failure')

    monkeypatch.setattr(storage.os, 'replace', fail)
    with pytest.raises(PermissionError):
        save_checkpoint(state, checkpoint)
    assert checkpoint.read_bytes() == original
    assert not list(checkpoint.parent.glob('.shoplearn-*.tmp'))
