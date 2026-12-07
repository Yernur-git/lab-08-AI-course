import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run([sys.executable, '-m', 'shoplearn', *map(str, args)],
                          cwd=ROOT, text=True, capture_output=True, timeout=60)


def success(*args):
    result = cli(*args)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    return json.loads(result.stdout)


def test_sessions_match_in_separate_processes(tmp_path):
    whole, split = tmp_path / 'whole.json', tmp_path / 'split.json'
    success('train', '--fee', 200, '--seed', 3, '--days', 303, '--out', whole)
    success('train', '--fee', 200, '--seed', 3, '--days', 99, '--out', split)
    success('train', '--fee', 200, '--seed', 3, '--days', 204,
            '--resume', split, '--out', split)
    one = success('evaluate', whole)
    two = success('evaluate', split)
    assert one == two
    assert one['days_trained'] == 303
    assert len(one['policy']) == 11
    assert all(0 <= action <= 10 - stock for stock, action in enumerate(one['policy']))
    assert len(one['q_sha256']) == 64
    assert one['regret'] == pytest.approx(one['optimum'] - one['score'])


def test_compare_contract():
    result = success('compare', '--fee', 200, '--days', 3, '--n-seeds', 2)
    assert (result['fee'], result['days'], result['n_seeds']) == (200, 3, 2)
    assert [row['route'] for row in result['routes']] == [
        'order-up-to sweep', 'value iteration', 'Q-learning']
    assert [row['runs'] for row in result['routes']] == [2, 1, 2]


@pytest.mark.parametrize('flag,value', [
    ('--fee', '-1'), ('--fee', '1.5'), ('--days', '0'), ('--seed', '-1'),
    ('--alpha', '0'), ('--alpha', '1.1'), ('--alpha', 'nan'), ('--alpha', 'inf'),
    ('--half-life', '0'), ('--half-life', 'nan'), ('--epsilon', '-0.1'),
    ('--epsilon', '1.1'), ('--epsilon', 'inf'), ('--epsilon', 'no'),
])
def test_invalid_training_arguments(tmp_path, flag, value):
    out = tmp_path / 'out.json'
    options = {'--fee': '200', '--days': '1', '--seed': '0', '--out': str(out)}
    options[flag] = value
    result = cli('train', *(part for pair in options.items() for part in pair))
    assert result.returncode != 0
    assert result.stderr and 'Traceback' not in result.stderr
    assert not result.stdout and not out.exists()


@pytest.mark.parametrize('options', [[], ['--fee', '0'], ['--days', '1', '--fee', '0']])
def test_missing_training_arguments(options):
    result = cli('train', *options)
    assert result.returncode != 0
    assert result.stderr and 'Traceback' not in result.stderr


@pytest.mark.parametrize('flag,value', [('--fee', '0'), ('--seed', '2'),
                                     ('--alpha', '.9'), ('--half-life', '25'),
                                     ('--epsilon', '.8')])
def test_resume_mismatch_preserves_files(tmp_path, flag, value):
    source, out = tmp_path / 'source.json', tmp_path / 'out.json'
    success('train', '--fee', 200, '--seed', 1, '--days', 17, '--out', source)
    before = source.read_bytes()
    out.write_text('keep this file')
    options = {'--fee': '200', '--seed': '1', '--days': '1',
               '--resume': str(source), '--out': str(out)}
    options[flag] = value
    result = cli('train', *(part for pair in options.items() for part in pair))
    assert result.returncode != 0 and 'does not match' in result.stderr
    assert 'Traceback' not in result.stderr and not result.stdout
    assert source.read_bytes() == before
    assert out.read_text() == 'keep this file'


def test_saved_settings_apply_when_omitted(tmp_path):
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    settings = ['--alpha', '.3', '--half-life', 'inf', '--epsilon', '1']
    success('train', '--fee', 0, '--seed', 0, '--days', 101, '--out', a, *settings)
    success('train', '--fee', 0, '--seed', 0, '--days', 100, '--out', b, *settings)
    success('train', '--fee', 0, '--seed', 0, '--days', 1, '--resume', b, '--out', b)
    assert success('evaluate', a) == success('evaluate', b)


@pytest.mark.parametrize('content', [None, '{', '[]', '{"version":999}', ''])
def test_bad_checkpoint_cli(tmp_path, content):
    source, out = tmp_path / 'bad.json', tmp_path / 'out.json'
    if content is not None:
        source.write_text(content)
    for command in [('evaluate', source),
                    ('train', '--fee', 0, '--seed', 0, '--days', 1,
                     '--resume', source, '--out', out)]:
        result = cli(*command)
        assert result.returncode != 0 and result.stderr
        assert 'Traceback' not in result.stderr and not result.stdout
        assert not out.exists()


def test_invalid_compare_arguments():
    result = cli('compare', '--fee', 0, '--days', 1, '--n-seeds', 1)
    assert result.returncode != 0 and 'Traceback' not in result.stderr


def test_unwritable_output_parent(tmp_path):
    out = tmp_path / 'missing-parent' / 'out.json'
    result = cli('train', '--fee', 0, '--seed', 0, '--days', 1, '--out', out)
    assert result.returncode != 0 and 'Traceback' not in result.stderr
    assert not out.exists()
