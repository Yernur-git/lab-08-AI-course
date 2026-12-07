import numpy as np
import pytest

from lab08_core import ShopParams, greedy_policy, legal_mask, run_q_learning
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, evaluate, new_state, train


@pytest.mark.parametrize('fee,seed,days,alpha,half_life,epsilon', [
    (0, 0, 1, .5, 50, .2), (200, 7, 99, .5, 50, .2),
    (200, 3, 100, .5, 50, .2), (400, 12, 301, .3, 10, 1),
    (50, 2, 270, 1, float('inf'), 0),
])
def test_matches_supplied_loop(fee, seed, days, alpha, half_life, epsilon):
    captured = {}

    def capture_update(q, *args):
        q_update(q, *args)
        captured['q'] = q

    reference = run_q_learning(ShopParams(order_fixed_cost=fee), GAMMA, days, seed,
                               epsilon_greedy, capture_update, alpha, half_life, epsilon)
    state = new_state(fee, seed, alpha, half_life, epsilon)
    train(state, days)
    assert state.q.tobytes() == captured['q'].tobytes()
    assert np.array_equal(reference.policy.probs,
                          greedy_policy(state.q, legal_mask(state.env.params)).probs)


@pytest.mark.parametrize('parts', [(1, 1), (99, 1, 1), (100, 100), (137, 63, 201)])
@pytest.mark.parametrize('half_life,epsilon', [(50, .2), (float('inf'), 0), (10, 1)])
def test_resume_bitwise(tmp_path, parts, half_life, epsilon):
    whole = new_state(200, 19, .4, half_life, epsilon)
    train(whole, sum(parts))
    split = new_state(200, 19, .4, half_life, epsilon)
    checkpoint = tmp_path / 'state.json'
    for days in parts:
        train(split, days)
        save_checkpoint(split, checkpoint)
        split = load_checkpoint(checkpoint)
    assert split.q.tobytes() == whole.q.tobytes()
    assert np.array_equal(split.visits, whole.visits)
    assert split.env.get_state() == whole.env.get_state()
    assert split.agent_rng.bit_generator.state == whole.agent_rng.bit_generator.state
    assert evaluate(split) == evaluate(whole)


def test_resume_does_not_replay(tmp_path, monkeypatch):
    state = new_state(200, 0)
    train(state, 137)
    path = tmp_path / 'state.json'
    save_checkpoint(state, path)
    restored = load_checkpoint(path)
    original_step = restored.env.step
    calls = []

    def counted(action):
        calls.append(action)
        return original_step(action)

    monkeypatch.setattr(restored.env, 'step', counted)
    train(restored, 3)
    assert len(calls) == 3
    assert restored.days_trained == 140
