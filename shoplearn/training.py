"""Training state and the day loop; evaluation never changes this state."""

from dataclasses import dataclass
import hashlib

import numpy as np

from lab08_core import (
    InventoryEnv, ShopParams, greedy_policy, legal_mask, run_value_iteration, score_policy,
)
from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


@dataclass
class TrainingState:
    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator


def new_state(fee, seed, alpha=0.5, half_life=50.0, epsilon=0.2):
    params = ShopParams(order_fixed_cost=fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(fee, seed, alpha, half_life, epsilon, 0, q,
                         np.zeros(mask.shape), env, np.random.default_rng(agent_seed))


def train(state, days):
    mask = legal_mask(state.env.params)
    stock = state.env.get_state()['stock']
    for _ in range(days):
        action = epsilon_greedy(state.q, stock, state.epsilon, mask, state.agent_rng)
        next_stock, reward, terminated, truncated, _ = state.env.step(action)
        step = state.alpha / (1.0 + state.visits[stock, action] / state.half_life)
        state.visits[stock, action] += 1
        q_update(state.q, stock, action, reward, next_stock, step, GAMMA, mask)
        stock = next_stock
        if terminated or truncated:
            stock, _ = state.env.reset()
        state.days_trained += 1


def evaluate(state):
    params = state.env.params
    policy = greedy_policy(state.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        'days_trained': state.days_trained, 'fee': state.fee, 'seed': state.seed,
        'score': score, 'optimum': optimum, 'regret': optimum - score,
        'policy': policy.probs.argmax(axis=1).tolist(),
        'q_sha256': hashlib.sha256(
            np.ascontiguousarray(state.q, dtype='<f8').tobytes()).hexdigest(),
    }
