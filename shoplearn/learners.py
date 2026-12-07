"""The three learner functions used in Lab 07."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    future_value = np.einsum("ask,k->sa", p_next, v)
    q = reward + gamma * future_value
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    legal_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    return int(legal_actions[np.argmax(q[state, legal_actions])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
