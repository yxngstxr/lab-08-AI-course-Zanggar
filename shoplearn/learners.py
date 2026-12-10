"""The three learning functions from Lab 07, unchanged in signature and behaviour."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2].

    Args:
        p_next: Transition table of shape (actions, states, states).
        reward: Expected reward of shape (states, actions).
        mask: True where the order fits on the shelf, shape (states, actions).
        v: Current state values, shape (states,).
        gamma: Discount factor.

    Returns:
        q of shape (states, actions), with -inf on orders that do not fit.
    """
    expected_next = np.einsum("asn,n->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability epsilon a uniformly random legal order, otherwise the best legal one.

    Ties go to the smaller order (``np.argmax`` returns the first maximum).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on q[state, action], in place.

    The target bootstraps from the best legal order of ``next_state`` (the end of a 100-day
    episode is truncation, not termination, so the future is never worth zero).
    """
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])