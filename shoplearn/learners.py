"""The three learner functions from Lab 07: one value-iteration backup, epsilon-greedy, Q-update.

Signatures are fixed by ``lab08_core`` (``BackupFn``, ``ChooseFn``, ``UpdateFn``).
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: ``(actions, states, states)`` transition table.
        reward: ``(states, actions)`` expected rewards.
        mask: ``(states, actions)``, True where the order fits.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``; illegal pairs hold ``-inf``.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the greedy one.

    One ``rng.random()`` is drawn on every call (plus one ``rng.integers`` when exploring), so
    the random stream does not depend on ``epsilon`` being zero. Greedy ties go to the smaller
    order, as in ``greedy_policy``.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Q-learning update in place: move ``Q(s, a)`` toward ``r + gamma * max_a' Q(s', a')``.

    The max runs over legal orders of ``next_state`` only. Truncation is not termination, so
    the target always bootstraps.
    """
    target = reward + gamma * float(np.max(q[next_state, mask[next_state]]))
    q[state, action] += alpha * (target - q[state, action])
