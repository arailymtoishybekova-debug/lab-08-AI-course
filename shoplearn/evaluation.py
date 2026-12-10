"""What ``evaluate`` and ``compare`` report, as plain dicts ready for ``json.dumps``."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from lab08_core import (ShopParams, compare_strategies, describe_policy, greedy_policy,
                        run_value_iteration, score_policy)
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import TrainingState


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of the table, exactly as the assignment defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def optimum(params: ShopParams) -> float:
    """Score of value iteration driven by our ``bellman_backup``."""
    return run_value_iteration(params, GAMMA, bellman_backup).score


def evaluate(state: TrainingState) -> dict[str, Any]:
    """Score the greedy policy of the saved table against the optimum."""
    s = state.settings
    params = s.params
    policy = greedy_policy(state.q, state.mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    best = optimum(params)
    return {
        "days_trained": state.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon,
        "score": score,
        "optimum": best,
        "regret": best - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_description": describe_policy(policy),
        "q_sha256": q_sha256(state.q),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The three routes of Lab 07 on one shop; seeds ``0 .. n_seeds - 1``."""
    result = compare_strategies(ShopParams(order_fixed_cost=fee), GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update, q_steps=days,
                                seeds=tuple(range(n_seeds)))
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": result.rows()}
