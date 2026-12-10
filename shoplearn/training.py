"""Q-learning that can stop after any day and continue later, bit for bit.

The loop is the loop of ``lab08_core.run_q_learning``, taken apart so that everything it keeps
in local variables lives in a ``TrainingState`` that can be written to disk:

* the table ``q`` and the per-pair visit counts (they set the step size),
* the shop (stock, day of the episode, demand generator) via ``InventoryEnv.get_state``,
* the agent's own random generator (exploration),
* the settings and the number of days trained so far.

The current state of the agent is the shop's stock, so it is not stored twice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What defines a training run. Two runs with equal settings give the same tables."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if isinstance(self.fee, bool) or not isinstance(self.fee, int) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not (isinstance(self.alpha, float) and 0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if not (isinstance(self.half_life, float) and self.half_life > 0
                and not math.isnan(self.half_life)):
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not (isinstance(self.epsilon, float) and 0.0 <= self.epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> ShopParams:
        """The shop these settings train on."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything needed to continue training as if the program had never stopped."""

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]
    mask: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.mask = legal_mask(self.settings.params)


def new_training(settings: Settings) -> TrainingState:
    """The state of ``run_q_learning`` just before its first day."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings, 0, q, np.zeros(mask.shape), env.get_state(),
                         agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Train ``days`` more days, starting where ``state`` stopped. Returns a new state.

    Each day does what one iteration of ``run_q_learning``'s loop does, in the same order, so
    the random streams are consumed identically and the table matches bit for bit.
    """
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError(f"days must be an integer >= 1, got {days!r}")
    s = state.settings
    env = InventoryEnv(s.params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state
    q, visits, mask = state.q.copy(), state.visits.copy(), state.mask
    obs = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, obs, s.epsilon, mask, agent_rng))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[obs, action] / s.half_life)
        visits[obs, action] += 1
        q_update(q, obs, action, reward, next_obs, step, GAMMA, mask)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()  # seed=None keeps the demand stream going
    return TrainingState(s, state.days_trained + days, q, visits, env.get_state(),
                         agent_rng.bit_generator.state)
