"""Training must reproduce run_q_learning exactly, and resuming must equal one long run."""

import numpy as np
import pytest

import lab08_core
from lab08_core import run_q_learning
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, new_training, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table run_q_learning builds, captured through the update callback."""
    seen = {}

    def spy(q, *args):
        seen["q"] = q
        q_update(q, *args)

    run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, spy,
                   settings.alpha, settings.half_life, settings.epsilon)
    return seen["q"]


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return np.ascontiguousarray(a, "<f8").tobytes() == np.ascontiguousarray(b, "<f8").tobytes()


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 1),
    (Settings(fee=0, seed=0), 100),            # ends exactly on an episode boundary
    (Settings(fee=200, seed=7), 250),          # crosses two truncations
    (Settings(fee=150, seed=3, alpha=1.0, half_life=float("inf"), epsilon=0.0), 300),
    (Settings(fee=50, seed=11, alpha=0.3, half_life=10.0, epsilon=1.0), 123),
])
def test_one_run_equals_run_q_learning(settings, days):
    ours = train(new_training(settings), days)
    assert ours.days_trained == days
    assert same_bits(ours.q, reference_q(settings, days))


@pytest.mark.parametrize("splits", [
    (1, 1), (99, 1), (100, 1), (100, 100), (37, 263), (1, 99, 1, 199), (250, 250, 250),
])
def test_resume_in_memory_equals_one_run(splits):
    settings = Settings(fee=200, seed=5)
    state = new_training(settings)
    for days in splits:
        state = train(state, days)
    whole = train(new_training(settings), sum(splits))
    assert same_bits(state.q, whole.q)
    assert np.array_equal(state.visits, whole.visits)
    assert state.env_state == whole.env_state
    assert state.agent_rng_state == whole.agent_rng_state


def test_resume_does_not_replay(monkeypatch):
    calls = {"n": 0}
    real_step = lab08_core.InventoryEnv.step

    def counting_step(self, action):
        calls["n"] += 1
        return real_step(self, action)

    state = train(new_training(Settings(fee=0, seed=1)), 500)
    monkeypatch.setattr(lab08_core.InventoryEnv, "step", counting_step)
    train(state, 30)
    assert calls["n"] == 30


def test_train_does_not_mutate_its_input():
    state = train(new_training(Settings(fee=0, seed=2)), 50)
    q_before = state.q.copy()
    train(state, 50)
    assert same_bits(state.q, q_before)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_days_must_be_positive_integer(bad):
    with pytest.raises(ValueError):
        train(new_training(Settings(fee=0, seed=0)), bad)


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -3}, {"fee": 0, "seed": 0, "alpha": 0.0},
    {"fee": 0, "seed": 0, "alpha": 1.5}, {"fee": 0, "seed": 0, "half_life": 0.0},
    {"fee": 0, "seed": 0, "half_life": float("nan")}, {"fee": 0, "seed": 0, "epsilon": 1.01},
])
def test_settings_reject_out_of_range(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
