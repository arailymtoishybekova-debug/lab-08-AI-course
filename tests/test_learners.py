"""The three Lab 07 functions against the checks supplied in lab08_core."""

import numpy as np

from lab08_core import (ShopParams, check_bellman_backup, check_q_learning, legal_mask,
                        run_value_iteration)
from shoplearn import GAMMA
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)


def test_bellman_backup_with_delivery_fee():
    check_bellman_backup(bellman_backup, ShopParams(order_fixed_cost=200))


def test_epsilon_greedy_never_picks_illegal_order():
    params = ShopParams()
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = 1e9  # an illegal order that looks best must still never be chosen
    rng = np.random.default_rng(1)
    for stock in range(params.n_states):
        for eps in (0.0, 0.5, 1.0):
            assert mask[stock, epsilon_greedy(q, stock, eps, mask, rng)]


def test_value_iteration_converges():
    result = run_value_iteration(ShopParams(), GAMMA, bellman_backup)
    assert np.isfinite(result.score)
