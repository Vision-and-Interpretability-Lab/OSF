from src.generate import exact_table, subsets_of
from src.masking import solve_lp_for_k
from src.verify import verify_policy
import numpy as np


def test_tables_normalise():
    tables = exact_table([0.9, 0.85, 0.9, 0.8], [0.9, 0.3, 0.9, 0.25])
    for v in tables.values():
        assert abs(float(v.sum()) - 1.0) < 1e-9


def test_all_empty_policy_is_feasible_at_zero():
    tables = exact_table([0.9, 0.85, 0.9, 0.8], [0.9, 0.3, 0.9, 0.25])
    q = {}
    for k in (0, 1):
        qq = {}
        for a in range(16):
            for m in subsets_of(a):
                qq[(a, m)] = 1.0 if m == 0 else 0.0
        q[k] = qq
    ok, _, _ = verify_policy(tables, q, eps=0.0)
    assert ok


def test_lp_satisfies_requested_bound():
    tables = exact_table([0.9, 0.85, 0.9, 0.8], [0.9, 0.3, 0.9, 0.25])
    weights = np.array([3.0, 0.5, 3.0, 0.5])
    qs = {k: solve_lp_for_k(tables[(0, k)], tables[(1, k)], weights, eps=1.0)["q"]
          for k in (0, 1)}
    ok, _, _ = verify_policy(tables, qs, eps=1.0)
    assert ok


def test_verifier_rejects_infeasible_policy():
    tables = exact_table([0.9, 0.85, 0.9, 0.8], [0.9, 0.3, 0.9, 0.25])
    weights = np.array([3.0, 0.5, 3.0, 0.5])
    qs = {k: solve_lp_for_k(tables[(0, k)], tables[(1, k)], weights, eps=0.5)["q"]
          for k in (0, 1)}
    qs[0][(0, 0)] = 0.0
    ok, _, _ = verify_policy(tables, qs, eps=0.5)
    assert not ok


def test_identical_worlds_allow_full_utility():
    tables = exact_table([0.9, 0.8, 0.9, 0.8], [0.9, 0.8, 0.9, 0.8])
    weights = np.array([3.0, 0.5, 3.0, 0.5])
    res = solve_lp_for_k(tables[(0, 0)], tables[(1, 0)], weights, eps=0.0)
    assert res["utility"] > 0
