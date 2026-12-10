import numpy as np

from .generate import subsets_of


def check_tables(table, tol=1e-9):
    for key, v in table.items():
        assert abs(float(v.sum()) - 1.0) < tol, key


def verify_policy(table, policies_q, eps, tol=1e-8):
    max_viol = 0.0
    actuals = {}
    ok = True
    for k in (0, 1):
        p0, p1 = table[(0, k)], table[(1, k)]
        q = policies_q[k]
        for a in range(16):
            s = sum(q[(a, m)] for m in subsets_of(a))
            if abs(s - 1.0) > 1e-6:
                ok = False
        pM0 = np.zeros(16)
        pM1 = np.zeros(16)
        for (a, m), v in q.items():
            pM0[m] += p0[a] * v
            pM1[m] += p1[a] * v
        actual = 0.0
        for m in range(16):
            if pM0[m] <= 0 and pM1[m] <= 0:
                continue
            if pM0[m] <= 0 or pM1[m] <= 0:
                ok = False
                actual = float("inf")
                max_viol = float("inf")
                continue
            lr = abs(float(np.log(pM1[m] / pM0[m])))
            actual = max(actual, lr)
            if lr - eps > tol:
                ok = False
                max_viol = max(max_viol, lr - eps)
        actuals[k] = actual
    return ok, max_viol, actuals


def daily_log_ratio(table, q, k, m):
    p0, p1 = table[(0, k)], table[(1, k)]
    pM0 = sum(p0[a] * q[(a, m)] for a in range(16) if (m & ~a) == 0)
    pM1 = sum(p1[a] * q[(a, m)] for a in range(16) if (m & ~a) == 0)
    if pM0 <= 0 or pM1 <= 0:
        return 0.0 if pM0 == pM1 else float("inf")
    return float(np.log(pM1 / pM0))
