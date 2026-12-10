import numpy as np
from scipy.optimize import linprog

from .generate import mask_to_bits, subsets_of


def expected_utility_of_mask(m, weights):
    return float(np.dot(mask_to_bits(m), np.asarray(weights, dtype=float)))


def solve_lp_for_k(p0, p1, weights, eps):
    pairs = []
    for a in range(16):
        for m in subsets_of(a):
            pairs.append((a, m))
    n = len(pairs)
    p_avg = 0.5 * (np.asarray(p0, dtype=float) + np.asarray(p1, dtype=float))
    weights = np.asarray(weights, dtype=float)

    c = np.array([-p_avg[a] * expected_utility_of_mask(m, weights)
                  for (a, m) in pairs])

    a_eq = np.zeros((16, n))
    for col, (a, _) in enumerate(pairs):
        a_eq[a, col] = 1.0
    b_eq = np.ones(16)

    ee = float(np.exp(eps))
    a_ub = []
    b_ub = []
    for m in range(16):
        row1 = np.zeros(n)
        row0 = np.zeros(n)
        for col, (a, mm) in enumerate(pairs):
            if mm == m:
                row1[col] = p1[a]
                row0[col] = p0[a]
        a_ub.append(row1 - ee * row0)
        b_ub.append(0.0)
        a_ub.append(row0 - ee * row1)
        b_ub.append(0.0)
    a_ub = np.asarray(a_ub)
    b_ub = np.asarray(b_ub)

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                  bounds=(0, 1), method="highs")
    if not res.success:
        raise RuntimeError("LP failed for eps=%s: %s" % (eps, res.message))

    q = {(a, m): float(res.x[col]) for col, (a, m) in enumerate(pairs)}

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
            actual = float("inf")
            break
        actual = max(actual, abs(float(np.log(pM1[m] / pM0[m]))))

    utility = float(sum(
        p_avg[a] * expected_utility_of_mask(m, weights) * v
        for (a, m), v in q.items()
    ))
    return {"q": q, "pM0": pM0, "pM1": pM1,
            "actual_eps": actual, "utility": utility}


def sample_from_q(rng, masks, contexts, policies):
    out = np.zeros_like(masks)
    for i, (a, kk) in enumerate(zip(masks, contexts)):
        a = int(a)
        kk = int(kk)
        q = policies[kk]
        cands = [m for m in subsets_of(a)]
        probs = np.array([q[(a, m)] for m in cands], dtype=float)
        total = probs.sum()
        if total <= 0:
            probs = np.ones(len(cands)) / len(cands)
        else:
            probs = probs / total
        out[i] = cands[int(rng.choice(len(cands), p=probs))]
    return out
