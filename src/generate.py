import itertools

import numpy as np

GROUPS = ["hr", "glucose", "sleep", "med"]
N_GROUPS = 4
N_MASKS = 16


def exact_table(base_s0, base_s1, context_factor=0.85):
    tables = {}
    for s, base in ((0, base_s0), (1, base_s1)):
        for k in (0, 1):
            probs = np.clip(
                np.asarray(base, dtype=float)
                * (context_factor if k == 1 else 1.0),
                0.0,
                1.0,
            )
            table = np.zeros(N_MASKS)
            for a in range(N_MASKS):
                p = 1.0
                for j in range(N_GROUPS):
                    bit = (a >> j) & 1
                    p *= probs[j] if bit else (1.0 - probs[j])
                table[a] = p
            table /= table.sum()
            tables[(s, k)] = table
    return tables


def mask_to_bits(a):
    return np.array([(a >> j) & 1 for j in range(N_GROUPS)], dtype=float)


def subsets_of(a):
    members = [j for j in range(N_GROUPS) if (a >> j) & 1]
    out = []
    for r in range(len(members) + 1):
        for combo in itertools.combinations(members, r):
            m = 0
            for j in combo:
                m |= 1 << j
            out.append(m)
    return out


def bits_to_mask(bits):
    m = 0
    for j, b in enumerate(bits):
        if b:
            m |= 1 << j
    return int(m)


def generate_longitudinal(rng, n_people=3000, n_days=28, base_s0=None,
                          base_s1=None, context_factor=0.85):
    if base_s0 is None:
        base_s0 = [0.90, 0.85, 0.90, 0.80]
    if base_s1 is None:
        base_s1 = [0.90, 0.30, 0.90, 0.25]

    base_s0 = np.asarray(base_s0, dtype=float)
    base_s1 = np.asarray(base_s1, dtype=float)

    s = (rng.random(n_people) < 0.5).astype(int)
    k = (rng.random(n_people) < 0.5).astype(int)
    u = rng.standard_normal(n_people)

    hr = 72.0 + 3.0 * u[:, None] + 2.0 * s[:, None] \
        + rng.standard_normal((n_people, n_days)) * 4.0
    glucose = 95.0 + 22.0 * s[:, None] \
        + rng.standard_normal((n_people, n_days)) * 8.0
    sleep = 7.3 - 0.25 * u[:, None] - 0.15 * s[:, None] \
        + rng.standard_normal((n_people, n_days)) * 0.5
    sleep = np.clip(sleep, 3.0, 12.0)
    med = (rng.random((n_people, n_days)) < (0.15 + 0.55 * s[:, None])).astype(float)
    values = np.stack([hr, glucose, sleep, med], axis=-1)

    collect = np.full(N_GROUPS, 0.95)
    consent_base = np.clip(base_s0 / 0.95, 0.0, 1.0)

    natural = np.zeros((n_people, n_days), dtype=int)
    consent = np.zeros((n_people, n_days), dtype=int)
    avail = np.zeros((n_people, n_days), dtype=int)

    for i in range(n_people):
        cf = context_factor if k[i] == 1 else 1.0
        p_avail = (base_s0 if s[i] == 0 else base_s1) * cf
        p_collect = collect * cf
        p_extra_collect = np.clip(p_collect - p_avail, 0.0, 1.0)
        for t in range(n_days):
            final_bits = (rng.random(N_GROUPS) < p_avail).astype(int)
            final_mask = bits_to_mask(final_bits)
            extra_c = (rng.random(N_GROUPS) < p_extra_collect).astype(int)
            nat_mask = final_mask | (bits_to_mask(extra_c) & ~final_mask)
            extra_con = (rng.random(N_GROUPS) < 0.10).astype(int)
            con_mask = final_mask | (
                bits_to_mask(extra_con) & nat_mask & ~final_mask
            )
            natural[i, t] = nat_mask
            consent[i, t] = con_mask
            avail[i, t] = nat_mask & con_mask

    return {
        "S": s,
        "K": k,
        "U": u,
        "values": values,
        "natural": natural,
        "consent": consent,
        "A": avail,
    }
