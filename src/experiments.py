import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .generate import exact_table, generate_longitudinal
from .masking import expected_utility_of_mask, sample_from_q, solve_lp_for_k
from .verify import daily_log_ratio, verify_policy


def split_people(n, seed):
    rng = np.random.default_rng(seed * 1000 + 7)
    idx = rng.permutation(n)
    n_dev = int(n * 0.6)
    n_val = int(n * 0.2)
    return idx[:n_dev], idx[n_dev:n_dev + n_val], idx[n_dev + n_val:]


def mask_features(masks):
    out = np.zeros((masks.shape[0], 12))
    for i in range(masks.shape[0]):
        bits = np.array([[(m >> j) & 1 for j in range(4)] for m in masks[i]])
        out[i, 0:4] = bits.mean(axis=0)
        out[i, 4:8] = bits.std(axis=0)
        for j in range(4):
            best = cur = 0
            for v in bits[:, j]:
                if v == 0:
                    cur += 1
                    best = max(best, cur)
                else:
                    cur = 0
            out[i, 8 + j] = best
    return out


def value_features(values, masks):
    out = np.zeros((values.shape[0], 2))
    for i in range(values.shape[0]):
        hr = [values[i, t, 0] for t in range(values.shape[1]) if (masks[i, t] >> 0) & 1]
        sl = [values[i, t, 2] for t in range(values.shape[1]) if (masks[i, t] >> 2) & 1]
        out[i, 0] = float(np.mean(hr)) if hr else 72.0
        out[i, 1] = float(np.mean(sl)) if sl else 7.3
    return out


def fit_logreg(x_train, y_train, x_test, y_test):
    clf = LogisticRegression(max_iter=500)
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_test)[:, 1]
    return prob


def bootstrap_auc(y_true, score, rng, n_boot=1000):
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], score[idx]))
    vals = np.asarray(vals)
    return float(vals.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def identity_eps(table):
    actual = 0.0
    for k in (0, 1):
        for m in range(16):
            a0, a1 = table[(0, k)][m], table[(1, k)][m]
            if a0 <= 0 and a1 <= 0:
                continue
            if a0 <= 0 or a1 <= 0:
                return float("inf")
            actual = max(actual, abs(float(np.log(a1 / a0))))
    return actual


def fixed_template_eps(table, template):
    actual = 0.0
    for k in (0, 1):
        for m in range(16):
            if m & ~template:
                continue
            p0 = sum(table[(0, k)][a] for a in range(16) if (a & template) == m)
            p1 = sum(table[(1, k)][a] for a in range(16) if (a & template) == m)
            if p0 <= 0 and p1 <= 0:
                continue
            if p0 <= 0 or p1 <= 0:
                return float("inf")
            actual = max(actual, abs(float(np.log(p1 / p0))))
    return actual


def mean_utility(table, weights, transform):
    total = 0.0
    for s in (0, 1):
        for k in (0, 1):
            for a in range(16):
                total += table[(s, k)][a] * expected_utility_of_mask(transform(a), weights)
    return float(total / 4.0)


def apply_persistence(rng, masks, prob=0.7):
    out = masks.copy()
    for i in range(masks.shape[0]):
        for t in range(1, masks.shape[1]):
            if rng.random() < prob:
                out[i, t] = out[i, t - 1]
    return out


def apply_burst(rng, masks, prob=0.1, length=3):
    out = masks.copy()
    n_days = masks.shape[1]
    for i in range(masks.shape[0]):
        for start in range(0, n_days, 7):
            if rng.random() < prob:
                for t in range(start, min(start + length, n_days)):
                    out[i, t] = 0
    return out


def experiment_all(seed, config, outdir):
    os.makedirs(outdir, exist_ok=True)
    started = time.time()
    rng = np.random.default_rng(seed)
    weights = np.asarray(config["utility_weights"], dtype=float)
    table = exact_table(config["base_probs"]["S0"], config["base_probs"]["S1"],
                        config["context_factor"])

    data = generate_longitudinal(rng, config["n_people"], config["n_days"],
                                 config["base_probs"]["S0"],
                                 config["base_probs"]["S1"],
                                 config["context_factor"])
    s, k, avail, values = data["S"], data["K"], data["A"], data["values"]
    dev, _, test = split_people(config["n_people"], seed)

    f_mask = mask_features(avail)
    f_value = value_features(values, avail)
    rows = []
    rng_b = np.random.default_rng(seed + 100)
    for feat_name, feat in [("mask", f_mask), ("value", f_value)]:
        prob = fit_logreg(feat[dev], s[dev], feat[test], s[test])
        auc = float(roc_auc_score(s[test], prob))
        mean, lo, hi = bootstrap_auc(s[test], prob, rng_b)
        rows.append({"seed": seed, "features": feat_name, "classifier": "logreg",
                     "auroc": auc, "ci_lo": lo, "ci_hi": hi})
        clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)
        clf.fit(feat[dev], s[dev])
        prob = clf.predict_proba(feat[test])[:, 1]
        auc = float(roc_auc_score(s[test], prob))
        mean, lo, hi = bootstrap_auc(s[test], prob, rng_b)
        rows.append({"seed": seed, "features": feat_name, "classifier": "rf",
                     "auroc": auc, "ci_lo": lo, "ci_hi": hi})
    rng_shuf = np.random.default_rng(seed + 999)
    y_shuf = s[dev].copy()
    rng_shuf.shuffle(y_shuf)
    prob = fit_logreg(f_mask[dev], y_shuf, f_mask[test], s[test])
    rows.append({"seed": seed, "features": "mask_shuffled",
                 "classifier": "logreg",
                 "auroc": float(roc_auc_score(s[test], prob)),
                 "ci_lo": "", "ci_hi": ""})

    null_table = exact_table(config["base_probs"]["S0"],
                             config["base_probs"]["S0"],
                             config["context_factor"])
    rng_n = np.random.default_rng(seed + 200)
    null_data = generate_longitudinal(rng_n, 1500, config["n_days"],
                                      config["base_probs"]["S0"],
                                      config["base_probs"]["S0"],
                                      config["context_factor"])
    f_null = mask_features(null_data["A"])
    sn = null_data["S"]
    idx = np.random.default_rng(seed + 201).permutation(1500)
    d, t = idx[:900], idx[900:]
    prob = fit_logreg(f_null[d], sn[d], f_null[t], sn[t])
    rows.append({"seed": seed, "features": "mask_null_identical",
                 "classifier": "logreg",
                 "auroc": float(roc_auc_score(sn[t], prob)),
                 "ci_lo": "", "ci_hi": ""})
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "mask_attack.csv"), index=False)

    frontier = []
    for eps in config["epsilons"]:
        solved = {kk: solve_lp_for_k(table[(0, kk)], table[(1, kk)], weights, eps)
                  for kk in (0, 1)}
        ok, viol, actuals = verify_policy(
            table, {kk: solved[kk]["q"] for kk in (0, 1)}, eps)
        utility = float(np.mean([solved[kk]["utility"] for kk in (0, 1)]))
        actual = float(max(actuals[0], actuals[1]))
        frontier.append({"seed": seed, "method": "lp", "eps_target": eps,
                         "eps_actual": actual, "utility": utility,
                         "ok": ok, "viol": 0.0 if np.isfinite(viol) else 1e9})
        with open(os.path.join(outdir, "policy_eps%s.json" % eps), "w") as f:
            json.dump({"eps": eps, "utility": utility,
                       "actual": actual, "ok": bool(ok)}, f)
    red_eps = identity_eps(table)
    red_util = mean_utility(table, weights, lambda a: a)
    frontier.append({"seed": seed, "method": "redaction", "eps_target": "",
                     "eps_actual": red_eps, "utility": red_util,
                     "ok": True, "viol": 0.0})
    for template in range(16):
        frontier.append({"seed": seed, "method": "fixed%d" % template,
                         "eps_target": "",
                         "eps_actual": fixed_template_eps(table, template),
                         "utility": mean_utility(table, weights,
                                                 lambda a, t=template: a & t),
                         "ok": True, "viol": 0.0})
    pd.DataFrame(frontier).to_csv(os.path.join(outdir, "frontier.csv"), index=False)

    policies_05 = {kk: solve_lp_for_k(table[(0, kk)], table[(1, kk)], weights, 0.5)["q"]
                   for kk in (0, 1)}
    policies_01 = {kk: solve_lp_for_k(table[(0, kk)], table[(1, kk)], weights, 0.1)["q"]
                   for kk in (0, 1)}
    rng_u = np.random.default_rng(seed + 11)
    flat_a = avail.reshape(-1)
    flat_k = np.repeat(k[:, None], config["n_days"], axis=1).reshape(-1)
    full_lp05 = sample_from_q(rng_u, flat_a, flat_k, policies_05).reshape(avail.shape)
    rng_u2 = np.random.default_rng(seed + 12)
    full_lp01 = sample_from_q(rng_u2, flat_a, flat_k, policies_01).reshape(avail.shape)

    retrained = []
    candidates = [("redaction", avail), ("lp_eps0.5", full_lp05),
                  ("lp_eps0.1", full_lp01), ("fixed7", avail & 7),
                  ("fixed5", avail & 5)]
    for name, masks in candidates:
        feat = mask_features(masks)
        prob = fit_logreg(feat[dev], s[dev], feat[test], s[test])
        auc = float(roc_auc_score(s[test], prob))
        _, lo, hi = bootstrap_auc(s[test], prob, rng_b)
        ret = float(np.mean([bin(int(m)).count("1") for m in masks[test].ravel()]) / 4.0)
        retrained.append({"seed": seed, "policy": name, "auroc": auc,
                          "ci_lo": lo, "ci_hi": hi, "retention": ret})
    pd.DataFrame(retrained).to_csv(os.path.join(outdir, "retrained_attack.csv"),
                                   index=False)

    rng_t = np.random.default_rng(seed + 5)
    transcript_rows = []
    for horizon in config["transcript_horizons"]:
        losses = []
        for i in test[:400]:
            probs = table[(int(s[i]), int(k[i]))]
            draws = rng_t.choice(16, size=horizon, p=probs / probs.sum())
            total = 0.0
            for a in draws:
                a = int(a)
                cands = [m for m in range(16) if (m & ~a) == 0]
                pr = np.array([policies_05[int(k[i])][(a, m)] for m in cands])
                pr = pr / pr.sum()
                m = cands[int(rng_t.choice(len(cands), p=pr))]
                total += daily_log_ratio(table, policies_05[int(k[i])], int(k[i]), m)
            losses.append(total)
        losses = np.asarray(losses)
        transcript_rows.append({"seed": seed, "T": horizon,
                                "bound": horizon * 0.5,
                                "mean_abs_lr": float(np.mean(np.abs(losses))),
                                "max_abs_lr": float(np.max(np.abs(losses)))})
    pd.DataFrame(transcript_rows).to_csv(os.path.join(outdir, "longitudinal.csv"),
                                         index=False)

    def weekly_errors(masks):
        hrs, sls, cov_all, cov_glu = [], [], [], []
        for idx, gi in enumerate(test):
            true_hr = float(values[gi, :, 0].mean())
            true_sl = float(values[gi, :, 2].mean())
            got_hr = [values[gi, t, 0] for t in range(config["n_days"])
                      if (masks[idx, t] >> 0) & 1]
            got_sl = [values[gi, t, 2] for t in range(config["n_days"])
                      if (masks[idx, t] >> 2) & 1]
            hrs.append(abs((float(np.mean(got_hr)) if got_hr else 72.0) - true_hr))
            sls.append(abs((float(np.mean(got_sl)) if got_sl else 7.3) - true_sl))
            cov_all.append(sum(bin(int(m)).count("1") for m in masks[idx])
                           / (config["n_days"] * 4.0))
            cov_glu.append(sum(1 for m in masks[idx] if (int(m) >> 1) & 1)
                           / config["n_days"])
        return (float(np.mean(hrs)), float(np.mean(sls)),
                float(np.mean(cov_all)), float(np.mean(cov_glu)))

    hr_red, sl_red, ret_red, glu_red = weekly_errors(avail[test])
    hr_lp, sl_lp, ret_lp, glu_lp = weekly_errors(full_lp05[test])
    pd.DataFrame([
        {"seed": seed, "method": "redaction", "hr_mae": hr_red,
         "sleep_mae": sl_red, "retention": ret_red,
         "glucose_coverage": glu_red},
        {"seed": seed, "method": "lp_eps0.5", "hr_mae": hr_lp,
         "sleep_mae": sl_lp, "retention": ret_lp,
         "glucose_coverage": glu_lp},
    ]).to_csv(os.path.join(outdir, "utility.csv"), index=False)

    stress_rows = []
    rng_s = np.random.default_rng(seed + 50)
    for variant, masks in [("main", avail),
                           ("persistence", apply_persistence(rng_s, avail, 0.7)),
                           ("burst", apply_burst(rng_s, avail, 0.1, 3))]:
        feat = mask_features(masks)
        prob = fit_logreg(feat[dev], s[dev], feat[test], s[test])
        stress_rows.append({"seed": seed, "variant": variant,
                            "auroc": float(roc_auc_score(s[test], prob))})
    shifted_s1 = [float(np.clip(p + 0.15, 0.0, 1.0))
                  for p in config["base_probs"]["S1"]]
    shifted_table = exact_table(config["base_probs"]["S0"], shifted_s1,
                                config["context_factor"])
    ok_s, viol_s, _ = verify_policy(shifted_table, policies_05, 0.5)
    stress_rows.append({"seed": seed, "variant": "shift_plus015_nominal_cert",
                        "auroc": "",
                        "cert_ok": bool(ok_s),
                        "cert_viol": float(viol_s) if np.isfinite(viol_s) else "inf"})
    pd.DataFrame(stress_rows).to_csv(os.path.join(outdir, "stress.csv"), index=False)

    ok, viol, actuals = verify_policy(table, policies_05, 0.5)
    with open(os.path.join(outdir, "certificate.json"), "w") as f:
        json.dump({"eps_target": 0.5, "ok": bool(ok),
                   "viol": float(viol) if np.isfinite(viol) else None,
                   "actual": {str(kk): float(v) for kk, v in actuals.items()},
                   "seed": seed}, f, indent=2)
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({"seed": seed, "seconds": time.time() - started,
                   "n_people": config["n_people"], "n_days": config["n_days"]},
                  f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--out", default="results/seed11")
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    experiment_all(args.seed, config, args.out)


if __name__ == "__main__":
    main()
