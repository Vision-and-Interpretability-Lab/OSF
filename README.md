# Privacy of Absence: masking policies for informative missingness

Pilot repository prepared for the Open Science Foundation call on verifiable
privacy for digital health twins (Sharing track).

The question addressed here is whether the pattern of missing values in a
health report can itself reveal a sensitive attribute, and whether a
randomised release policy can limit that leakage at lower utility cost
than fixed or random suppression.

## Background

A person may withhold glucose measurements to avoid disclosing a condition,
but the fact that glucose rather than other measurements is missing remains
observable. Device failures, consent choices and refusals produce similar
structure. Let `S` be a binary attribute to protect, `X` the measurements,
`A` the availability mask after collection and consent, and `M` the released
mask with `M <= A`. The pilot asks under what conditions counterfactual
masking bounds inference of `S` from repeated masks with less utility loss
than standard baselines.

Research question: under what conditions can counterfactual masking bound
diagnosis inference from successive disclosure patterns at lower utility
cost than fixed or random suppression?

The working hypothesis is that ordinary redaction leaves measurable signal
in availability, and that optimised randomised suppression reduces it more
efficiently. The guarantee is relative to an explicit distribution over
alternative histories and observer knowledge.

## Data

All data are synthetic. No real patient records are used.

Exact model: four groups (heart rate, glucose, sleep, medication), 16
possible masks. `S ~ Bernoulli(0.5)`, public context `K ~ Bernoulli(0.5)`.
Conditional availability:

| Group      | S=0 | S=1 | Weight |
|------------|-----|-----|--------|
| Heart rate | 0.90 | 0.90 | 3.0 |
| Glucose    | 0.75 | 0.45 | 0.5 |
| Sleep      | 0.90 | 0.90 | 3.0 |
| Medication | 0.65 | 0.40 | 0.5 |

For `K=1` all probabilities are multiplied by 0.85. These are illustrative
parameters, not clinical estimates. `P(A=a|S,K)` is computed as a product
of independent Bernoulli terms.

Longitudinal simulation: 3,000 individuals per seed, 28 days. Values for
heart rate, glucose, sleep and a medication proxy are drawn from simple
Gaussian/Bernoulli models conditional on `S` and a per-person propensity
`U ~ N(0,1)`. Natural availability and consent are drawn independently
conditional on `(S,K)`; the policy observes only their intersection.
Splits are by person (60/20/20). Seeds 11, 23, 37, 51, 71.

A second null configuration with identical conditionals for `S=0` and
`S=1` is used as a control. Attacks trained in that world should remain
at chance.

## Method

For each context `K=k`, a conditional distribution `q_k(m|a)` over released
masks `m ⊆ a` is optimised by linear programming (81 variables per `k`):

    maximise  sum_a sum_m p(a|k) q_k(m|a) utility(m)
    s.t.      sum_m q_k(m|a) = 1
              P(M=m|S=1,k) <= exp(eps) P(M=m|S=0,k) and reverse

with `utility(m)` a weighted count of retained groups. Epsilon values
0, 0.05, 0.1, 0.25, 0.5, 1, 2, 4 are evaluated. Baselines are redaction
(`M=A`) and all 16 fixed templates. The empirical comparison retrains
logistic regression and random forest attacks on the outputs of each
release policy at matched retention.

Stress variants include consent persistence (reuse of the previous day
with probability 0.7), weekly burst outages, and a +0.15 shift in
diagnosis-dependent availability. The shifted case is evaluated as
out-of-model: the nominal certificate is recomputed under the shifted
table and reported as failing rather than silently relaxed.

## Repository

    README.md, LICENSE, requirements.txt, run.sh
    configs/pilot.json
    src/generate.py      synthetic tables and histories
    src/masking.py       baselines and LP mechanism
    src/verify.py        exact checks and transcript bounds
    src/experiments.py   experiment entry points
    src/plot.py          summary figures
    tests/
    results/             per-seed CSV/JSON and summary plots

Requirements: Python 3.11, numpy 1.26.4, scipy 1.12.0, pandas 2.2.2,
scikit-learn 1.5.0, matplotlib 3.8.4, pytest 8.2.2. CPU only.

## Reproduction

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python3 -m pytest -q
    python3 -m src.experiments --seed 11 --config configs/pilot.json --out results/seed11
    for s in 23 37 51 71; do
      python3 -m src.experiments --seed "$s" --config configs/pilot.json --out "results/seed$s"
    done
    python3 -m src.plot --input results --out results/summary

`run.sh` executes the same steps. No downloads or credentials are needed
after dependencies are installed.

## Results

Means over five seeds. Exact LP bounds verify in all in-model cases.

Availability carries signal (AUROC, mean over seeds, with 95% bootstrap
intervals stored per seed in `mask_attack.csv`):

| Features | LogReg | RF |
|----------|--------|----|
| Mask | 0.985 | 0.989 |
| Value only | 0.668 | 0.594 |
| Mask null (identical conditionals) | 0.501 | — |
| Mask shuffled labels | ~0.27 | — |

Retrained attacks on policy outputs (mean over seeds):

| Policy | AUROC | Retention |
|--------|-------|-----------|
| Redaction | 0.985 | 0.687 |
| LP eps 0.5 | 0.912 | 0.586 |
| Fixed template 7 (hr+glu+sleep) | 0.964 | 0.559 |
| LP eps 0.1 | 0.552 | 0.520 |
| Fixed template 5 (hr+sleep) | 0.510 | 0.416 |

At comparable retention, the eps 0.1 LP reduces the retrained attack to
near chance (0.55) where the closest fixed template remains at 0.96.
The eps 0 template (always feasible) and the hr+sleep template both sit
at chance, as expected; the LP retains higher utility at that leakage
level. See `results/summary/retrained.png`.

Privacy-utility frontier (LP, mean over seeds):

| eps target | actual eps | utility |
|------------|------------|---------|
| 0 | 0.00 | 5.18 |
| 0.10 | 0.10 | 5.20 |
| 0.50 | 0.50 | 5.33 |
| 1.00 | 1.00 | 5.50 |
| 4.00 | 1.33 | 5.52 |

Redaction has actual epsilon 1.33 at utility 5.52. The LP recovers
redaction when the bound is loose. See `frontier.png`.

Repeated disclosures at eps 0.5 (mean over seeds, 400 test persons):

| T | bound T*eps | mean abs LR |
|---|-------------|-------------|
| 1 | 0.5 | 0.40 |
| 4 | 2.0 | 0.74 |
| 14 | 7.0 | 1.60 |
| 28 | 14.0 | 2.75 |

Observed loss remains within the nominal bound under the
independent-days assumption. See `transcript.png`.

Stress (mean over seeds, retrained logreg):

| Variant | AUROC | Note |
|---------|-------|------|
| Main | 0.985 | — |
| Consent persistence 0.7 | 0.86 | lower, correlation breaks iid structure |
| Burst outages | 0.985 | unchanged |
| Shift +0.15, nominal cert | fail | verifier rejects, viol infinite |

The last row is intentional: under distribution shift the nominal
certificate does not hold and is reported as failing.

Utility on held-out histories (mean over seeds):

| Method | HR MAE | Sleep MAE | Retention | Glucose coverage |
|--------|--------|-----------|-----------|------------------|
| Redaction | 0.265 | 0.032 | 0.687 | 0.573 |
| LP eps 0.5 | 0.265 | 0.032 | 0.586 | 0.479 |

The LP suppresses mainly the low-weight glucose/medication groups and
preserves heart-rate and sleep coverage, so weekly mean error is
unchanged while overall retention falls.

## Limitations

The generator uses independent days and independent bits conditional on
`(S,K)`. The bound is model-based and does not transfer to correlated
outages, persistent consent, or unmodelled observer knowledge, as the
stress results show. Value distributions are illustrative and have no
clinical validity. The pilot does not address joint mask/value leakage
or adaptive policies.

## Licence

Code under MIT (see LICENSE). Generated synthetic data and documentation
under CC0 / CC BY 4.0 as applicable. No personal data are included.
