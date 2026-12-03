"""Off-policy evaluation: score a new image-picking policy using logs from an old one.

Every estimator takes the same inputs, one row per logged impression:

    reward       0/1 click (or play) that was observed
    pscore       probability the *logging* policy gave to the action it took
    pi_taken     probability the *new* policy gives to that same action
    q_taken      outcome model's predicted reward for the logged action (DM / DR only)
    q_policy     outcome model's predicted reward under the new policy,
                 i.e. sum over actions of pi(a|x) * q(x, a)         (DM / DR only)

The idea is the same as propensity weighting in a causal study: a logged
impression counts for more when the old policy rarely took the action the new
policy would take, so the reweighted log looks as if the new policy had run.
"""
from __future__ import annotations

import numpy as np


def ips(reward, pscore, pi_taken, **_):
    """Inverse propensity scoring: unbiased if the logging probabilities are right."""
    w = pi_taken / pscore
    return float(np.mean(w * reward))


def snips(reward, pscore, pi_taken, **_):
    """Self-normalised IPS: divides by the mean weight, trading a little bias for much less variance."""
    w = pi_taken / pscore
    return float(np.sum(w * reward) / np.sum(w))


def dm(q_policy, **_):
    """Direct method: trust the outcome model completely (biased if the model is wrong)."""
    return float(np.mean(q_policy))


def dr(reward, pscore, pi_taken, q_taken, q_policy, **_):
    """Doubly robust: the model's estimate, corrected by IPS on the model's mistakes.
    Stays unbiased if either the logging probabilities or the outcome model are right."""
    w = pi_taken / pscore
    return float(np.mean(q_policy + w * (reward - q_taken)))


ESTIMATORS = {"IPS": ips, "SNIPS": snips, "DM": dm, "DR": dr}


def evaluate(data: dict, estimators=("IPS", "SNIPS", "DR"), n_boot: int = 200, seed: int = 0):
    """Point estimate plus a percentile bootstrap 95% interval for each estimator.

    `data` maps argument names (reward, pscore, ...) to equal-length arrays.
    Returns {name: (estimate, low, high)}.
    """
    rng = np.random.default_rng(seed)
    n = len(data["reward"])
    out = {}
    boots = {name: [] for name in estimators}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = {k: v[idx] for k, v in data.items()}
        for name in estimators:
            boots[name].append(ESTIMATORS[name](**sample))
    for name in estimators:
        lo, hi = np.percentile(boots[name], [2.5, 97.5])
        out[name] = (ESTIMATORS[name](**data), float(lo), float(hi))
    return out


def effective_sample_size(pscore, pi_taken):
    """How many logged rows the reweighted estimate is really worth (Kish)."""
    w = pi_taken / pscore
    return float(w.sum() ** 2 / (w ** 2).sum())
