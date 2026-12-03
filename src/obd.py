"""Real clicks: the Open Bandit Dataset (ZOZOTOWN fashion recommendations, CC BY 4.0).

Two real-data questions:

1. Can a log from one policy predict another policy's click rate?
   The random policy's log is reweighted to estimate the Bernoulli Thompson
   sampling (BTS) policy's click rate, which is then checked against the click rate
   BTS really got when it ran during the same week.

2. Does choosing per person beat one best item for everyone?
   Trained on the first five days of the random log, scored offline on the last two.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .ope import ESTIMATORS, effective_sample_size, evaluate

OBD = Path(__file__).resolve().parents[1] / "data" / "raw" / "open_bandit_dataset"
USER = [f"user_feature_{i}" for i in range(4)]


def load_random(campaign: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(OBD / "random" / campaign / f"{campaign}.csv", index_col=0)
    df["timestamp"] = pd.to_datetime(df.timestamp, format="ISO8601")
    items = pd.read_csv(OBD / "random" / campaign / "item_context.csv", index_col=0)
    return df, items


def bts_summary(campaign: str) -> pd.DataFrame:
    """Impressions and clicks per (position, item) in the BTS log, read in chunks (it is 6 GB)."""
    total = None
    for ch in pd.read_csv(OBD / "bts" / campaign / f"{campaign}.csv",
                          usecols=["item_id", "position", "click"], chunksize=3_000_000):
        g = ch.groupby(["position", "item_id"]).click.agg(n="size", c="sum")
        total = g if total is None else total.add(g, fill_value=0)
    return total


def bts_check(campaign: str, rand: pd.DataFrame, n_boot: int = 200, seed: int = 0) -> dict:
    """Question 1. BTS ignores the user, so its choice probabilities per position are
    taken from how often it showed each item there over the week."""
    s = bts_summary(campaign)
    pi = s.n / s.n.groupby(level=0).transform("sum")
    pi_taken = pi.reindex(pd.MultiIndex.from_arrays([rand.position, rand.item_id])).fillna(0).to_numpy()
    d = dict(reward=rand.click.to_numpy(float), pscore=rand.propensity_score.to_numpy(), pi_taken=pi_taken)
    est = evaluate(d, ("IPS", "SNIPS"), n_boot=n_boot, seed=seed)
    return {
        "campaign": campaign,
        "random_ctr": rand.click.mean(),
        "bts_true_ctr": s.c.sum() / s.n.sum(),
        **{f"{k}{suffix}": v[i] for k, v in est.items() for i, suffix in enumerate(["", "_lo", "_hi"])},
        "ess": effective_sample_size(d["pscore"], pi_taken),
        "rows": len(rand),
    }


# ---------- question 2: personalised vs one best item ----------

def design(df: pd.DataFrame, items: pd.DataFrame, item_ids: np.ndarray, positions: np.ndarray) -> pd.DataFrame:
    """Model inputs for showing item_ids[i] at positions[i] to the user in row i of df."""
    aff = df.filter(like="affinity").to_numpy()
    X = pd.DataFrame({c: df[c].to_numpy() for c in USER})
    X["item"] = np.asarray(item_ids).astype(str)  # an identity, not a quantity
    X["position"] = positions
    X["affinity"] = aff[np.arange(len(df)), item_ids]
    it = items.set_index("item_id").loc[item_ids]
    for c in items.columns.drop("item_id"):
        X[c] = it[c].to_numpy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(str).astype("category")
    return X


def fit_click_model(train: pd.DataFrame, items: pd.DataFrame, personal: bool, seed: int = 0):
    X = design(train, items, train.item_id.to_numpy(), train.position.to_numpy())
    if not personal:
        X = X.drop(columns=USER + ["affinity"])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                       l2_regularization=1.0, categorical_features="from_dtype",
                                       early_stopping=True, random_state=seed)
    m.fit(X, train.click)
    return m


def score_all_items(model, test, items, personal, train_cats):
    """Predicted click chance for every item at each test row's own position: (n_rows, n_items)."""
    n_items = len(items)
    out = np.empty((len(test), n_items), dtype=np.float32)
    for a in range(n_items):
        X = design(test, items, np.full(len(test), a), test.position.to_numpy())
        if not personal:
            X = X.drop(columns=USER + ["affinity"])
        for c, cats in train_cats.items():  # keep category codes identical to training
            if c in X:
                X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        out[:, a] = model.predict_proba(X)[:, 1]
    return out


def compare_policies(campaign: str, rand: pd.DataFrame, items: pd.DataFrame, train_days: int = 5,
                     n_boot: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Question 2. Returns a table of estimates and the paired bootstrap of the gain."""
    cut = rand.timestamp.min().normalize() + pd.Timedelta(days=train_days)
    train, test = rand[rand.timestamp < cut], rand[rand.timestamp >= cut].reset_index(drop=True)

    n_items = len(items)

    # One best item for everyone: each item's click rate at each position over the first
    # days, shrunk towards the overall rate (what a classic A/B test would hand over).
    g = train.groupby(["position", "item_id"]).click.agg(["sum", "count"])
    prior, k = train.click.mean(), 2000
    shrunk = ((g["sum"] + k * prior) / (g["count"] + k)).unstack(fill_value=prior)
    shrunk = shrunk.reindex(columns=range(n_items), fill_value=prior)
    s_global = shrunk.loc[test.position].to_numpy()

    # Chosen per person: a click model that also sees the user's features.
    m = fit_click_model(train, items, True, seed)
    Xtr = design(train, items, train.item_id.to_numpy(), train.position.to_numpy())
    cats = {c: list(Xtr[c].cat.categories.astype(str)) for c in Xtr.columns if str(Xtr[c].dtype) == "category"}
    s_person = score_all_items(m, test, items, True, cats)

    # The personalised model's predictions are the outcome model for DR, for every policy.
    q = s_person
    rows = np.arange(len(test))
    taken = test.item_id.to_numpy()
    base = dict(reward=test.click.to_numpy(float), pscore=test.propensity_score.to_numpy(),
                q_taken=q[rows, taken])

    def top_k(scores, k):
        """Policy that picks uniformly among each row's k highest-scored items."""
        pi = np.zeros_like(scores, dtype=float)
        top = np.argsort(-scores, axis=1)[:, :k]
        np.put_along_axis(pi, top, 1.0 / k, axis=1)
        return pi

    policies = {
        "Random item": np.full((len(test), n_items), 1.0 / n_items),
        "One best item for everyone": top_k(s_global, 1),
        "Chosen per person": top_k(s_person, 1),
        "Top 5 for everyone": top_k(s_global, 5),
        "Top 5 per person": top_k(s_person, 5),
    }
    data = {name: {**base, "pi_taken": pi[rows, taken], "q_policy": (pi * q).sum(1)}
            for name, pi in policies.items()}

    table = []
    for name, d in data.items():
        est = evaluate(d, ("IPS", "SNIPS", "DR"), n_boot=n_boot, seed=seed)
        table.append({"policy": name, **{f"{k}{s}": v[i] for k, v in est.items()
                                          for i, s in enumerate(["", "_lo", "_hi"])},
                      "ess": effective_sample_size(d["pscore"], d["pi_taken"])})

    # Paired bootstrap of the gain from personalising, on the same resampled rows.
    rng = np.random.default_rng(seed)
    pairs = {"best 1": ("Chosen per person", "One best item for everyone"),
             "top 5": ("Top 5 per person", "Top 5 for everyone")}
    gains = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(test), len(test))
        row = {}
        for label, (pa, pb) in pairs.items():
            a, b = data[pa], data[pb]
            for k in ("SNIPS", "DR"):
                row[f"{label} {k}"] = (ESTIMATORS[k](**{x: y[idx] for x, y in a.items()})
                                       - ESTIMATORS[k](**{x: y[idx] for x, y in b.items()}))
        gains.append(row)
    gains = pd.DataFrame(gains)
    meta = {"train_rows": len(train), "test_rows": len(test), "cut": cut}
    return pd.DataFrame(table).assign(**{k: str(v) for k, v in meta.items()}), gains
