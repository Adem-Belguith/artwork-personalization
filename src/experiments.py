"""The movie-artwork experiments, one function per question. Each returns a DataFrame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ope import evaluate
from .policies import choose, greedy_value, oracle_value, run, sample_impressions
from .simulate import THEME_NAMES, build_world, load_movielens, viewer_tastes

TRAITS_CSV = "data/derived/image_traits.csv"
POLICIES = ["random", "best_image", "personalised", "oracle"]
LABELS = {"random": "Random image", "best_image": "One best image per film",
          "personalised": "Personalised image", "oracle": "Ceiling (knows the truth)"}


def load_inputs(root="."):
    movies, ratings, _ = load_movielens()
    tastes = viewer_tastes(movies, ratings)
    t = pd.read_csv(f"{root}/{TRAITS_CSV}")
    films = t.drop_duplicates("movieId")[["movieId", "title", "genres", "n_ratings"]].reset_index(drop=True)
    fid = {m: i for i, m in enumerate(films.movieId)}
    return films, t.movieId.map(fid).to_numpy(), t[THEME_NAMES].to_numpy(), tastes, t


def learning_curves(films, img_film, traits, tastes, strength=0.5, seeds=(0, 1, 2), n_rounds=200_000):
    """Play rate per batch of 10,000 impressions while each policy learns."""
    out = []
    for seed in seeds:
        w = build_world(films, img_film, traits, tastes, personal_strength=strength, seed=seed)
        for kind in POLICIES:
            log, _, _ = run(w, kind, np.arange(len(films)), n_rounds=n_rounds, seed=100 + seed)
            per = log.groupby("batch").p_true.mean()  # expected play rate: same story, less noise
            out.append(pd.DataFrame({"seed": seed, "policy": kind, "batch": per.index, "play_rate": per.values}))
    return pd.concat(out, ignore_index=True)


def dial(films, img_film, traits, tastes, strengths=(0, 0.25, 0.5, 0.75, 1.0), seeds=(0, 1), n_rounds=150_000):
    """Final play rate of each policy, for several assumed strengths of the image effect."""
    rows = []
    for s in strengths:
        for seed in seeds:
            w = build_world(films, img_film, traits, tastes, personal_strength=s, seed=seed)
            allf = np.arange(len(films))
            v, f = sample_impressions(w, allf, 30_000, np.random.default_rng(500 + seed))
            rng = np.random.default_rng(seed)
            vals = {"random": greedy_value(w, None, None, v, f, rng), "oracle": oracle_value(w, v, f)}
            for kind in ("best_image", "personalised"):
                _, m, fe = run(w, kind, allf, n_rounds=n_rounds, seed=200 + seed)
                vals[kind] = greedy_value(w, m, fe, v, f, rng)
            rows += [{"strength": s, "seed": seed, "policy": k, "play_rate": x} for k, x in vals.items()]
    return pd.DataFrame(rows)


def cold_start(films, img_film, traits, tastes, strength=0.5, seeds=(0, 1, 2), share_new=0.2, n_rounds=150_000):
    """Learn on most films, then pick images for films the policy has never shown."""
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        w = build_world(films, img_film, traits, tastes, personal_strength=strength, seed=seed)
        order = rng.permutation(len(films))
        n_new = int(share_new * len(films))
        new, seen = order[:n_new], order[n_new:]
        v, f = sample_impressions(w, new, 30_000, np.random.default_rng(700 + seed))
        vals = {"random": greedy_value(w, None, None, v, f, rng), "oracle": oracle_value(w, v, f)}
        for kind in ("best_image", "personalised"):
            _, m, fe = run(w, kind, seen, n_rounds=n_rounds, seed=300 + seed)
            vals[kind] = greedy_value(w, m, fe, v, f, rng)
        rows += [{"seed": seed, "policy": k, "play_rate": x} for k, x in vals.items()]
    return pd.DataFrame(rows)


def ope_check(films, img_film, traits, tastes, strength=0.5, seeds=(0, 1, 2), n_rounds=200_000, last=50_000):
    """Estimate the personalised policy's play rate from the *best-image* policy's log
    (10% random exploration, so every image had a known chance), and compare with the truth."""
    rows = []
    for seed in seeds:
        w = build_world(films, img_film, traits, tastes, personal_strength=strength, seed=seed)
        allf = np.arange(len(films))
        log, _, _ = run(w, "best_image", allf, n_rounds=n_rounds, seed=400 + seed)
        _, m_new, fe_new = run(w, "personalised", allf, n_rounds=n_rounds, seed=410 + seed)
        log = log.tail(last).reset_index(drop=True)
        v, f, img = log.viewer.to_numpy(), log.film.to_numpy(), log.image.to_numpy()

        new_choice, _ = choose(w, m_new, fe_new, v, f, 0.0, np.random.default_rng(seed))
        q_taken = m_new.predict_proba(fe_new(v, img))[:, 1]
        q_new = m_new.predict_proba(fe_new(v, new_choice))[:, 1]
        d = dict(reward=log.click.to_numpy(float), pscore=log.pscore.to_numpy(),
                 pi_taken=(new_choice == img).astype(float), q_taken=q_taken, q_policy=q_new)
        est = evaluate(d, ("IPS", "SNIPS", "DM", "DR"), n_boot=200, seed=seed)
        truth = w.play_prob_pairs(v, new_choice).mean()
        rows.append({"seed": seed, "truth": truth, "naive (old policy's own rate)": log.click.mean(),
                     **{k: e[0] for k, e in est.items()},
                     **{f"{k}_lo": e[1] for k, e in est.items()},
                     **{f"{k}_hi": e[2] for k, e in est.items()}})
    return pd.DataFrame(rows)


def example_picks(films, img_film, traits, tastes, t, titles, strength=0.5, seed=0, n_rounds=200_000):
    """Which image the trained personalised policy shows to viewers with different tastes."""
    w = build_world(films, img_film, traits, tastes, personal_strength=strength, seed=seed)
    _, m, fe = run(w, "personalised", np.arange(len(films)), n_rounds=n_rounds, seed=500 + seed)
    tz = tastes.reset_index(drop=True)
    fans = {name: int(tz[name].idxmax()) for name in ("romance", "action", "comedy", "family", "scifi")}
    rows = []
    for title in titles:
        f = int(films.index[films.title == title][0])
        for fan, viewer in fans.items():
            img, _ = choose(w, m, fe, np.array([viewer]), np.array([f]), 0.0, np.random.default_rng(0))
            r = t.iloc[img[0]]
            rows.append({"film": title, "viewer": f"strongest {fan} fan", "image": int(r.image),
                         "image shows": r[THEME_NAMES].astype(float).idxmax()})
    return pd.DataFrame(rows)
