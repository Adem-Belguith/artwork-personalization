"""Image-picking policies and the explore / learn / serve loop.

Both learned policies use the same loop: show a random image a small share of the
time (exploration), retrain a click model on everything logged so far, and show the
image the model rates highest the rest of the time. They differ only in what the
model may look at:

    "best image"   which image it is. It learns one winner per film, for everyone.
    "personalised" also the viewer's tastes crossed with what the image shows, so it
                   can learn that comedy fans respond to funny stills.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from .simulate import THEMES, World


def film_theme_matrix(world: World) -> np.ndarray:
    ft = np.zeros((len(world.films), len(THEMES)))
    for j, (_, genres) in enumerate(THEMES.values()):
        ft[:, j] = world.films.genres.apply(lambda s: any(g in s.split("|") for g in genres))
    return ft / np.maximum(ft.sum(1, keepdims=True), 1)


class Features:
    """Turns (viewer, image) pairs into model inputs."""

    def __init__(self, world: World, personal: bool):
        self.w, self.personal = world, personal
        self.film_themes = film_theme_matrix(world)

    def __call__(self, viewers: np.ndarray, images: np.ndarray):
        n = len(images)
        onehot = sp.csr_matrix((np.ones(n), (np.arange(n), images)), shape=(n, self.w.n_images))
        taste = self.w.tastes[viewers]
        # The viewer's fit with the film itself, the same for every image of that film.
        film_fit = taste * self.film_themes[self.w.img_film[images]]
        blocks = [onehot, sp.csr_matrix(film_fit)]
        if self.personal:
            traits = self.w.img_traits[images]
            cross = (taste[:, :, None] * traits[:, None, :]).reshape(n, -1)
            blocks.append(sp.csr_matrix(cross))
        return sp.hstack(blocks, format="csr")


def candidates(world: World, films: np.ndarray):
    """Flatten every candidate image for a list of films; returns (owner row, image)."""
    rows, imgs = [], []
    for i, f in enumerate(films):
        im = world.images_of(f)
        rows.append(np.full(len(im), i))
        imgs.append(im)
    return np.concatenate(rows), np.concatenate(imgs)


def choose(world, model, feats, viewers, films, eps, rng, oracle=False):
    """Pick one image per impression; returns (image, probability it had of being picked)."""
    owner, imgs = candidates(world, films)
    if oracle:
        score = world.play_prob_pairs(viewers[owner], imgs)
    elif model is None:
        score = rng.random(len(imgs))  # nothing learned yet: random order
    else:
        score = model.decision_function(feats(viewers[owner], imgs))
        score = score + rng.random(len(imgs)) * 1e-9  # break exact ties at random
    df = pd.DataFrame({"o": owner, "img": imgs, "s": score})
    best = df.loc[df.groupby("o").s.idxmax()].set_index("o").img.reindex(range(len(films))).to_numpy()
    k = df.groupby("o").size().reindex(range(len(films))).to_numpy()

    explore = rng.random(len(films)) < eps
    chosen = best.copy()
    for i in np.flatnonzero(explore):
        chosen[i] = rng.choice(world.images_of(films[i]))
    pscore = eps / k + (1 - eps) * (chosen == best)
    return chosen, pscore


def sample_impressions(world: World, films: np.ndarray, n: int, rng):
    """Random viewers, films drawn in proportion to how often they are watched."""
    p = world.films.n_ratings.to_numpy()[films].astype(float)
    viewers = rng.integers(0, len(world.tastes), n)
    picked = rng.choice(films, n, p=p / p.sum())
    return viewers, picked


def run(world: World, kind: str, films: np.ndarray, n_rounds=200_000, batch=10_000, eps=0.1, seed=0):
    """Run one policy for n_rounds impressions. kind: random | best_image | personalised | oracle.
    Returns the impression log and the final trained model (None for random / oracle)."""
    rng = np.random.default_rng(seed)
    feats = Features(world, personal=(kind == "personalised"))
    model, logs = None, []
    for b in range(n_rounds // batch):
        v, f = sample_impressions(world, films, batch, rng)
        if kind == "random":
            img, ps = choose(world, None, feats, v, f, 1.0, rng)
        elif kind == "oracle":
            img, ps = choose(world, None, feats, v, f, 0.0, rng, oracle=True)
        else:
            img, ps = choose(world, model, feats, v, f, eps if model is not None else 1.0, rng)
        p_true = world.play_prob_pairs(v, img)
        click = (rng.random(batch) < p_true).astype(int)
        logs.append(pd.DataFrame({"batch": b, "viewer": v, "film": f, "image": img,
                                  "pscore": ps, "p_true": p_true, "click": click}))
        if kind in ("best_image", "personalised"):
            log = pd.concat(logs)
            model = LogisticRegression(C=1.0, max_iter=2000)
            model.fit(feats(log.viewer.to_numpy(), log.image.to_numpy()), log.click.to_numpy())
    return pd.concat(logs, ignore_index=True), model, feats


def greedy_value(world: World, model, feats, viewers, films, rng):
    """True expected play rate if the trained model picked every image (no exploration)."""
    if model is None:  # random image
        owner, imgs = candidates(world, films)
        p = world.play_prob_pairs(viewers[owner], imgs)
        return pd.Series(p).groupby(owner).mean().mean()
    img, _ = choose(world, model, feats, viewers, films, 0.0, rng)
    return world.play_prob_pairs(viewers, img).mean()


def oracle_value(world: World, viewers, films):
    owner, imgs = candidates(world, films)
    p = world.play_prob_pairs(viewers[owner], imgs)
    return pd.Series(p).groupby(owner).max().mean()
