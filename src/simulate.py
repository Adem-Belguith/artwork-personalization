"""Simulated viewers choosing whether to press play, built on real MovieLens tastes.

What is real:   each viewer's taste profile (from their MovieLens ratings), the films,
                their genres, their popularity, and (once fetched) their real TMDB images
                with traits read off by CLIP.
What is assumed: how strongly the image shown changes the chance of pressing play.
                That strength (`personal_strength`) is a dial, and the study reports
                results across several settings, including zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Each image trait, the CLIP prompt that detects it, and the MovieLens genres it appeals to.
THEMES: dict[str, tuple[str, list[str]]] = {
    "romance": ("a film still of a romantic couple close together", ["Romance"]),
    "action": ("a film still of an explosion, a fight or a chase", ["Action", "War"]),
    "comedy": ("a film still of people laughing in a funny scene", ["Comedy"]),
    "dark": ("a film still of a dark, scary or tense scene", ["Horror", "Thriller", "Mystery", "Crime"]),
    "family": ("a colourful animated or family-friendly film still", ["Animation", "Children", "Fantasy"]),
    "scifi": ("a film still with spaceships, robots or futuristic technology", ["Sci-Fi"]),
    "drama": ("a film still of a close-up face showing strong emotion", ["Drama"]),
    "epic": ("a film still of a vast landscape or a huge crowd", ["Adventure", "Western", "War"]),
}
THEME_NAMES = list(THEMES)

ML_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "ml-latest-small"


def load_movielens(ml_dir: Path = ML_DIR):
    movies = pd.read_csv(ml_dir / "movies.csv")
    ratings = pd.read_csv(ml_dir / "ratings.csv")
    links = pd.read_csv(ml_dir / "links.csv")
    return movies, ratings, links


def viewer_tastes(movies: pd.DataFrame, ratings: pd.DataFrame, shrink: float = 5.0) -> pd.DataFrame:
    """How much each real MovieLens user likes each image theme, on a standardised scale.

    For every genre: the user's average rating of films in that genre, minus their own
    overall average, shrunk towards zero when they rated few such films. A theme's
    affinity is the mean over its genres. Columns are standardised across users.
    """
    g = movies.assign(genre=movies.genres.str.split("|")).explode("genre")[["movieId", "genre"]]
    r = ratings[["userId", "movieId", "rating"]].copy()
    r["centred"] = r.rating - r.groupby("userId").rating.transform("mean")
    rg = r.merge(g, on="movieId")
    agg = rg.groupby(["userId", "genre"]).centred.agg(["sum", "count"])
    genre_taste = (agg["sum"] / (agg["count"] + shrink)).unstack(fill_value=0.0)

    themes = pd.DataFrame(index=genre_taste.index)
    for name, (_, genres) in THEMES.items():
        cols = [c for c in genres if c in genre_taste.columns]
        themes[name] = genre_taste[cols].mean(axis=1)
    return (themes - themes.mean()) / themes.std()


@dataclass
class World:
    """Everything the simulator needs, as plain arrays.

    films:       n_films rows, one per film
    img_film:    film index of every image
    img_traits:  (n_images, n_themes) trait strengths of each image, rows sum to 1
    img_appeal:  how good each image is for everyone (sharpness, composition...)
    film_base:   each film's baseline log-odds of being played
    tastes:      (n_viewers, n_themes) standardised theme affinities
    film_match:  (n_viewers, n_films) how well each film's genres suit each viewer
    """

    films: pd.DataFrame
    img_film: np.ndarray
    img_traits: np.ndarray
    img_appeal: np.ndarray
    film_base: np.ndarray
    tastes: np.ndarray
    film_match: np.ndarray
    personal_strength: float

    @property
    def n_images(self):
        return len(self.img_film)

    def images_of(self, film: int) -> np.ndarray:
        return self._by_film[film]

    def __post_init__(self):
        self._by_film = [np.flatnonzero(self.img_film == f) for f in range(len(self.films))]

    def play_prob_pairs(self, viewers: np.ndarray, images: np.ndarray) -> np.ndarray:
        """True chance each viewer presses play when shown the matching image (arrays of equal length)."""
        film = self.img_film[images]
        personal = np.einsum("ij,ij->i", self.img_traits[images], self.tastes[viewers])
        logit = (
            self.film_base[film]
            + self.film_match[viewers, film]
            + self.img_appeal[images]
            + self.personal_strength * personal
        )
        return 1.0 / (1.0 + np.exp(-logit))


def build_world(
    films: pd.DataFrame,
    img_film: np.ndarray,
    img_traits: np.ndarray,
    tastes: pd.DataFrame,
    personal_strength: float = 1.0,
    appeal_sd: float = 0.25,
    base_rate: float = 0.05,
    seed: int = 0,
) -> World:
    """Assemble a world. `films` needs columns genres and n_ratings, in film-index order."""
    rng = np.random.default_rng(seed)
    pop = np.log1p(films.n_ratings.to_numpy())
    film_base = np.log(base_rate / (1 - base_rate)) + 0.3 * (pop - pop.mean()) / pop.std()

    # Film-level fit: viewer affinity to the themes matching the film's genres.
    film_themes = np.zeros((len(films), len(THEMES)))
    for j, (_, genres) in enumerate(THEMES.values()):
        film_themes[:, j] = films.genres.apply(lambda s: any(g in s.split("|") for g in genres))
    film_themes /= np.maximum(film_themes.sum(1, keepdims=True), 1)
    film_match = 0.5 * tastes.to_numpy() @ film_themes.T

    img_appeal = rng.normal(0, appeal_sd, len(img_film))
    return World(films, img_film, img_traits, img_appeal, film_base, tastes.to_numpy(), film_match, personal_strength)


def placeholder_images(n_films: int, per_film: int = 5, seed: int = 0):
    """Random image traits, only for testing the code before real images are fetched."""
    rng = np.random.default_rng(seed)
    img_film = np.repeat(np.arange(n_films), per_film)
    traits = rng.dirichlet(np.full(len(THEMES), 0.4), len(img_film))
    return img_film, traits
