"""Download several real images per film from TMDB, for the most-rated MovieLens films.

Needs a free TMDB API key (https://www.themoviedb.org/settings/api) in the
environment variable TMDB_API_KEY or in a `.env` file at the project root.
Images are copyrighted by their owners: they stay in data/raw/ (git-ignored)
and are only used to read off what each image shows.

    python scripts/fetch_images.py --films 300 --per-film 6
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulate import load_movielens  # noqa: E402

OUT = ROOT / "data" / "raw" / "images"
API = "https://api.themoviedb.org/3"
CDN = "https://image.tmdb.org/t/p/w300"


def api_key() -> str:
    key = os.environ.get("TMDB_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("TMDB_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        sys.exit("No TMDB key: set TMDB_API_KEY or add TMDB_API_KEY=... to .env")
    return key


def auth(key: str):
    # v4 "read access tokens" are long JWTs sent as a bearer header; v3 keys go in the query.
    if key.count(".") == 2:
        return {"headers": {"Authorization": f"Bearer {key}"}, "params": {}}
    return {"headers": {}, "params": {"api_key": key}}


def get(s: requests.Session, url: str, tries: int = 6, **kw):
    """GET with retries: this connection drops requests now and then. None if it never works."""
    for i in range(tries):
        try:
            r = s.get(url, timeout=30, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(str(r.status_code))
            return r
        except requests.RequestException:
            time.sleep(2 * (i + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--films", type=int, default=300)
    ap.add_argument("--per-film", type=int, default=6)
    ap.add_argument("--min-per-film", type=int, default=3)
    args = ap.parse_args()

    a = auth(api_key())
    s = requests.Session()
    s.headers.update(a["headers"])

    movies, ratings, links = load_movielens()
    counts = ratings.movieId.value_counts().rename("n_ratings")
    films = (movies.merge(links, on="movieId").merge(counts, left_on="movieId", right_index=True)
             .dropna(subset=["tmdbId"]).sort_values("n_ratings", ascending=False))

    rows, kept = [], 0
    for _, f in films.iterrows():
        if kept >= args.films:
            break
        tid = int(f.tmdbId)
        r = get(s, f"{API}/movie/{tid}/images", params={**a["params"], "include_image_language": "null"})
        if r is not None and r.status_code == 401:
            sys.exit("TMDB rejected the key (401).")
        if r is None or r.status_code != 200:
            print(f"skipped {f.title}: no image list")
            continue
        # Backdrops without language are text-free scenes from the film.
        backs = [b for b in r.json().get("backdrops", []) if b.get("iso_639_1") is None]
        backs = sorted(backs, key=lambda b: -b.get("vote_count", 0))[: args.per_film]
        if len(backs) < args.min_per_film:
            continue
        d = OUT / str(tid)
        d.mkdir(parents=True, exist_ok=True)
        film_rows = []
        for i, b in enumerate(backs):
            p = d / f"{i}.jpg"
            if not p.exists():
                img = get(s, CDN + b["file_path"])
                if img is None or img.status_code != 200:
                    continue
                tmp = p.with_suffix(".part")
                tmp.write_bytes(img.content)
                tmp.replace(p)  # never leave a half-written image under its final name
            film_rows.append({"movieId": f.movieId, "tmdbId": tid, "title": f.title, "genres": f.genres,
                              "n_ratings": f.n_ratings, "image": i, "path": str(p.relative_to(ROOT)).replace("\\", "/")})
        if len(film_rows) < args.min_per_film:
            print(f"skipped {f.title}: only {len(film_rows)} images downloaded")
            continue
        rows.extend(film_rows)
        kept += 1
        if kept % 25 == 0:
            print(f"{kept} films, {len(rows)} images")
        time.sleep(0.05)

    pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)
    print(f"done: {kept} films, {len(rows)} images -> {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
