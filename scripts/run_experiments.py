"""Run every experiment and save the result tables to results/ (small CSVs, committed).

    python scripts/run_experiments.py movies     # simulation on MovieLens tastes + TMDB images (~15 min)
    python scripts/run_experiments.py zozo       # real clicks, Open Bandit Dataset (~8 min, needs the 11 GB unzip)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def movies():
    from src import experiments as ex
    films, imf, tr, tastes, t = ex.load_inputs(ROOT)
    jobs = {
        "learning_curves": lambda: ex.learning_curves(films, imf, tr, tastes),
        "dial": lambda: ex.dial(films, imf, tr, tastes),
        "cold_start": lambda: ex.cold_start(films, imf, tr, tastes),
        "ope_check": lambda: ex.ope_check(films, imf, tr, tastes),
        "example_picks": lambda: ex.example_picks(
            films, imf, tr, tastes, t,
            ["Pulp Fiction (1994)", "Matrix, The (1999)", "Forrest Gump (1994)", "Titanic (1997)"]),
    }
    for name, job in jobs.items():
        t0 = time.time()
        job().to_csv(RES / f"movies_{name}.csv", index=False)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)


def zozo():
    from src import obd
    checks, tables, gains = [], [], []
    for camp in ("all", "men", "women"):
        t0 = time.time()
        rand, items = obd.load_random(camp)
        checks.append(obd.bts_check(camp, rand))
        if camp != "men":  # Men: item click rates barely carry over between days (see notebook)
            tab, g = obd.compare_policies(camp, rand, items)
            tables.append(tab.assign(campaign=camp))
            gains.append(g.assign(campaign=camp))
        print(f"{camp}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(checks).to_csv(RES / "zozo_bts_check.csv", index=False)
    pd.concat(tables).to_csv(RES / "zozo_policies.csv", index=False)
    pd.concat(gains).to_csv(RES / "zozo_gain_bootstrap.csv", index=False)


if __name__ == "__main__":
    {"movies": movies, "zozo": zozo}[sys.argv[1]]()
